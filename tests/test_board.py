from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from pachelbel import board as bd, canon, score

CHECKPOINTS = Path(__file__).resolve().parents[1] / "checkpoints"


def test_exact_219_parameter_budget_and_3x3_grid():
    """Verify exact 219-parameter count (64x3 + 9x3), 3x3 resonator grid, and ep0 seed parity."""
    brd = bd.board()
    p = bd.init_params(seed=1)

    assert brd.shapes.shape[0] == 74  # 64 strings + 9 resonators + 1 tap
    expected_xy = np.array([[u, v] for u in (0.25, 0.5, 0.75) for v in (0.25, 0.5, 0.75)])
    np.testing.assert_allclose(brd.resonator_xy, expected_xy, rtol=1e-12)

    assert tuple(p.keys()) == bd.PARAM_NAMES
    assert sum(int(v.size) for v in p.values()) == bd.PARAM_COUNT == 219

    ep0 = bd.load(CHECKPOINTS / "ep0.npz")
    for k in bd.PARAM_NAMES:
        np.testing.assert_array_equal(p[k], ep0[k])


def test_textbook_rigid_fret_stiffness_and_reciprocity_sensitivity():
    """Verify K_i = (T_0/L)(k_i L)cot(k_i L a_i) and exact reciprocity identity dY_tt / dK_i = +i w u_i^2."""
    rng = np.random.default_rng(7)
    image = jnp.asarray(rng.uniform(0.0, 1.0, size=64))
    p = bd.init_params(seed=1)
    w = 2 * jnp.pi * (float(bd.NOTES_HZ[3]) + 0j)

    a = jax.nn.sigmoid(p["rest"] + image * p["travel"])
    kl = (w / (2.0 * jnp.exp(p["pitch"]))) * (1.0 + 1j * bd.STRING_LOSS)
    expected_k = bd.TENSION_OVER_L * kl * (jnp.cos(kl * a) / jnp.sin(kl * a))
    np.testing.assert_allclose(bd.string_stiffness(p, image, w), expected_k, rtol=1e-12)

    # Reciprocity theorem: dY_tt / dK_i == +i * w * u_i^2
    brd = bd.board()
    g = bd.receptance(brd, w)
    r = slice(64, 73)
    res = bd.resonator_stiffness(p, w)
    g = g - (g[:, r] * res[None, :]) @ jnp.linalg.solve(jnp.eye(9) + g[r, r] * res[None, :], g[r, :])
    g_aa, g_at, g_tt = g[:64, :64], g[:64, 73], g[73, 73]

    k0 = bd.string_stiffness(p, image, w)
    u = jnp.linalg.solve(jnp.eye(64) + g_aa * k0[None, :], g_at)

    eps = 1e-5 * float(jnp.abs(k0[27]))
    idx = 27
    dk = jnp.zeros(64, dtype=jnp.complex128).at[idx].set(eps)
    y_plus = -1j * w * (g_tt - g_at @ ((k0 + dk) * jnp.linalg.solve(jnp.eye(64) + g_aa * (k0 + dk)[None, :], g_at)))
    y_minus = -1j * w * (g_tt - g_at @ ((k0 - dk) * jnp.linalg.solve(jnp.eye(64) + g_aa * (k0 - dk)[None, :], g_at)))
    fd_grad = (y_plus - y_minus) / (2.0 * eps)
    np.testing.assert_allclose(fd_grad, 1j * w * (u[idx] ** 2), rtol=1e-8)


def test_multiple_scattering_is_nonlinear_in_pixels():
    """Verify wave echoes across the shared plate make Y_tt non-additive in the input pixels."""
    brd = bd.board()
    p = bd.init_params(seed=2)
    rng = np.random.default_rng(1)
    a = rng.uniform(size=64) * (rng.random(64) < 0.3)
    b = rng.uniform(size=64) * (rng.random(64) < 0.3)
    w = 2 * jnp.pi * float(bd.NOTES_HZ[4])

    y = lambda x: complex(bd.tap_admittance(brd, p, x, w)[0])  # noqa: E731
    y0 = y(np.zeros(64))
    additive = (y(a) - y0) + (y(b) - y0)
    assert abs((y(np.maximum(a, b)) - y0) - additive) > 0.05 * abs(additive)


def test_causal_impulse_response_preserves_string_decay():
    """Verify h[0] == 0, absence of wrap-around spikes, and physical string_loss=0.003 ring-down."""
    brd = bd.board()
    p = {
        "pitch": jnp.full(64, np.log(110.0)),
        "rest": jnp.zeros(64),
        "travel": jnp.zeros(64),
        "res_pitch": jnp.full(9, np.log(220.0)),
        "res_damp": jnp.full(9, np.log(0.03)),
        "res_mass": jnp.full(9, np.log(1e-8)),
    }
    h = bd.impulse_response(brd, p, np.zeros(64))
    assert h[0] == 0.0
    assert np.isfinite(h).all()
    assert np.abs(h[-40:]).max() < 1e-2 * np.abs(h[:400]).max()


def test_loss_gradients_and_closed_loop_settle():
    """Verify finite non-zero gradients into all 6 parameter arrays and pure limit-cycle settling."""
    brd = bd.board()
    p = bd.init_params(seed=1)
    rng = np.random.default_rng(9)
    xb = jnp.asarray(rng.uniform(size=(3, 64)))
    labels = jnp.array([0, 3, 6])
    hz_grid = jnp.linspace(120.0, 320.0, 31)
    hz_all = jnp.concatenate([hz_grid, jnp.asarray(bd.NOTES_HZ)])
    n_grid = len(hz_grid)

    def obj(q):
        full = bd.loop_response(brd, q, xb, hz_all, window=0.5)
        return bd.loss_fn(full[:, :n_grid], full[jnp.arange(3), n_grid + labels], hz_grid, jnp.asarray(bd.NOTES_HZ)[labels])

    val, grads = jax.value_and_grad(obj)(p)
    assert bool(jnp.isfinite(val))
    for k in bd.PARAM_NAMES:
        assert bool(jnp.all(jnp.isfinite(grads[k]))), f"non-finite gradient for {k}"
        assert float(jnp.abs(grads[k]).sum()) > 0.0, f"zero gradient for {k}"

    res = bd.settle(brd, p, rng.uniform(size=64), drive=1.1, max_seconds=20.0)
    assert res["purity"] > 0.9
    if res["runner_up"] < 1.0 / 1.1:
        assert 1200.0 * abs(np.log2(res["pitch"] / res["predicted"])) < 50.0


def test_clean_checkpoints_and_canon_score(tmp_path):
    """Verify bundled checkpoints carry ONLY the 6 physical parameter arrays (zero config metadata)."""
    for name in ("ep0.npz", "ep5.npz", "ep15.npz", "ep50.npz"):
        with np.load(CHECKPOINTS / name) as raw:
            assert tuple(raw.files) == bd.PARAM_NAMES
            assert sum(raw[k].size for k in raw.files) == 219

    p = bd.load(CHECKPOINTS / "ep50.npz")
    bd.save(tmp_path / "copy.npz", p)
    p2 = bd.load(tmp_path / "copy.npz")
    for k in bd.PARAM_NAMES:
        np.testing.assert_array_equal(p[k], p2[k])

    ev = score.events()
    assert len(ev) == 441
    assert all(canon.digit_for(e) in range(7) for e in ev)
