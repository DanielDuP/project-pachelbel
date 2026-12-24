"""219-parameter singing string board: physics, frequency-domain training, and closed-loop settling.

A simply-supported square plate carries 64 uniform-gauge strings on an 8x8 pixel grid,
nine mass-spring-damper resonators on a 3x3 interior grid underneath, and one colocated
saturating feedback loop at `TAP = (0.31, 0.43)`:

    a_i(x)     = sigmoid(rest_i + x_i * travel_i)
    k_i L      = (w / (2 f_i)) * (1 + i * STRING_LOSS)
    K_i(w; x)  = (T_0 / L) * (k_i L) * cot(k_i L * a_i(x))
    Y_tt(w; x) = -i w * (G'_tt - G'_ta K (I_64 + G'_aa K)^-1 G'_at)
    L(w; x)    = A(w) * Y_tt(w; x)

Closing the loop in the time domain at `g = 1.1 * g_crit` via `u(t) = tanh(g * (h * u)(t))`
settles onto a single self-sustained note in just-intonation D major (D3..C#4).
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

# Just-intonation D-major scale (digits 0..6 -> D3..C#4)
D3 = 440.0 * 2.0 ** ((50 - 69) / 12)  # 146.8324 Hz
NOTE_RATIOS = np.array([1.0, 9 / 8, 5 / 4, 4 / 3, 3 / 2, 5 / 3, 15 / 8])
NOTES_HZ = D3 * NOTE_RATIOS
NOTE_NAMES = ("D3", "E3", "F#3", "G3", "A3", "B3", "C#4")

# Fixed physical constants of the square soundboard, strings, and feedback loop
N_STRINGS = 64
N_RESONATORS = 9
PARAM_COUNT = 219  # 64 * 3 string params + 9 * 3 resonator params
PARAM_NAMES = ("pitch", "rest", "travel", "res_pitch", "res_damp", "res_mass")

F11 = 12.0  # fundamental mode of bare simply-supported square plate, Hz
BOARD_LOSS = 0.06  # modal loss factor of the wooden plate
MODE_LIMIT = 1500.0  # plate modes above this frequency are omitted, Hz
STRING_LOSS = 0.003  # intrinsic string loss tangent
TENSION_OVER_L = 0.003 * (2 * np.pi * 250.0) ** 2  # uniform wire stiffness scale T_0 / L
TAP = (0.31, 0.43)  # colocated feedback velocity pickup & shaker point
AMP_HZ = 233.0  # bandpass feedback amplifier center frequency, Hz
AMP_Q = 0.7  # bandpass feedback amplifier Q-factor
BAND_TOP = (1500.0, 1950.0)  # smooth cosine^2 high-frequency roll-off band, Hz

# Training & closed-loop evaluation constants
TRAIN_GRID_HZ = 80.0 + 3.5 * np.arange(137)  # 137 bins (80..556 Hz) + 7 targets = 144 frequencies
FOCUS = 16.0  # inverse temperature beta in softmax / logsumexp / softplus margin
WIDTH = 0.5  # semitone half-width (50 cents) of the Credit pitch bell
MARGIN = 1.15  # target-over-rival gain margin
CENTS = 50.0  # classification tolerance around target pitch, cents
DRIVE = 1.1  # closed-loop drive multiple above critical threshold g_crit
RATE = 4000  # closed-loop time-stepping sample rate, Hz
SPAN = 2.0  # causal impulse-response duration kept after doubled-FFT unwrap, seconds
TINY = 1e-300


@dataclass(frozen=True, eq=False)
class Board:
    """Fixed modal geometry of the square plate at 64 strings, 9 resonators, and the tap point."""

    shapes: jax.Array  # (74, modes)
    mode_hz: jax.Array  # (modes,)
    resonator_xy: np.ndarray  # (9, 2)


def board() -> Board:
    """Evaluate standing-wave modes sin(pi*m*x)*sin(pi*n*y) up to `MODE_LIMIT`."""
    rows, cols = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    strings = np.stack([(cols.ravel() + 0.5) / 8, (rows.ravel() + 0.5) / 8], axis=1)
    rx, ry = np.meshgrid([0.25, 0.5, 0.75], [0.25, 0.5, 0.75], indexing="ij")
    res_xy = np.stack([rx.ravel(), ry.ravel()], axis=1)
    points = np.concatenate([strings, res_xy, [TAP]])

    top = int(np.sqrt(2 * MODE_LIMIT / F11)) + 1
    m, n = np.meshgrid(np.arange(1, top), np.arange(1, top), indexing="ij")
    hz = F11 * (m**2 + n**2).ravel() / 2
    keep = hz <= MODE_LIMIT
    m, n, hz = m.ravel()[keep], n.ravel()[keep], hz[keep]
    shapes = np.sin(np.pi * m[None] * points[:, :1]) * np.sin(np.pi * n[None] * points[:, 1:])
    return Board(jnp.asarray(shapes), jnp.asarray(hz), res_xy)


def init_params(seed: int = 1) -> dict[str, jax.Array]:
    """Initialize all 219 physical parameters (positive quantities stored in log-space)."""
    rng = np.random.default_rng(seed)
    pitch = rng.uniform(60.0, 200.0, N_STRINGS)
    rest = rng.uniform(-1.0, 1.0, N_STRINGS)
    travel = rng.normal(size=N_STRINGS) * 2.0
    res_pitch = rng.uniform(120.0, 450.0, N_RESONATORS)
    return {
        "pitch": jnp.asarray(np.log(pitch)),
        "rest": jnp.asarray(rest),
        "travel": jnp.asarray(travel),
        "res_pitch": jnp.asarray(np.log(res_pitch)),
        "res_damp": jnp.full(N_RESONATORS, np.log(0.03)),
        "res_mass": jnp.full(N_RESONATORS, np.log(0.01)),
    }


def receptance(brd: Board, w) -> jax.Array:
    """Bare plate displacement-per-unit-force matrix (74, 74) at angular frequency w."""
    wm2 = (2 * jnp.pi * brd.mode_hz) ** 2
    modal = 4.0 / (wm2 * (1 - 1j * BOARD_LOSS) - w**2)
    return (brd.shapes * modal[None, :]) @ brd.shapes.T


def fret_fraction(p: dict, images) -> jax.Array:
    """Active vibrating string fraction a_i(x) = sigmoid(rest_i + x_i * travel_i)."""
    return jax.nn.sigmoid(p["rest"] + jnp.asarray(images) * p["travel"])


def string_stiffness(p: dict, images, w) -> jax.Array:
    """Exact 1-D wave-equation rigid-fret stiffness: (T_0 / L) * (k_i L) * cot(k_i L * a_i(x))."""
    kl = (w / (2.0 * jnp.exp(p["pitch"]))) * (1.0 + 1j * STRING_LOSS)
    return TENSION_OVER_L * kl / jnp.tan(kl * fret_fraction(p, images))


def resonator_stiffness(p: dict, w) -> jax.Array:
    """Under-plate mass-spring-damper stiffness, shape (9,)."""
    w0 = 2 * jnp.pi * jnp.exp(p["res_pitch"])
    damp = jnp.exp(p["res_damp"])
    mass = jnp.exp(p["res_mass"])
    spring = w0**2 - 2j * damp * w0 * w
    return -mass * w**2 * spring / (spring - w**2)


def amplifier(w):
    """Bandpass loop amplifier A(w) centered at `AMP_HZ` with Q-factor `AMP_Q`."""
    ratio = w / (2 * jnp.pi * AMP_HZ)
    return 1.0 / (1.0 - 1j * AMP_Q * (ratio - 1.0 / ratio))


def tap_admittance(brd: Board, p: dict, images, w) -> jax.Array:
    """Colocated tap velocity per unit force Y_tt(w; x) via resonator + string Schur complements."""
    g = receptance(brd, w)
    r = slice(64, 73)
    res = resonator_stiffness(p, w)
    g = g - (g[:, r] * res[None, :]) @ jnp.linalg.solve(jnp.eye(N_RESONATORS) + g[r, r] * res[None, :], g[r, :])
    g_aa, g_at, g_tt = g[:64, :64], g[:64, 73], g[73, 73]

    def one(image):
        k = string_stiffness(p, image, w)
        u = jnp.linalg.solve(jnp.eye(N_STRINGS) + g_aa * k[None, :], g_at)
        return -1j * w * (g_tt - g_at @ (k * u))

    return jax.vmap(one)(jnp.atleast_2d(jnp.asarray(images)))


def loop_response(brd: Board, p: dict, images, hz, window: float = 0.0) -> jax.Array:
    """Open-loop return ratio L(w; x) = A(w) * Y_tt(w; x) at w = 2*pi*(hz + i*window), shape (B, len(hz))."""
    w = 2 * jnp.pi * (jnp.asarray(hz) + 1j * window)
    return jax.vmap(lambda u: amplifier(u) * tap_admittance(brd, p, images, u))(w).T


def in_step(response, hz):
    """Linearly interpolated zero-phase crossings (`Im L = 0, Re L > 0`) between adjacent grid bins."""
    re, im = jnp.real(response), jnp.imag(response)
    a, b = im[..., :-1], im[..., 1:]
    cross = a * b < 0
    frac = jnp.where(cross, a / jnp.where(cross, a - b, 1.0), 0.5)
    strength = re[..., :-1] + frac * (re[..., 1:] - re[..., :-1])
    hz = jnp.asarray(hz)
    return hz[:-1] + frac * (hz[1:] - hz[:-1]), jnp.where(cross & (strength > 0), strength, 0.0)


def loss_fn(grid_resp, own_resp, hz_grid, target_hz, phase_width: float = 0.35, margin: float = MARGIN):
    """Three-term frequency-domain objective: Credit + Margin + Phase."""
    hz_grid = jnp.asarray(hz_grid)
    re_g = jnp.real(grid_resp)
    mag_g = jnp.abs(grid_resp) + TINY
    cos_g = re_g / mag_g
    floor = 1e-12 * jnp.max(mag_g, axis=-1, keepdims=True)
    gated_g = jnp.maximum(re_g, 0.0) * jnp.exp(-2.0 * (1.0 - cos_g) / (phase_width**2)) + floor

    re_o = jnp.real(own_resp)[:, None]
    mag_o = jnp.abs(own_resp)[:, None] + TINY
    cos_o = re_o / mag_o
    gated_o = jnp.maximum(re_o, 0.0) * jnp.exp(-2.0 * (1.0 - cos_o) / (phase_width**2)) + floor
    own_log = jnp.log(jnp.maximum(re_o[:, 0], 1e-9 * mag_o[:, 0]) + TINY)

    # 1. Credit: phase-gated softmax share weighted by a +/-50-cent Lorentzian bell around target_hz
    away_g = 12.0 * jnp.abs(jnp.log2(hz_grid[None, :] / target_hz[:, None]))
    all_strength = jnp.concatenate([gated_g, gated_o], axis=1)
    all_away = jnp.concatenate([away_g, jnp.zeros_like(re_o)], axis=1)
    weight = jax.nn.softmax(FOCUS * jnp.log(all_strength + TINY), axis=-1)
    credit = 1.0 / (1.0 + (all_away / WIDTH) ** 2)
    loss_credit = -jnp.mean(jnp.log(jnp.sum(weight * credit, axis=-1) + TINY))

    # 2. Margin: target gain must clear worst rival (>=50 cents away, grid + sub-grid crossings) by `margin`
    freq_c, strength_c = in_step(grid_resp, hz_grid)
    away_c = 12.0 * jnp.abs(jnp.log2(freq_c / target_hz[:, None]))
    rival_c_logs = jnp.where((away_c >= 0.5) & (strength_c > 0), jnp.log(strength_c + TINY), -1e4)
    rival_g_logs = jnp.where(away_g >= 0.5, jnp.log(gated_g + TINY), -1e4)
    worst_rival = jax.nn.logsumexp(FOCUS * jnp.concatenate([rival_c_logs, rival_g_logs], axis=1), axis=-1) / FOCUS
    loss_margin = jnp.mean(jax.nn.softplus(FOCUS * (worst_rival - own_log + jnp.log(margin))) / FOCUS)

    # 3. Phase: align target open-loop phase to 0 degrees
    loss_phase = jnp.mean(1.0 - cos_o[:, 0])
    return loss_credit + loss_margin + loss_phase


def impulse_response(
    brd: Board,
    p: dict,
    images,
    span: float = SPAN,
    rate: int = RATE,
    chunk: int = 256,
    image_batch: int = 32,
) -> np.ndarray:
    """Causal open-loop impulse response h(t) via doubled-FFT complex-frequency unwrap."""
    imgs = np.asarray(images)
    single = imgs.ndim == 1
    imgs2d = np.atleast_2d(imgs)
    n = int(span * rate)
    fft_span = 2.0 * span
    n_fft = int(fft_span * rate)
    fade = np.log(1e3) / fft_span
    hz = np.arange(1, n_fft // 2) / fft_span
    w = jnp.asarray(2 * np.pi * hz + 1j * fade)
    t = np.arange(n_fft) / rate

    taper = np.cos(0.5 * np.pi * np.clip((hz - BAND_TOP[0]) / (BAND_TOP[1] - BAND_TOP[0]), 0, 1)) ** 2
    solve = jax.jit(lambda x, ws: jax.vmap(lambda u: amplifier(u) * tap_admittance(brd, p, x, u))(ws).T)

    out = np.empty((len(imgs2d), n), dtype=np.float64)
    for b0 in range(0, len(imgs2d), image_batch):
        xb = jnp.asarray(imgs2d[b0 : b0 + image_batch])
        resp = np.concatenate([np.asarray(solve(xb, w[i : i + chunk])) for i in range(0, len(hz), chunk)], axis=1)
        spec = np.zeros((len(xb), n_fft // 2 + 1), dtype=np.complex128)
        spec[:, 1 : len(hz) + 1] = np.conj(resp * taper[None, :])
        h = (np.fft.irfft(spec, n_fft, axis=-1) * np.exp(fade * t)[None, :])[:, :n]
        h[:, 0] = 0.0
        out[b0 : b0 + len(xb)] = h
    return out[0] if single else out


def nyquist_crossing(h: np.ndarray, rate: int = RATE, min_hz: float = 20.0, pad_factor: int = 8) -> tuple[float, float, float]:
    """Dominant zero-phase crossing of impulse response `h`: `(best_hz, best_strength, runner_up_ratio)`."""
    pad = pad_factor * len(h)
    fine = np.fft.rfftfreq(pad, 1 / rate)
    mask = fine > min_hz
    spec = np.conj(np.fft.rfft(h, pad))[mask]
    freq, strength = map(np.asarray, in_step(spec, fine[mask]))
    order = np.argsort(-strength)
    best = int(order[0])
    best_strength = float(strength[best])
    runner_up = float(strength[order[1]] / best_strength) if len(order) > 1 and best_strength > 0 else 0.0
    return float(freq[best]), best_strength, runner_up


def settle_from_impulse(
    h: np.ndarray,
    drive: float = DRIVE,
    max_seconds: float = 30.0,
    seed: int = 0,
    rate: int = RATE,
) -> dict:
    """Step `u[i] = tanh(gain * (h * u)[i]) + 1e-6 * noise` in 2 s blocks until pitch and RMS stabilize."""
    n = len(h)
    pred, max_strength, runner_up = nyquist_crossing(h, rate=rate)
    gain = drive / max_strength

    back = h[::-1].copy()
    rng = np.random.default_rng(seed)
    block = 2 * rate
    push = np.zeros(n + int(max_seconds * rate))
    previous, out = None, None
    for start in range(n, len(push), block):
        for i in range(start, start + block):
            push[i] = np.tanh(gain * (back[:-1] @ push[i - n + 1 : i])) + 1e-6 * rng.normal()
        last = push[start + block - rate : start + block]
        power = np.abs(np.fft.rfft(last * np.hanning(rate), 1 << 16)) ** 2
        f = np.fft.rfftfreq(1 << 16, 1 / rate)
        pitch, level = f[power.argmax()], np.sqrt(np.mean(last**2))
        out = {
            "pitch": float(pitch),
            "purity": float(power[np.abs(f / pitch - 1) < 0.03].sum() / power.sum()),
            "seconds": (start + block - n) / rate,
            "settled": False,
            "predicted": pred,
            "runner_up": runner_up,
            "gain": float(gain),
        }
        if previous and level > 0.05 and abs(pitch / previous[0] - 1) < 1e-3 and abs(level / previous[1] - 1) < 1e-2:
            out["settled"] = True
            break
        previous = (pitch, level)
    return out


def settle(brd: Board, p: dict, image, drive: float = DRIVE, max_seconds: float = 30.0, seed: int = 0) -> dict:
    """Close the saturating feedback loop on one image and step until steady state."""
    h = impulse_response(brd, p, image)
    return settle_from_impulse(h, drive=drive, max_seconds=max_seconds, seed=seed)


def evaluate(brd: Board, p: dict, images, labels, drive: float = DRIVE, max_seconds: float = 30.0, settle_workers: int = 6) -> dict:
    """Settle the physical closed loop on every image and compute accuracy, settling, and purity metrics."""
    impulses = impulse_response(brd, p, images)

    def run_one(args):
        k, h, label = args
        row = settle_from_impulse(h, drive=drive, max_seconds=max_seconds)
        label_int = int(label)
        cents_off = abs(1200.0 * np.log2(row["pitch"] / NOTES_HZ[label_int]))
        row.update(label=label_int, test_index=k, correct=bool(cents_off < CENTS), cents_off=round(float(cents_off), 1))
        return row

    items = [(k, impulses[k], labels[k]) for k in range(len(labels))]
    if settle_workers > 1:
        with ThreadPoolExecutor(max_workers=settle_workers) as pool:
            rows = list(pool.map(run_one, items))
    else:
        rows = [run_one(it) for it in items]

    per_digit = {
        str(d): {
            "correct": int(sum(r["label"] == d and r["correct"] for r in rows)),
            "total": int(sum(r["label"] == d for r in rows)),
        }
        for d in range(len(NOTES_HZ))
    }
    return {
        "images": len(rows),
        "parameters": PARAM_COUNT,
        "resonators": N_RESONATORS,
        "drive": drive,
        "correct": int(sum(r["correct"] for r in rows)),
        "settled": int(sum(r["settled"] for r in rows)),
        "mean_purity": float(np.mean([r["purity"] for r in rows])),
        "median_seconds_to_settle": float(np.median([r["seconds"] for r in rows])),
        "per_digit": per_digit,
        "rows": rows,
    }


def train(
    p: dict,
    data,
    epochs: int = 50,
    lr: float = 0.03,
    seed: int = 1,
    batch: int = 64,
    workers: int = 8,
    log=print,
) -> dict[str, jax.Array]:
    """Train all 219 parameters with Adam, cosine LR decay, and Wirtinger split-VJP sharding."""
    brd = board()
    targets_jnp = jnp.asarray(NOTES_HZ)
    base_grid = np.asarray(TRAIN_GRID_HZ, dtype=np.float64)
    grid_step = float(base_grid[1] - base_grid[0])
    n_grid = len(base_grid)
    parts = np.array_split(np.arange(n_grid + len(NOTES_HZ)), workers)
    pool = ThreadPoolExecutor(len(parts))

    respond = jax.jit(lambda q, x, hz, win: loop_response(brd, q, x, hz, window=win))
    pull = jax.jit(
        jax.grad(
            lambda q, x, hz, win, gre, gim: jnp.sum(
                jnp.real(r := loop_response(brd, q, x, hz, window=win)) * gre + jnp.imag(r) * gim
            )
        )
    )

    def obj(re, im, hz_g, labels, phase_w):
        full = re + 1j * im
        grid_r = full[:, :n_grid]
        own_r = full[jnp.arange(len(labels)), n_grid + labels]
        return loss_fn(grid_r, own_r, hz_g, targets_jnp[labels], phase_width=phase_w)

    wanted = jax.jit(jax.grad(obj, argnums=(0, 1)))

    @jax.jit
    def update(p, m, v, t, g, scale):
        out_p, out_m, out_v = {}, {}, {}
        for k in p:
            gk = jnp.nan_to_num(g[k])
            out_m[k] = 0.9 * m[k] + 0.1 * gk
            out_v[k] = 0.999 * v[k] + 0.001 * gk**2
            step = (out_m[k] / (1 - 0.9**t)) / (jnp.sqrt(out_v[k] / (1 - 0.999**t)) + 1e-8)
            out_p[k] = p[k] - scale * lr * step
        return out_p, out_m, out_v

    rng = np.random.default_rng(seed)
    x, y = jnp.asarray(data.x_train), jnp.asarray(data.y_train)
    m = {k: jnp.zeros_like(v) for k, v in p.items()}
    v = {k: jnp.zeros_like(v) for k, v in p.items()}
    eval_grid = np.arange(base_grid[0], base_grid[-1] + 0.5, 0.5)
    eval_parts = np.array_split(eval_grid, workers)
    eval_step = jax.jit(lambda q, xb, hz: loop_response(brd, q, xb, hz, window=0.0))

    def eval_val(q) -> int:
        out = []
        for i in range(0, len(data.x_val), 64):
            xb = jnp.asarray(data.x_val[i : i + 64])
            r = jnp.concatenate(list(pool.map(lambda hz: eval_step(q, xb, jnp.asarray(hz)), eval_parts)), axis=1)
            freq, strength = map(np.asarray, in_step(r, eval_grid))
            out.append(freq[np.arange(len(freq)), strength.argmax(axis=1)])
        pred_hz = np.concatenate(out)
        return int((1200.0 * np.abs(np.log2(pred_hz / NOTES_HZ[data.y_val])) < CENTS).sum())

    best_p, best_right = {k: jnp.array(val) for k, val in p.items()}, -1
    t = 0
    for epoch in range(epochs):
        progress = epoch / max(epochs - 1, 1)
        scale = 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * epoch / epochs))
        win = float(1.0 * (1.0 - min(1.0, progress / 0.7)))
        phase_w = float(0.8 + (0.2 - 0.8) * progress)
        order = rng.permutation(len(y))
        for start in range(0, len(order) - batch + 1, batch):
            idx = order[start : start + batch]
            t += 1
            xb = x[idx]
            shift = float(rng.uniform(0.0, grid_step))
            hz_g = base_grid + shift
            hz_all = np.concatenate([hz_g, NOTES_HZ])
            resp = jnp.concatenate(list(pool.map(lambda part: respond(p, xb, jnp.asarray(hz_all[part]), win), parts)), axis=1)
            gre, gim = wanted(jnp.real(resp), jnp.imag(resp), jnp.asarray(hz_g), y[idx], phase_w)
            pulls = list(pool.map(lambda part: pull(p, xb, jnp.asarray(hz_all[part]), win, gre[:, part], gim[:, part]), parts))
            g = {k: sum(gj[k] for gj in pulls) for k in pulls[0]}
            p, m, v = update(p, m, v, float(t), g, scale)
        if (epoch + 1) % 5 == 0 or (win == 0.0 and (epoch + 1) % 3 == 0) or epoch == 0 or epoch == epochs - 1:
            right = eval_val(p)
            if right > best_right:
                best_p, best_right = {k: jnp.array(val) for k, val in p.items()}, right
            if log:
                log(f"epoch {epoch + 1}/{epochs} (win={win:.2f}Hz, phi={phase_w:.2f}): val {right}/{len(data.y_val)} (best {best_right})")
    pool.shutdown(wait=False)
    return best_p


def save(path, p: dict) -> None:
    """Save the 6 physical parameter arrays (`pitch`, `rest`, `travel`, `res_pitch`, `res_damp`, `res_mass`)."""
    np.savez(path, **{k: np.asarray(p[k], dtype=np.float64) for k in PARAM_NAMES})


def load(path) -> dict[str, jax.Array]:
    """Load the 6 physical parameter arrays from `.npz`."""
    with np.load(path) as f:
        return {k: jnp.asarray(f[k]) for k in PARAM_NAMES}
