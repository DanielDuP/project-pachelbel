"""Four-voice Pachelbel's Canon rendered from held-out handwritten digits on the 219-parameter board."""

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time
import wave

import numpy as np

from . import board as bd
from .data import load_digit_split
from .score import events as score_events

AUDIO_RATE = 44100
LOOP_RATE = bd.RATE
BPM = 56.0
PAD = 0.1
MAX_SECONDS = 28.0
HALL_AMOUNT = 0.35

VOICES = ("Violin I", "Violin II", "Violin III", "Bass")
PAN = (0.35, 0.65, 0.2, 0.8)
PITCH_CLASS = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
D_MAJOR_PITCH_CLASSES = (2, 4, 6, 7, 9, 11, 1)  # D, E, F#, G, A, B, C#


def beat_times(last_beat: float, final_beat: float, slow_beats: float = 4.0, slow_to: float = 0.72):
    """Map beat positions to seconds at quarter = 56 BPM with a final-bar ritardando."""
    grid = np.arange(0, last_beat + 0.25, 0.25)
    tempo = np.where(
        grid < final_beat - slow_beats,
        1.0,
        1.0 - (1 - slow_to) * np.clip((grid - (final_beat - slow_beats)) / slow_beats, 0, 1),
    )
    seconds = np.concatenate([[0.0], np.cumsum(0.25 * 60.0 / (BPM * tempo))[:-1]])
    return lambda beat: float(np.interp(beat, grid, seconds))


def hall(audio: np.ndarray, amount: float, seconds: float = 1.8, seed: int = 0) -> np.ndarray:
    """Add stereo synthetic hall reverberation."""
    if not amount:
        return audio
    rng = np.random.default_rng(seed)
    n = int(seconds * AUDIO_RATE)
    t = np.arange(n) / AUDIO_RATE
    out = np.zeros((audio.shape[0] + n - 1, 2))
    for ch in range(2):
        tail = rng.normal(size=n) * np.exp(-6.9 * t / seconds) * (t > 0.012)
        tail /= np.sqrt(np.sum(tail**2))
        size = 1 << int(np.ceil(np.log2(out.shape[0])))
        wet = np.fft.irfft(np.fft.rfft(audio[:, ch], size) * np.fft.rfft(tail, size), size)[: out.shape[0]]
        out[: audio.shape[0], ch] += audio[:, ch]
        out[:, ch] += amount * wet
    return out


def digit_for(event: dict) -> int:
    """Map a score event's pitch class to digit 0..6 (D, E, F#, G, A, B, C#)."""
    pitch = event["written"] % 12 if event.get("written") is not None else PITCH_CLASS[event["note"].rstrip("0123456789")]
    return D_MAJOR_PITCH_CLASSES.index(pitch)


def octave_of(event: dict) -> int:
    """Octave offset relative to the board's base D3..C#4 register."""
    if event.get("written") is not None:
        return (event["written"] - 50) // 12
    name = event["note"]
    midi = 12 * (int(name[-1]) + 1) + PITCH_CLASS[name[:-1]]
    return (midi - 50) // 12


def resized(sound: np.ndarray, octaves: int) -> np.ndarray:
    """Scale physical board dimensions by 2**(-octaves) via time-resampling."""
    if not octaves:
        return sound
    step = 2.0**octaves
    return np.interp(np.arange(0, len(sound) - 1, step), np.arange(len(sound)), sound)


def build_score_plan(data) -> tuple[list[dict], int, dict[int, float], dict[int, float]]:
    """Precompute all 441 Canon events, timestamps, held-out test digit assignments, and required lengths."""
    events = score_events()
    final_beat = max(n["beat"] for n in events)
    when = beat_times(final_beat + 4, final_beat)
    total_dry = when(final_beat) + max(3.0, when(final_beat + 4) - when(final_beat) + 1.0) + 2.5
    n_dry = int(total_dry * AUDIO_RATE)

    rng_pool = np.random.default_rng(42)
    test_pool: dict[int, list[int]] = {}
    for d in range(7):
        idx = np.flatnonzero(data.y_test == d).copy()
        rng_pool.shuffle(idx)
        test_pool[d] = [int(i) for i in idx]

    rng_perf = np.random.default_rng(0)
    used: dict[tuple[int, int], int] = {}
    max_need_test = {k: 2.0 for k in range(len(data.y_test))}
    max_need_digit = {d: 2.0 for d in range(7)}
    plan: list[dict] = []

    for n in events:
        digit = digit_for(n)
        voice = int(n["voice"])
        turn = used.get((voice, digit), voice)
        used[(voice, digit)] = turn + 1

        test_img = test_pool[digit][turn % len(test_pool[digit])]
        held = float(when(n["beat"] + n["beats"]) - when(n["beat"]))
        shift = int(octave_of(n))
        need = float((held + 0.6) * (2.0 ** max(shift, 0)))

        max_need_test[test_img] = max(max_need_test[test_img], need)
        max_need_digit[digit] = max(max_need_digit[digit], need)

        final = n["beat"] == final_beat
        swell = 0.45 + 0.55 * float(np.clip(n["beat"] / 52.0, 0.0, 1.0))
        accent = 1.15 if n["beat"] % 4 == 0 else (1.07 if n["beat"] % 2 == 0 else 1.0)
        strike = swell * accent * (1.15 if voice == 3 else 1.0)
        start = float(when(n["beat"]) + rng_perf.normal() * 0.006)
        if final:
            strike = 1.35
            start = float(when(n["beat"]) + 0.07 * (3 - voice if voice < 3 else 0) + (0.0 if voice == 3 else 0.07))

        plan.append(
            {
                "voice": voice,
                "note": n["note"],
                "digit": digit,
                "shift": shift,
                "turn": turn,
                "held": held,
                "start": max(start, 0.0),
                "s0": int(max(start, 0.0) * AUDIO_RATE),
                "strike": float(strike),
                "pan": float(PAN[voice]),
                "img": test_img,
                "cimg": -1,
            }
        )
    return plan, n_dry, max_need_test, max_need_digit


def settle_and_record_one(args) -> dict:
    """Settle the physical closed loop on one held-out test digit and capture its steady-state waveform."""
    k, h, label, need = args
    _, max_strength, _ = bd.nyquist_crossing(h, rate=LOOP_RATE)
    seg_len = int((need + 2.0 * PAD) * LOOP_RATE)
    pad_fine = int(PAD * AUDIO_RATE)
    fine_len = int(seg_len * AUDIO_RATE / LOOP_RATE) - 2 * pad_fine

    if (not np.isfinite(max_strength)) or max_strength <= 0.0:
        return {"index": k, "label": label, "settled": False, "pitch": 0.0, "purity": 0.0, "cents_off": float("inf"), "ok": False, "wav": np.zeros(fine_len)}

    gain = bd.DRIVE / max_strength
    n = len(h)
    back_trim = h[::-1][:-1].copy()
    rng = np.random.default_rng(0)
    block = 2 * LOOP_RATE
    max_steps = int(MAX_SECONDS * LOOP_RATE)
    extra_steps = math.ceil(need + 2.0 * PAD) * LOOP_RATE

    push = np.zeros(n + max_steps + extra_steps, dtype=np.float64)
    hann = np.hanning(LOOP_RATE)
    freqs = np.fft.rfftfreq(1 << 16, 1.0 / LOOP_RATE)

    previous, settled, end_idx = None, False, n
    for start in range(n, n + max_steps, block):
        for i in range(start, start + block):
            push[i] = np.tanh(gain * (back_trim @ push[i - n + 1 : i])) + 1e-6 * rng.normal()
        end_idx = start + block
        last = push[end_idx - LOOP_RATE : end_idx]
        power = np.abs(np.fft.rfft(last * hann, 1 << 16)) ** 2
        pitch = float(freqs[power.argmax()])
        level = float(np.sqrt(np.mean(last**2)))
        if previous is not None and level > 0.05 and previous[0] > 0.0 and abs(pitch / previous[0] - 1.0) < 1e-3 and abs(level / previous[1] - 1.0) < 1e-2:
            settled = True
            break
        previous = (pitch, level)

    for i in range(end_idx, end_idx + extra_steps):
        push[i] = np.tanh(gain * (back_trim @ push[i - n + 1 : i])) + 1e-6 * rng.normal()

    segment = push[end_idx + extra_steps - seg_len : end_idx + extra_steps].copy()
    last_sec = segment[-LOOP_RATE:]
    power = np.abs(np.fft.rfft(last_sec * hann, 1 << 16)) ** 2
    pitch = float(freqs[power.argmax()])
    total_power = float(power.sum())
    if pitch > 0.0 and total_power > 0.0:
        purity = float(power[np.abs(freqs / pitch - 1.0) < 0.03].sum() / total_power)
        cents_off = float(abs(1200.0 * np.log2(pitch / bd.NOTES_HZ[label])))
        ok = bool(cents_off < bd.CENTS)
    else:
        purity, cents_off, ok = 0.0, float("inf"), False

    segment -= float(np.mean(segment))
    edge = int(PAD * LOOP_RATE)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(edge) / edge))
    segment[:edge] *= ramp
    segment[-edge:] *= ramp[::-1]

    fine = np.fft.irfft(np.fft.rfft(segment), int(len(segment) * AUDIO_RATE / LOOP_RATE)) * (AUDIO_RATE / LOOP_RATE)
    return {"index": k, "label": label, "settled": settled, "pitch": pitch, "purity": purity, "cents_off": cents_off, "ok": ok, "wav": fine[pad_fine:-pad_fine]}


def simulate_checkpoint(name: str, brd: bd.Board, p: dict, data, needs_by_image: dict[int, float], settle_workers: int = 6) -> list[dict]:
    t0 = time.time()
    impulses = bd.impulse_response(brd, p, data.x_test)
    items = [(k, impulses[k], int(data.y_test[k]), float(needs_by_image[k])) for k in range(len(data.y_test))]
    with ThreadPoolExecutor(max_workers=settle_workers) as pool:
        results = list(pool.map(settle_and_record_one, items))
    n_right = sum(r["ok"] for r in results)
    print(f"[{name}] Settled {len(results)} test digits in {time.time() - t0:.1f}s: {n_right}/{len(results)} ({100.0 * n_right / len(results):.1f}%)", flush=True)
    return results


def mix_track(track_id: str, plan: list[dict], n_dry: int, results: list[dict], use_curated: bool, out_dir: Path) -> dict:
    audio = np.zeros((n_dry, 2), dtype=np.float64)
    sounds: dict[tuple[int, float, int], np.ndarray] = {}
    note_stats: list[list] = []

    for ev in plan:
        img_idx = ev["cimg"] if use_curated else ev["img"]
        held, shift = ev["held"], ev["shift"]
        key = (img_idx, round(held, 3), shift)
        if key not in sounds:
            t = np.arange(int((held + 0.5) * AUDIO_RATE)) / AUDIO_RATE
            envelope = (1.0 - np.exp(-t / 0.03)) * np.where(t < held, 1.0, np.exp(-(t - held) / 0.1))
            held_sound = resized(results[img_idx]["wav"], shift)[: len(t)]
            sound = held_sound * envelope[: len(held_sound)]
            sounds[key] = sound * (0.6 / max(float(np.abs(sound).max()), 0.25))

        snd = sounds[key]
        s0, strike, pan = ev["s0"], ev["strike"], ev["pan"]
        audio[s0 : s0 + len(snd), 0] += strike * np.cos(0.5 * np.pi * pan) * snd
        audio[s0 : s0 + len(snd), 1] += strike * np.sin(0.5 * np.pi * pan) * snd
        r = results[img_idx]
        note_stats.append([round(float(r["purity"]), 3), 1 if r["ok"] else 0, round(float(r["pitch"]), 1)])

    audio_wet = hall(audio, HALL_AMOUNT, seed=0)
    max_amp = float(np.abs(audio_wet).max())
    if max_amp > 0.0:
        audio_wet = 0.89 * audio_wet / max_amp

    wav_path = out_dir / f"canon-{track_id}.wav"
    pcm = np.clip(np.round(audio_wet * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(AUDIO_RATE)
        w.writeframes(pcm.tobytes())

    canon_right = sum(s[1] for s in note_stats)
    canon_acc = canon_right / len(note_stats)
    mean_purity = float(np.mean([results[ev["cimg"] if use_curated else ev["img"]]["purity"] for ev in plan]))
    test_acc = 1.0 if use_curated else (sum(r["ok"] for r in results) / len(results))
    print(f"[mix:{track_id:>7s}] {wav_path} | score_notes={canon_right}/{len(note_stats)} ({100.0 * canon_acc:.1f}%) | purity={100.0 * mean_purity:.2f}%", flush=True)
    return {"track_id": track_id, "wav_path": str(wav_path), "duration": audio_wet.shape[0] / AUDIO_RATE, "test_acc": test_acc, "canon_acc": canon_acc, "mean_purity": mean_purity, "note_stats": note_stats}


def render_canon(
    checkpoint: Path = Path("checkpoints/ep50.npz"),
    out_dir: Path = Path("runs/canon"),
    all_checkpoints: bool = False,
    checkpoints_dir: Path = Path("checkpoints"),
    settle_workers: int = 6,
) -> dict:
    """Render stereo Pachelbel's Canon WAV tracks from held-out test digits."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    brd = bd.board()
    p50 = bd.load(checkpoint)
    data = load_digit_split(seed=1)

    plan, n_dry, max_need_test, max_need_digit = build_score_plan(data)
    needs_ep50 = {k: max_need_digit[int(data.y_test[k])] for k in range(len(data.y_test))}

    tracks_to_sim = []
    if all_checkpoints:
        for tid, label in (("ep0", "Ep 0"), ("ep5", "Ep 5"), ("ep15", "Ep 15")):
            tracks_to_sim.append((tid, label, bd.load(Path(checkpoints_dir) / f"{tid}.npz"), max_need_test))
    tracks_to_sim.append(("ep50", "Ep 50", p50, needs_ep50))

    sim_by_id = {tid: simulate_checkpoint(tid, brd, p_cp, data, needs, settle_workers=settle_workers) for tid, _, p_cp, needs in tracks_to_sim}

    res_ep50 = sim_by_id["ep50"]
    rng_cur = np.random.default_rng(42)
    curated_pool = {}
    for d in range(7):
        idx = np.array([r["index"] for r in res_ep50 if r["label"] == d and r["cents_off"] < 25.0], dtype=int)
        rng_cur.shuffle(idx)
        curated_pool[d] = idx.tolist()
    for ev in plan:
        ev["cimg"] = ev["img"] if res_ep50[ev["img"]]["cents_off"] < 25.0 else curated_pool[ev["digit"]][ev["turn"] % len(curated_pool[ev["digit"]])]

    mix_specs = [(tid, label, sim_by_id[tid], False) for tid, label, _, _ in tracks_to_sim] + [("curated", "Curated", res_ep50, True)]
    reports = {}
    checkpoints_meta = []
    for tid, label, res, is_curated in mix_specs:
        rep = mix_track(tid, plan, n_dry, res, is_curated, out_dir)
        reports[tid] = rep
        checkpoints_meta.append({"id": tid, "label": label, "testAcc": round(rep["test_acc"], 4), "canonAcc": round(rep["canon_acc"], 4), "meanPurity": round(rep["mean_purity"], 4), "noteStats": rep["note_stats"]})

    meta = {
        "duration": round(next(iter(reports.values()))["duration"], 6),
        "voices": list(VOICES),
        "images": np.round(data.x_test * 16.0).astype(int).tolist(),
        "notes": [{"v": ev["voice"], "n": ev["note"], "d": ev["digit"], "t": round(ev["start"], 3), "l": round(ev["held"], 3), "img": ev["img"], "cimg": ev["cimg"]} for ev in plan],
        "checkpoints": checkpoints_meta,
    }
    (out_dir / "canon-checkpoints.json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")
    return reports
