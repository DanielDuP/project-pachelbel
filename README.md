# Project Pachelbel

Code and checkpoints for [*How to fine-tune a model (to D major)*](https://daniel.du-pless.is/how-to-fine-tune-a-model-to-d-major). Refer to the blog post for derivations, interactive visualizations, and audio recordings.

This repository implements the 219-parameter singing string board described in the post: a simply-supported square plate coupled to 64 rigidly fretted uniform-gauge strings (one per pixel of an 8×8 handwritten digit), nine under-plate mass-spring-damper resonators on a `3 × 3` grid, and one colocated saturating `tanh` feedback loop. With zero digital readout weights, the closed physical loop self-oscillates onto a single pitch in just-intonation D major (`D3`–`C♯4`) to classify digits `0`–`6`.

## Setup and reproduction

Prerequisites: Python 3.13+ and [`uv`](https://docs.astral.sh/uv/).

Install dependencies and run the test suite:

```sh
uv sync
uv run pytest
```

Evaluate the bundled 219-parameter checkpoint (`checkpoints/ep50.npz`) on all 190 held-out test digits via closed-loop time-domain settling:

```sh
uv run pachelbel eval
```

Train the 219-parameter board from scratch (~6.5 minutes on CPU) and run closed-loop test evaluation:

```sh
uv run pachelbel train
```

Reproduce the `scikit-learn` digital baselines and render the four-voice Pachelbel's Canon stereo WAV tracks (`ep50` + `curated`, or all five training checkpoints with `--all-checkpoints`):

```sh
uv run pachelbel baselines
uv run pachelbel canon --all-checkpoints
```

## Task and evaluation protocol

- **Dataset:** `scikit-learn` 8×8 optical handwritten digits (`load_digits`, normalized to `[0, 1]`), stratified split `seed = 1` (`1257 / 270 / 270`), filtered to classes `0`–`6` (`884` train / `190` validation / `190` test; chance = `14.3%`).
- **Target scale:** Just-intonation D major above `D3 = 146.83 Hz` with ratios `[1, 9/8, 5/4, 4/3, 3/2, 5/3, 15/8]` (`D3, E3, F♯3, G3, A3, B3, C♯4`).
- **Parameters (`219` total):** `64` open string pitches (`pitch`), `64` resting fret logits (`rest`), `64` ink-driven fret travel distances (`travel`), and `9 × 3` under-plate resonator pitches, damping ratios, and masses (`res_pitch`, `res_damp`, `res_mass`) at `{0.25, 0.5, 0.75}²`.
- **Training:** Adam ($\beta_1 = 0.9$, $\beta_2 = 0.999$, `lr = 0.03` cosine-decayed to `0.1×`), batch size `64`, `50` epochs, `137` jittered frequency bins (`80–556 Hz` in `3.5 Hz` steps) plus `7` target pitches (`144` frequencies/step) on the three-term `Credit + Margin + Phase` objective. Complex Laplace smoothing anneals linearly from `1.0 Hz` to `0.0 Hz` over the first 70% of training; phase-cone width $\sigma_\phi$ anneals from `0.8` to `0.2 rad`. Validation selects the best checkpoint on a `0.5 Hz` real-axis grid (`0.0 Hz` damping).
- **Inference:** Exact causal `2.0 s` impulse response (`4.0 s` doubled FFT at `4000 Hz`), stepped for `30 s` through `u[n] = tanh(g * (h * u)[n]) + 1e-6 * noise` under amplitude-only automatic gain control (`g *= exp(0.005 * (1 - mean(u_block**2) / 0.18))` every `25 ms` from `g_0 = 9.0`). A prediction counts as correct when the settled fundamental lies within `±50 cents` of the target note.

## Results

### Classifier comparison (digits 0–6, 190 held-out test images)

| Model | Parameters | Digital readout weights | Test correct | Test accuracy |
|---|---:|---:|---:|---:|
| **Singing string board (`ep50.npz`)** | **219** | **0** | **169 / 190** | **88.9%** |
| `MLPClassifier(hidden_layer_sizes=(3,))` | 223 | 223 | 179 / 190 | 94.2% |
| `LogisticRegression` | 455 | 455 | 187 / 190 | 98.4% |
| `MLPClassifier(hidden_layer_sizes=(64,))` | 4,615 | 4,615 | 188 / 190 | 98.9% |
| `SVC(kernel="rbf")` | — | — | 187 / 190 | 98.4% |

On the 190 held-out test digits, `ep50.npz` settles onto a pure tone on `190 / 190` images (`100.0%`) with `99.88%` mean fundamental purity (`99.33%` min; energy within `±3%` of the sung pitch). *(A faster two-stage AGC settles in a `3.0 s` median at `86.8%` / `165 / 190` accuracy.)*

Per-digit test recall on `ep50.npz`:

| Digit | Note | Target (Hz) | Test correct | Recall |
|---:|---|---:|---:|---:|
| `0` | `D3` | 146.83 | 26 / 27 | 96.3% |
| `1` | `E3` | 165.19 | 23 / 27 | 85.2% |
| `2` | `F♯3` | 183.54 | 23 / 27 | 85.2% |
| `3` | `G3` | 195.78 | 24 / 28 | 85.7% |
| `4` | `A3` | 220.25 | 24 / 27 | 88.9% |
| `5` | `B3` | 244.72 | 22 / 27 | 81.5% |
| `6` | `C♯4` | 275.31 | 27 / 27 | 100.0% |

### Pachelbel's Canon checkpoint progression (441 score notes across four voices)

| Track | Checkpoint | Held-out test accuracy | In-tune Canon notes (`441` total) | Mean pitch purity |
|---|---|---:|---:|---:|
| `ep0` | Untrained initialization | 8.4% (`16 / 190`) | 6.6% (`29 / 441`) | 99.89% |
| `ep5` | Epoch 5 | 49.5% (`94 / 190`) | 53.5% (`236 / 441`) | 99.89% |
| `ep15` | Epoch 15 | 70.5% (`134 / 190`) | 77.6% (`342 / 441`) | 99.85% |
| `ep50` | Epoch 50 | 88.9% (`169 / 190`) | 88.9% (`392 / 441`) | 99.87% |
| `curated` | `ep50` on `<25¢` held-out test pool | 100.0% (curated pool) | 100.0% (`441 / 441`) | 99.89% |

### Summary of ablations reported in the post

The repository ships only the final 219-parameter model and three-term objective; the parameter, loss, and octave ablations discussed in the post are summarized below for reference.

#### Leave-one-out parameter ablations (from the 219-parameter baseline)

| Group | Ablation | Parameters | Test correct | Test accuracy | Δ vs. baseline | Settled |
|---|---|---:|---:|---:|---:|---:|
| **Baseline** | All `219` parameters active | 219 | 169 / 190 | 88.9% | — | 188 / 190 |
| **Fingers (`128p`)** | Fix rest position (`rest = 0`) | 155 | 148 / 190 | 77.9% | −11.1 pp | 189 / 190 |
| | Fix travel distance (`travel = −2.0`) | 155 | 62 / 190 | 32.6% | −56.3 pp | 189 / 190 |
| **Strings (`64p`)** | Fix open pitch (`146.83 Hz`) | 155 | 143 / 190 | 75.3% | −13.7 pp | 187 / 190 |
| **Resonators (`27p`)** | Fix pitch (`140–290 Hz` log-spaced) | 210 | 155 / 190 | 81.6% | −7.4 pp | 190 / 190 |
| | Fix mass (`0.01` uniform) | 210 | 149 / 190 | 78.4% | −10.5 pp | 190 / 190 |
| | Fix damping (`0.03` uniform) | 210 | 151 / 190 | 79.5% | −9.5 pp | 181 / 190 |
| | Remove all 9 resonators (bare plate) | 192 | 117 / 190 | 61.6% | −27.4 pp | 190 / 190 |

#### Loss-function ablations (219-parameter board, strict written octave)

| Category | Objective | Test correct | Test accuracy | Settled |
|---|---|---:|---:|---:|
| **Baseline** | Credit + Margin + Phase | 169 / 190 | 88.9% | 188 / 190 |
| **Single-term collapses** | Unified margin (`m = 1.15`) | 164 / 190 | 86.3% | 165 / 190 |
| | Unified margin (`m = 1.35`) | 160 / 190 | 84.2% | 185 / 190 |
| | Unified margin (`σ_φ: 0.8 → 0.35`) | 156 / 190 | 82.1% | 176 / 190 |
| | Frequency cross-entropy | 118 / 190 | 62.1% | 180 / 190 |
| | Credit-bell cross-entropy | 82 / 190 | 43.2% | 190 / 190 |
| **Term & schedule cuts** | Drop Phase (Credit + Margin) | 160 / 190 | 84.2% | 189 / 190 |
| | Drop Credit (Margin + Phase) | 160 / 190 | 84.2% | 190 / 190 |
| | Drop annealing schedules & jitter (unified margin) | 127 / 190 | 66.8% | 183 / 190 |

#### Octave-freedom comparison (`±0` vs. `±1` octave allowed)

| Board | Parameters | Resonators | Mode | Test correct | Test accuracy | Written octave | `+1` octave |
|---|---:|---:|---|---:|---:|---:|---:|
| Earlier compliant prototype | 531 | 49 | Strict written octave | 164 / 190 | 86.3% | 164 | 0 |
| Earlier compliant prototype | 531 | 49 | `±1` octave allowed | 169 / 190 | 88.9% | 118 | 51 (`2 → F♯4`, `3 → G4`) |
| Minimal rigid-fret board | 219 | 9 | Strict written octave | 169 / 190 | 88.9% | 169 | 0 |
| Minimal rigid-fret board | 219 | 9 | `±1` octave allowed | 153 / 190 | 80.5% | 128 | 25 (`0 → D4`) |

## Repository structure

- `src/pachelbel/board.py` — Plate standing-wave modes, `cot` rigid-fret strings, `3 × 3` under-plate resonators, three-term Nyquist loss, Adam training loop, and time-domain `tanh` loop settling.
- `src/pachelbel/data.py` — Stratified `scikit-learn` 8×8 handwritten digit split (`0`–`6`) and digital baselines.
- `src/pachelbel/score.py` — LilyPond parser and 441-note event generator for Pachelbel's Canon in D.
- `src/pachelbel/canon.py` — Stereo four-voice Canon synthesizer, octave board-size resampler, and checkpoint mixer.
- `checkpoints/` — Pretrained 219-parameter weights (`ep0.npz`, `ep5.npz`, `ep15.npz`, `ep50.npz`).

## License

Released under the [MIT License](LICENSE).
