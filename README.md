# Soccer Next-Pass Predictor — Part A (Data, ML Models & 2D Tactical Visualizer)

Real-time soccer next-pass prediction built around a clean canonical 2D coordinate contract designed so **Part B (Broadcast CV: YOLO + ByteTrack + Pitch Homography)** can plug directly into Part A's inference API and 2D tactical pitch renderer with zero glue rewrites.

![Held-out match live tactical radar preview](artifacts/demos/demo_keyframe_creative.png)

---

## Architecture & Part A ↔ Part B Seam

```
soccer-pass-predictor/
├── src/soccer_pass/
│   ├── schema/        # Canonical 105m x 68m FrameState contract (Part A <-> Part B seam)
│   ├── data/          # Reproducible SkillCorner Open Data downloader, parser & match splits
│   ├── features/      # 61 pure-FrameState geometric, lane, pressure, space & relative features
│   ├── model/         # Heuristic baselines, LightGBM softmax ranker, Set-Attention NN & API
│   └── viz/           # Reusable 2D tactical pitch renderer, EMA smoother & MP4/GIF exporter
├── scripts/           # End-to-end reproducible CLI pipeline
├── artifacts/
│   ├── models/        # Saved production Ensemble + standalone LightGBM artifacts
│   ├── reports/       # Offline benchmark summary, feature importances & calibration plots
│   └── demos/         # Rendered 15s tracking clip + 20s held-out tactical demo MP4/GIF
└── tests/             # Unit & integration tests (schema, invariance, inference, renderer)
```

### Canonical Coordinate Contract (`soccer_pass.schema`)
- **Pitch size:** Standard `105.0 m × 68.0 m` (source pitches like `104 × 68 m` are linearly rescaled at ingestion).
- **Origin & axes:** Center spot `(0.0, 0.0)`, `x ∈ [-52.5, +52.5] m`, `y ∈ [-34.0, +34.0] m` (right-handed: `+y` is top touchline / left wing when attacking left-to-right).
- **Attacking-direction normalization:** At feature/model time, frames where the possessing team attacks `right_to_left` are rotated **180°** around the center spot `(x, y, vx, vy) -> (-x, -y, -vx, -vy)` — preserving pitch chirality so the possessing team always attacks toward `(+52.5, 0.0)`.
- **Strictly causal kinematics:** Velocities `(vx, vy)` are estimated via trailing linear regression over `[t-4..t]` (zero future look-ahead), matching real-time broadcast CV.
- **Broadcast-realistic variable visibility:** Feature extraction and both models handle any variable number of visible teammates (`N >= 1`) and opponents (`M >= 0`), and were trained with mixed full-pitch + broadcast-FOV visibility.

### Public Interfaces for Part B

```python
from soccer_pass.schema import FrameState, PlayerState, BallState
from soccer_pass.model import predict_pass_options
from soccer_pass.viz import render_frame, PassProbabilitySmoother

# 1. Stateless calibrated inference (returns {teammate_id: prob}, summing to 1.0)
probs = predict_pass_options(frame_state)

# 2. Reusable 2D pitch renderer (returns RGB uint8 HxWx3 NumPy array for split-screen compositing)
radar_rgb = render_frame(frame_state, probs)
```

---

## Reproducible Pipeline

```bash
# 1. Install dependencies (Python 3.12 via uv)
uv sync --python 3.12

# 2. Download all 19 closed SkillCorner Open Data matches (A-League 2024/25)
uv run python scripts/download_data.py --workers 4

# 3. Verify ingestion & 2D pitch renderer (~15s tracking clip)
uv run python scripts/render_tracking_clip.py --match-id 1886347 --start-frame 200 --duration-sec 15.0

# 4. Extract pre-pass decision snapshots (0.30s before release) & canonical features
uv run python scripts/prepare_dataset.py --lead-frames 3 --workers 6

# 5. Train models, evaluate baselines vs LightGBM vs Set-Attention NN & save artifacts
uv run python scripts/train_and_benchmark.py

# 6. Render polished 20s held-out match tactical demo (MP4 + GIF + keyframes)
uv run python scripts/render_demo.py --duration-sec 20.0 --interp 2

# 7. Run verification test suite
uv run pytest -v
```

---

## Offline Benchmark (3 Completely Unseen Held-Out Matches)

- **Dataset:** 19 closed SkillCorner A-League 2024/25 matches, **chronological match-level split** (13 train / 3 val / 3 unseen test: `2015213`, `2016236`, `2017461` — zero match leakage).
- **Decision Snapshot:** `0.30s` (3 frames at 10fps) prior to pass release, with strictly causal velocities and zero SkillCorner precomputed analytics columns.
- **Models:**
  - **Nearest Teammate** & **Heuristic Baseline** (fixed domain weights on distance, passing-lane openness, angular cover shadow, receiver space, and carrier velocity alignment; scalar validation temperature calibration).
  - **LightGBM Grouped-Softmax** trained with exact per-pass softmax cross-entropy gradients (`p - y`) and diagonal Hessians (`p(1-p)`).
  - **Set-Attention NN:** Compact permutation-equivariant 2-layer Transformer over variable-sized candidate teammate sets (`key_padding_mask`).
  - **Production Ensemble:** Validation-tuned log-linear pool (`0.55` LightGBM + `0.45` Set-Attention, `T = 0.950`).

### Held-Out Test — Full Pitch (All 10 Teammates, 2,206 Passes)

| Model | Top-1 Acc | Top-3 Acc | MRR | Log-Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Nearest Teammate | 23.03% | 60.15% | 0.4627 | 2.0172 | 0.8404 | 0.0055 |
| Heuristic Baseline | 40.75% | 74.25% | 0.5995 | 1.7890 | 0.7598 | 0.0112 |
| LightGBM (Full-Pitch Only) | 55.30% | 86.63% | 0.7187 | 1.2304 | 0.5771 | 0.0042 |
| LightGBM (Mixed-Vis) | 55.76% | 85.99% | 0.7200 | 1.2349 | 0.5808 | 0.0045 |
| Set-Attention NN | 53.90% | 86.49% | 0.7127 | 1.2514 | 0.5908 | 0.0053 |
| **Ensemble (LGBM + SetAttn)** | **55.89%** | **86.94%** | **0.7253** | **1.2048** | **0.5714** | **0.0039** |

### Held-Out Test — Broadcast Camera FOV (Avg 5.98 Visible Teammates, Part B Regime, 1,580 Passes)

| Model | Top-1 Acc | Top-3 Acc | MRR | Log-Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Nearest Teammate | 28.73% | 74.24% | 0.5376 | 1.5961 | 0.7713 | 0.0052 |
| Heuristic Baseline | 48.35% | 84.05% | 0.6742 | 1.3894 | 0.6721 | 0.0165 |
| LightGBM (Full-Pitch Only) | 61.01% | 91.84% | 0.7665 | 0.9956 | 0.5090 | 0.0074 |
| LightGBM (Mixed-Vis) | 61.71% | 92.97% | 0.7729 | 0.9824 | 0.5053 | 0.0095 |
| Set-Attention NN | 61.39% | 92.34% | 0.7710 | 0.9779 | 0.5030 | 0.0086 |
| **Ensemble (LGBM + SetAttn)** | **61.96%** | **93.10%** | **0.7768** | **0.9522** | **0.4919** | **0.0062** |

### Key Observations & Error Modes
1. **Top tactical drivers:** Angular passing-lane cover shadow (`min_def_angle_to_lane`, 15.6% gain) and carrier momentum alignment (`angle_to_carrier_vel`, 15.3% gain) dominate split gain, followed by dynamic ball-vs-defender interception margin (`pass_corridor_interception_margin`, 4.7%) and receiver speed/future separation.
2. **Mixed-visibility & set-attention synergy:** Training on both full-pitch and broadcast-FOV snapshots improves LightGBM on the single-camera Broadcast-FOV regime (+0.70 pts Top-1, +1.13 pts Top-3). In that variable-`N` regime, Set-Attention even edges LightGBM on Log-Loss (`0.9779` vs `0.9824`), and ensembling the two outperforms every individual model on all metrics (`ECE = 0.0039` full-pitch / `0.0062` FOV).
3. **Long-pass error mode:** Stratified accuracy is strong on short (`<12m`: 59.3% Top-1 / 91.7% Top-3 full-pitch; 63.1% / 95.1% FOV) and medium (`12–25m`: 62.0% / 89.3% full-pitch; 64.7% / 93.9% FOV) passes, while long switches/direct balls (`>=25m`: 28.5% Top-1 / 69.5% Top-3) remain inherently higher-entropy because aerial lofted passes bypass ground passing-lane geometry and depend on player gaze/body pose unavailable in 2D centroids.
4. **Creative passes (`<15%` predicted probability):** `18.2%` of completed held-out passes fall below 15% predicted probability — cleanly isolating line-breaking disguised passes and rapid switches for live tactical callouts.
