# Soccer Next-Pass Predictor

Real-time soccer next-pass prediction directly from broadcast TV footage: a modular computer-vision tracking & pitch-calibration pipeline converts raw broadcast video into canonical `105m × 68m` tracking trajectories (`FrameState`), feeding a calibrated **LightGBM + Set-Attention Transformer** ensemble (`61.96%` Top-1 / `93.10%` Top-3 / `0.0062` ECE on unseen broadcast-FOV matches, `0.75 ms/frame`) and a synchronized split-screen 2D tactical radar.

![Split-screen broadcast CV and live 2D pass-probability radar demo](artifacts/demos/broadcast_split_screen_demo.gif)

<details>
<summary>High-resolution split-screen keyframes across two broadcast matches (White vs Blue &amp; White vs Red)</summary>

**Match 1 (`2e57b9_0.mp4`, White vs Blue) — Live pass completion feedback &amp; adaptive toast placement:**
![Live broadcast split-screen pass completion feedback](artifacts/demos/broadcast_keyframe_pass.png)
![Live broadcast split-screen pass sequence with adaptive toast](artifacts/demos/broadcast_keyframe_sequence.png)

**Match 2 (`0bfacc_0.mp4`, White vs Red) — Zero-tuning generalization across stadiums, angles &amp; kits:**
![Second broadcast match generalization keyframe](artifacts/demos/broadcast_keyframe_0bfacc.png)

</details>

---

## End-to-End Architecture

```
Raw Broadcast TV Clip (MP4)
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Broadcast Computer Vision (`src/soccer_pass/cv/`)                      │
│  • YOLO11m player/GK/referee/ball + dedicated ball YOLO + BYTETracker   │
│  • YOLOv8x-pose 32-keypoint FIFA pitch calibration (RANSAC + optical-   │
│    flow fallback + 3×3 anchor-grid temporal homography smoothing)       │
│  • Back-number-resistant jersey + shorts CIE Lab clustering (turf-only  │
│    HSV mask, global consensus + 1-changepoint swap detection, GK lock)  │
│  • Strictly causal trailing-OLS kinematics + ball gap interpolation     │
│  • Hysteresis-debounced possession attribution & pass-event detection   │
└─────────────────────────────────────────────────────────────────────────┘
        │  Canonical `FrameState` (105m × 68m, center origin, +y far touchline)
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Feature Engineering, Pass Ensemble & 2D Radar (`schema/`,              │
│  `features/`, `model/`, `viz/`)                                         │
│  • 61 pure-FrameState geometric, cover-shadow, pressure & space features│
│  • Variable-N LightGBM Grouped-Softmax + Set-Attention NN ensemble      │
│  • EMA-smoothed Top-3 probabilities + live pass/creative-pass feedback  │
│  • Split-screen compositor: Broadcast turf arcs + 2D Tactical Radar     │
│    with adaptive toast placement & collision-free probability pills     │
└─────────────────────────────────────────────────────────────────────────┘
```

### Repository Layout

```
soccer-pass-predictor/
├── src/soccer_pass/
│   ├── schema/        # Canonical 105m x 68m FrameState contract (CV <-> ML seam)
│   ├── cv/            # Broadcast CV: YOLO + BYTETracker, 32-kp homography, teams, possession, compositor
│   ├── data/          # SkillCorner Open Data downloader, parser & chronological match splits
│   ├── features/      # 61 pure-FrameState geometric, lane, pressure, space & relative features
│   ├── model/         # Baselines, LightGBM softmax ranker, Set-Attention NN & stateless inference API
│   └── viz/           # Reusable 2D tactical pitch renderer, EMA smoother & H.264/GIF exporter
├── scripts/
│   ├── run_broadcast_pipeline.py   # End-to-end CLI for any broadcast MP4 -> JSONL + split-screen MP4/GIF
│   ├── download_data.py            # Download 19 SkillCorner Open Data matches
│   ├── prepare_dataset.py          # Extract pre-pass decision snapshots & canonical features
│   ├── train_and_benchmark.py      # Train & evaluate all models on unseen held-out matches
│   └── render_demo.py              # Render 2D tactical demo on held-out tracking matches
├── artifacts/
│   ├── models/        # Saved production Ensemble + standalone LightGBM weights
│   ├── reports/       # Offline benchmark metrics, feature importances & calibration plots
│   └── demos/         # Split-screen broadcast MP4/GIF/keyframes + held-out 2D radar demo
├── tests/             # Unit, regression & integration tests (16/16 passing)
└── LICENSE            # MIT License
```

---

## Quickstart: Run on Any Broadcast Soccer Clip

Pretrained soccer detection and pitch-keypoint weights (`martinjolif/yolo-football-player-detection`, `martinjolif/yolo-football-pitch-detection`, plus optional dedicated ball detector) are downloaded automatically on first run into `data/weights/`.

```bash
# 1. Install dependencies (Python 3.12 via uv, requires ffmpeg)
uv sync --python 3.12

# 2. Run end-to-end on ANY local wide-angle broadcast soccer MP4 clip
uv run python scripts/run_broadcast_pipeline.py \
  --video path/to/your_match_clip.mp4 \
  --start-sec 0 --duration-sec 16 \
  --out-mp4 artifacts/demos/custom_split_screen.mp4 \
  --out-gif artifacts/demos/custom_split_screen.gif

# Reproduce Showcase Match 1 (White vs Blue, 12s-28s)
uv run python scripts/run_broadcast_pipeline.py \
  --sample-clip 2e57b9_0.mp4 --start-sec 12 --duration-sec 16 \
  --team0-name "White Kit" --team0-acronym "WHT" \
  --team1-name "Blue Kit" --team1-acronym "BLU" \
  --tracks-out data/broadcast/tracks/2e57b9_0_12_28.jsonl

# Reproduce Showcase Match 2 (White vs Red, 0s-16s)
uv run python scripts/run_broadcast_pipeline.py \
  --sample-clip 0bfacc_0.mp4 --start-sec 0 --duration-sec 16 \
  --team0-name "White Kit" --team0-acronym "WHT" \
  --team1-name "Red Kit" --team1-acronym "RED" \
  --tracks-out data/broadcast/tracks/0bfacc_0_0_16.jsonl \
  --out-mp4 artifacts/demos/broadcast_split_screen_0bfacc.mp4 --no-gif

# 3. Iterate on overlays/inference instantly from saved JSONL tracks (zero CV re-run)
#    Add --debug-overlays to project the canonical FIFA pitch wireframe & 32 keypoints
uv run python scripts/run_broadcast_pipeline.py \
  --from-tracks data/broadcast/tracks/2e57b9_0_12_28.jsonl \
  --debug-overlays --no-gif \
  --out-mp4 artifacts/demos/debug_calibration.mp4

# 4. Run full verification test suite
uv run pytest -v
```

### Canonical Python Interface (`FrameState` Seam)

```python
from soccer_pass.model import predict_pass_options
from soccer_pass.viz import render_frame

# Stateless calibrated inference on any canonical FrameState (broadcast CV or tracking data)
probs = predict_pass_options(frame_state)       # {teammate_id: prob}, summing to 1.0

# Reusable 2D pitch renderer (RGB uint8 HxWx3 NumPy array)
radar_rgb = render_frame(frame_state, probs)
```

### Reproducing Offline Training & Benchmarks

```bash
uv run python scripts/download_data.py --workers 4
uv run python scripts/prepare_dataset.py --lead-frames 3 --workers 6
uv run python scripts/train_and_benchmark.py
uv run python scripts/render_demo.py --duration-sec 20.0 --interp 2
```

---

## Offline Benchmark (3 Completely Unseen Held-Out Matches)

- **Dataset:** 19 closed SkillCorner A-League 2024/25 matches, **chronological match-level split** (13 train / 3 val / 3 unseen test: `2015213`, `2016236`, `2017461` — zero match leakage).
- **Decision Snapshot:** `0.30s` (3 frames at 10fps) prior to pass release, with strictly causal velocities and zero SkillCorner precomputed analytics columns.
- **Broadcast-Realistic Training:** Feature extraction and both learned models support variable visible player counts (`N >= 1` teammates, `M >= 0` opponents) and were trained with mixed full-pitch + broadcast-FOV visibility.
- **Models:**
  - **Nearest Teammate** & **Heuristic Baseline** (fixed domain weights on distance, passing-lane openness, angular cover shadow, receiver space, and carrier velocity alignment; validation temperature calibration).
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

### Held-Out Test — Broadcast Camera FOV (Avg 5.98 Visible Teammates, 1,580 Passes)

| Model | Top-1 Acc | Top-3 Acc | MRR | Log-Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Nearest Teammate | 28.73% | 74.24% | 0.5376 | 1.5961 | 0.7713 | 0.0052 |
| Heuristic Baseline | 48.35% | 84.05% | 0.6742 | 1.3894 | 0.6721 | 0.0165 |
| LightGBM (Full-Pitch Only) | 61.01% | 91.84% | 0.7665 | 0.9956 | 0.5090 | 0.0074 |
| LightGBM (Mixed-Vis) | 61.71% | 92.97% | 0.7729 | 0.9824 | 0.5053 | 0.0095 |
| Set-Attention NN | 61.39% | 92.34% | 0.7710 | 0.9779 | 0.5030 | 0.0086 |
| **Ensemble (LGBM + SetAttn)** | **61.96%** | **93.10%** | **0.7768** | **0.9522** | **0.4919** | **0.0062** |

### Model Interpretability & Probability Calibration

Passing-lane cover shadow (`min_def_angle_to_lane`, `15.6%`) and carrier momentum alignment (`angle_to_carrier_vel`, `15.3%`) dominate feature gain, while log-linear ensembling + temperature scaling achieves near-perfect diagonal reliability (`ECE = 0.0039` full-pitch / `0.0062` broadcast-FOV) and cleanly separates high-probability routine passes from creative low-probability completions (`< 15%`):

![LightGBM top-20 feature importances by split gain](artifacts/reports/feature_importance.png)
![Held-out calibration reliability diagram and actual-receiver confidence distribution](artifacts/reports/calibration_reliability.png)

---

## Multi-Clip Broadcast CV Validation

Evaluated out-of-the-box (identical weights, parameters, and zero clip-specific overrides) across two distinct Bundesliga broadcast clips with different stadiums, lighting, camera angles, and kit pairs:

| Broadcast Clip | Window | Kits | Keypoint Calib | Median Reproj Error | Avg On-Pitch Players | Ball Coverage | Team Flips | Detected Passes &amp; Model Hits |
|---|---|---|---:|---:|---:|---:|---:|---|
| [`2e57b9_0.mp4`](artifacts/demos/broadcast_split_screen_demo.mp4) | 12–28s (400f) | White vs Blue | 400 / 400 | **0.33 m** | 20.8 | 98.5% | **0** | **3 / 3 Top-1** (`75%`, `78%`, `96%`; `14.8–25.6 m`) |
| [`0bfacc_0.mp4`](artifacts/demos/broadcast_split_screen_0bfacc.mp4) | 0–16s (400f) | White vs Red | 400 / 400 | **0.34 m** | 20.5 | 99.5% | **0** | **5 / 6 Top-1, 6 / 6 Top-2** (`32%–98%`; `7.9–21.7 m`) |

---

## Failure Modes & Trade-offs

1. **Midfield camera zoom & sparse pitch markings:** When a broadcast camera zooms tightly onto a midfield duel with `< 4` visible pitch landmarks (or nearly collinear landmarks along a single touchline), keypoint RANSAC degrades. We mitigate this via collinearity/Jacobian sanity checks and Lucas-Kanade optical-flow homography propagation (`H_curr = H_prev @ H_curr_to_prev`), but prolonged zoom-ins without markings will gradually accumulate drift until markings re-enter view.
2. **Off-screen pass targets:** Single-camera TV footage captures ~6–9 teammates on average; diagonal switches or back-passes to an off-screen goalkeeper or weak-side winger cannot be scored by the visible-set softmax. Training the pass ensemble with mixed full-pitch + broadcast-FOV visibility keeps the visible-set probabilities well calibrated (`ECE = 0.0062`), at the trade-off of normalizing probability mass strictly over on-screen teammates.
3. **Ball occlusion, lofted passes & 2D ground-plane projection:** Fast aerial balls suffer motion blur and project onto the ground plane behind their true 3D `(x, y)` footprint (parallax error proportional to ball height). Short-gap interpolation (`<= 0.65s`) bridges tackle occlusions, while long lofted switches (`>= 25 m`) remain the highest-entropy regime for both tracking and next-pass prediction (`28.5%` Top-1 full-pitch) since aerial trajectories bypass ground passing-lane geometry.
4. **Possession ambiguity & ID swaps in tight duels:** Proximity-based possession with hysteresis and a relative ball-speed gate suppresses false steals from bystanders during fast passes, but 50/50 aerial headers or crowded box scrambles can briefly flicker or drop possession. Global track consensus with margin-weighted 1-changepoint swap detection eliminates transient team flips (e.g., dark kits with large white back numbers turning away from the camera) while still recovering sustained opposing-team ByteTrack ID swaps, though same-team swaps can briefly reset a track's causal velocity window.
5. **Runtime vs. accuracy trade-off:** Running YOLO11m (`1280px`) + dedicated ball YOLO (`1280px`) + YOLOv8x-pose (`640px`) achieves high small-ball recall (`98.5%–99.5%`) and `0.33–0.34 m` calibration accuracy at ~2.6 FPS offline on Apple Silicon MPS. Passing `--no-ball-model` drops the dedicated ball pass for ~2× higher throughput when iterating quickly, while the ML ensemble inference itself runs in `0.75 ms/frame` (>1,300 FPS).

---

## License

Released under the [MIT License](LICENSE).
