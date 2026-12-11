# Offline Pass-Prediction Benchmark Summary

- **Matches:** 19 closed SkillCorner A-League 2024/25 matches (chronological split: 13 train / 3 val / 3 unseen test: `2015213, 2016236, 2017461`)
- **Decision Snapshot:** `0.30s` (3 frames) before pass release, strictly causal velocities
- **Production Model:** Log-linear Ensemble (`0.55` LightGBM + `0.45` Set-Attention NN, `T=0.950`)

## Held-Out Test Matches — Full Pitch (All 10 Teammates)

| Model | Passes | Avg Cands | Top-1 Acc | Top-3 Acc | MRR | Log-Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nearest Teammate | 2,206 | 10.00 | 23.03% | 60.15% | 0.4627 | 2.0172 | 0.8404 | 0.0055 |
| Heuristic Baseline | 2,206 | 10.00 | 40.75% | 74.25% | 0.5995 | 1.7890 | 0.7598 | 0.0112 |
| LightGBM (Full-Pitch) | 2,206 | 10.00 | 55.30% | 86.63% | 0.7187 | 1.2304 | 0.5771 | 0.0042 |
| LightGBM (Mixed-Vis) | 2,206 | 10.00 | 55.76% | 85.99% | 0.7200 | 1.2349 | 0.5808 | 0.0045 |
| Set-Attention NN | 2,206 | 10.00 | 53.90% | 86.49% | 0.7127 | 1.2514 | 0.5908 | 0.0053 |
| Ensemble (LGBM + SetAttn) | 2,206 | 10.00 | 55.89% | 86.94% | 0.7253 | 1.2048 | 0.5714 | 0.0039 |

## Held-Out Test Matches — Broadcast Camera FOV (Variable Visible Players, Part B Regime)

| Model | Passes | Avg Cands | Top-1 Acc | Top-3 Acc | MRR | Log-Loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nearest Teammate | 1,580 | 5.98 | 28.73% | 74.24% | 0.5376 | 1.5961 | 0.7713 | 0.0052 |
| Heuristic Baseline | 1,580 | 5.98 | 48.35% | 84.05% | 0.6742 | 1.3894 | 0.6721 | 0.0165 |
| LightGBM (Full-Pitch) | 1,580 | 5.98 | 61.01% | 91.84% | 0.7665 | 0.9956 | 0.5090 | 0.0074 |
| LightGBM (Mixed-Vis) | 1,580 | 5.98 | 61.71% | 92.97% | 0.7729 | 0.9824 | 0.5053 | 0.0095 |
| Set-Attention NN | 1,580 | 5.98 | 61.39% | 92.34% | 0.7710 | 0.9779 | 0.5030 | 0.0086 |
| Ensemble (LGBM + SetAttn) | 1,580 | 5.98 | 61.96% | 93.10% | 0.7768 | 0.9522 | 0.4919 | 0.0062 |

## Stratified Accuracy by Pass Distance (Ensemble, Full Pitch)

| Distance Bucket | Passes | Top-1 Acc | Top-3 Acc | Log-Loss | Brier |
|---|---:|---:|---:|---:|---:|
| short (<12m) | 698 | 59.31% | 91.69% | 1.0722 | 0.5396 |
| medium (12-25m) | 1,161 | 62.02% | 89.32% | 1.0561 | 0.5039 |
| long (>=25m) | 347 | 28.53% | 69.45% | 1.9692 | 0.8613 |

- **Unexpected / Creative Completed Passes (`p < 15%`):** `18.2%` of completed held-out test passes

## Top-10 LightGBM Features (Gain Share)

| Rank | Feature | Gain Share |
|---:|---|---:|
| 1 | `min_def_angle_to_lane` | 15.62% |
| 2 | `angle_to_carrier_vel` | 15.30% |
| 3 | `pass_corridor_interception_margin` | 4.72% |
| 4 | `recv_speed` | 4.05% |
| 5 | `carrier_speed` | 3.19% |
| 6 | `dist_ratio_to_mean` | 3.15% |
| 7 | `dist_minus_min_dist` | 2.91% |
| 8 | `recv_vel_toward_carrier` | 2.57% |
| 9 | `recv_future_space` | 2.47% |
| 10 | `ball_to_carrier_dist` | 2.40% |
