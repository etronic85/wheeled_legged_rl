# Stage 10 Soft-Kp Run

## Parameter Changes (Leg Servos MG996R Only)
| Parameter | Stage 3b Baseline | Stage 10 Soft-Kp |
|---|---:|---:|
| `kp` | 25.0 | 17.5 (-30%) |
| `kv` | 0.0 | 1.14 (`kv/kp = 0.0651`) |
| `leg_delta_scale` (rad) | `[0.35, 0.75, 0.35, 0.75]` | `[0.14, 0.14, 0.14, 0.14]` |
| Wheel motors (`wheel_L/R`) | `gear=0.30, ctrlrange=[-1,1]` | Untouched |

## 10 s Deterministic Benchmark Comparison
| Metric | Stage 3b Baseline | Stage 10 Soft-Kp |
|---|---:|---:|
| Falls | 0 | 0 |
| Distance (m) | 1.751 | 1.765 |
| `v_x` MAE (m/s) | 0.072 | 0.052 |
| `yaw_rate` MAE (rad/s) | 0.483 | 0.061 |
| Roll abs mean / max (deg) | 1.19 / 4.16 | 0.19 / 0.61 |
| Pitch abs mean / max (deg) | 4.31 / 12.76 | 2.17 / 5.42 |
| Height MAE (m) | 0.0037 | 0.0119 |
| Leg torque RMS (N·m) | 0.9977 | 0.263 |
| Leg torque saturation (%) | 82.55% | 0.0% |
| Smoothness `mean |Δa|` (all 6) | 0.7096 | 0.0353 |
| Smoothness `mean |Δa|` (4 legs) | 0.7409 | 0.0321 |

## Artifacts
- Model: `/home/macevedo/Robots2027/wheeled_legged_rl/stages/stage10_soft_kp/runs/20261222_220700_soft_kp/models/best_model.zip`
- VecNormalize: `/home/macevedo/Robots2027/wheeled_legged_rl/stages/stage10_soft_kp/runs/20261222_220700_soft_kp/models/vecnormalize.pkl`
- Video: `/home/macevedo/Robots2027/wheeled_legged_rl/stages/stage10_soft_kp/runs/20261222_220700_soft_kp/media/benchmark_10s.mp4`
- Metrics: `/home/macevedo/Robots2027/wheeled_legged_rl/stages/stage10_soft_kp/runs/20261222_220700_soft_kp/metrics.json`
