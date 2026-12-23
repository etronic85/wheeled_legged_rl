# Stage 3: Command Drive — Evaluation Summary

- **Video**: [eval.mp4](./eval.mp4)
- **Interactive Report**: [eval_report.html](./eval_report.html)
- **Raw Metrics**: [eval_metrics.json](./eval_metrics.json)

## Key Performance Metrics

| Metric | Value |
| :--- | :---: |
| Duration | 20.98 s (1050 steps @ 50 Hz) |
| Total Reward | 4238.2 |
| Falls | 0 |
| Height MAE | 0.0052 m |
| Linear Velocity (`v_x`) MAE | 0.0539 m/s |
| Yaw Rate MAE | 0.4962 rad/s |
| `|pitch|` Mean / Max | 4.03° / 15.95° |
| `|roll|` Mean / Max | 1.51° / 5.52° |
| Wheel Velocity RMS | 9.39 rad/s |

## Actuator Torques & Saturation

| Actuator | Limit (Nm) | Torque RMS (Nm) | Torque Peak (Nm) | Saturation (>=95%) |
| :--- | :---: | :---: | :---: | :---: |
| `hip_L` | 1.08 | 0.982 | 1.080 | 78.6% |
| `knee_L` | 1.08 | 1.054 | 1.080 | 93.0% |
| `hip_R` | 1.08 | 0.999 | 1.080 | 82.4% |
| `knee_R` | 1.08 | 1.041 | 1.080 | 90.4% |
| `wheel_L` | 0.30 | 0.654 | 1.000 | 72.4% |
| `wheel_R` | 0.30 | 0.622 | 1.000 | 71.5% |
