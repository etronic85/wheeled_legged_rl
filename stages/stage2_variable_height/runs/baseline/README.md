# Stage 2: Variable Height — Evaluation Summary

- **Video**: [eval.mp4](./eval.mp4)
- **Interactive Report**: [eval_report.html](./eval_report.html)
- **Raw Metrics**: [eval_metrics.json](./eval_metrics.json)

## Key Performance Metrics

| Metric | Value |
| :--- | :---: |
| Duration | 17.98 s (900 steps @ 50 Hz) |
| Total Reward | 2161.32 |
| Falls | 0 |
| Height MAE | 0.0057 m |
| Linear Velocity (`v_x`) MAE | 0.1683 m/s |
| Yaw Rate MAE | 0.9247 rad/s |
| `|pitch|` Mean / Max | 5.22° / 14.5° |
| `|roll|` Mean / Max | 2.22° / 6.93° |
| Wheel Velocity RMS | 6.93 rad/s |

## Actuator Torques & Saturation

| Actuator | Limit (Nm) | Torque RMS (Nm) | Torque Peak (Nm) | Saturation (>=95%) |
| :--- | :---: | :---: | :---: | :---: |
| `hip_L` | 1.08 | 0.781 | 1.080 | 43.6% |
| `knee_L` | 1.08 | 1.043 | 1.080 | 90.9% |
| `hip_R` | 1.08 | 0.996 | 1.080 | 80.0% |
| `knee_R` | 1.08 | 1.011 | 1.080 | 84.1% |
| `wheel_L` | 0.30 | 0.564 | 1.000 | 65.2% |
| `wheel_R` | 0.30 | 0.550 | 1.000 | 65.7% |
