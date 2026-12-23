# Stage 1: Balance — Evaluation Summary

- **Video**: [eval.mp4](./eval.mp4)
- **Interactive Report**: [eval_report.html](./eval_report.html)
- **Raw Metrics**: [eval_metrics.json](./eval_metrics.json)

## Key Performance Metrics

| Metric | Value |
| :--- | :---: |
| Duration | 14.98 s (750 steps @ 50 Hz) |
| Total Reward | 1486.24 |
| Falls | 0 |
| Height MAE | 0.0011 m |
| Linear Velocity (`v_x`) MAE | 0.0111 m/s |
| Yaw Rate MAE | 0.0563 rad/s |
| `|pitch|` Mean / Max | 3.41° / 4.42° |
| `|roll|` Mean / Max | 0.02° / 0.07° |
| Wheel Velocity RMS | 0.36 rad/s |

## Actuator Torques & Saturation

| Actuator | Limit (Nm) | Torque RMS (Nm) | Torque Peak (Nm) | Saturation (>=95%) |
| :--- | :---: | :---: | :---: | :---: |
| `hip_L` | 1.08 | 0.064 | 0.135 | 0.0% |
| `knee_L` | 1.08 | 0.274 | 0.533 | 0.0% |
| `hip_R` | 1.08 | 0.056 | 0.166 | 0.0% |
| `knee_R` | 1.08 | 0.204 | 0.500 | 0.0% |
| `wheel_L` | 0.30 | 0.047 | 0.633 | 0.4% |
| `wheel_R` | 0.30 | 0.047 | 0.364 | 0.4% |
