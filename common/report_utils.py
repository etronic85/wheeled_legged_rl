import json
import os
import numpy as np


ACTUATOR_NAMES = ["hip_L", "knee_L", "hip_R", "knee_R", "wheel_L", "wheel_R"]
ACTUATOR_LIMITS = np.array([1.08, 1.08, 1.08, 1.08, 0.30, 0.30], dtype=np.float64)


def _svg_line_chart(
    title: str,
    t: list[float],
    series: list[tuple[str, list[float], str, bool]],
    y_unit: str = "",
    width: int = 860,
    height: int = 230,
) -> str:
    """Render a clean responsive dark-theme SVG line chart.

    series: list of (label, values, color, dashed)
    """
    pad_l, pad_r, pad_t, pad_b = 58, 20, 32, 30
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_vals = [v for _, vals, _, _ in series for v in vals]
    y_min = min(all_vals) if all_vals else -1.0
    y_max = max(all_vals) if all_vals else 1.0
    if abs(y_max - y_min) < 1e-6:
        y_min -= 0.5
        y_max += 0.5
    margin = 0.08 * (y_max - y_min)
    y_min -= margin
    y_max += margin

    t_min = t[0] if t else 0.0
    t_max = t[-1] if len(t) > 1 else 1.0
    if t_max <= t_min:
        t_max = t_min + 1.0

    def tx(val: float) -> float:
        return pad_l + (val - t_min) / (t_max - t_min) * plot_w

    def ty(val: float) -> float:
        return pad_t + plot_h - (val - y_min) / (y_max - y_min) * plot_h

    # Grid lines (4 horizontal)
    grid_svg = []
    for i in range(5):
        frac = i / 4.0
        yv = y_min + frac * (y_max - y_min)
        yp = ty(yv)
        grid_svg.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" '
            f'stroke="#2a3140" stroke-width="1"/>'
        )
        grid_svg.append(
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" '
            f'fill="#9aa4b2" font-size="11">{yv:.2f}</text>'
        )

    # Zero line if inside range
    if y_min < 0.0 < y_max:
        y0 = ty(0.0)
        grid_svg.append(
            f'<line x1="{pad_l}" y1="{y0:.1f}" x2="{width - pad_r}" y2="{y0:.1f}" '
            f'stroke="#4b5563" stroke-width="1" stroke-dasharray="4,4"/>'
        )

    # X ticks
    for i in range(6):
        tv = t_min + (i / 5.0) * (t_max - t_min)
        xp = tx(tv)
        grid_svg.append(
            f'<text x="{xp:.1f}" y="{height - 8}" text-anchor="middle" '
            f'fill="#9aa4b2" font-size="11">{tv:.1f}s</text>'
        )

    # Downsample to <= 350 points for crisp, lightweight SVG
    step = max(1, len(t) // 350)
    paths_svg = []
    legend_svg = []
    lx = pad_l
    for label, vals, color, dashed in series:
        pts = " ".join(f"{tx(t[i]):.1f},{ty(vals[i]):.1f}" for i in range(0, len(t), step))
        dash_attr = ' stroke-dasharray="6,4"' if dashed else ""
        paths_svg.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="1.8"{dash_attr} points="{pts}"/>'
        )
        legend_svg.append(
            f'<rect x="{lx}" y="8" width="12" height="4" fill="{color}"/>'
            f'<text x="{lx + 16}" y="14" fill="#e5e7eb" font-size="11">{label}</text>'
        )
        lx += max(75, len(label) * 7 + 28)

    unit_txt = f" ({y_unit})" if y_unit else ""
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="background:#131722;border-radius:8px;margin-bottom:14px;">'
        f'<text x="{width - pad_r}" y="16" text-anchor="end" fill="#cbd5e1" font-size="12" font-weight="600">{title}{unit_txt}</text>'
        + "".join(legend_svg)
        + "".join(grid_svg)
        + "".join(paths_svg)
        + "</svg>"
    )


def save_stage_report(
    stage_title: str,
    run_dir: str,
    video_filename: str,
    timeseries: dict[str, list],
    total_reward: float,
    falls: int,
) -> dict:
    """Save eval_metrics.json, eval_report.html, and README.md inside run_dir."""
    t = timeseries["t"]
    n = len(t)
    duration_s = float(t[-1] - t[0]) if n > 1 else 0.0

    z = np.array(timeseries["base_height"], dtype=np.float64)
    z_cmd = np.array(timeseries["target_height"], dtype=np.float64)
    pitch = np.array(timeseries["pitch_deg"], dtype=np.float64)
    roll = np.array(timeseries["roll_deg"], dtype=np.float64)
    vx = np.array(timeseries["v_x_local"], dtype=np.float64)
    vx_cmd = np.array(timeseries["v_x_cmd"], dtype=np.float64)
    yr = np.array(timeseries["yaw_rate"], dtype=np.float64)
    yr_cmd = np.array(timeseries["yaw_rate_cmd"], dtype=np.float64)
    wl = np.array(timeseries["wheel_L_vel"], dtype=np.float64)
    wr = np.array(timeseries["wheel_R_vel"], dtype=np.float64)
    torques = np.array(timeseries["actuator_force"], dtype=np.float64)  # (N, 6)

    # Actuator torque stats
    torque_rms = np.sqrt(np.mean(torques ** 2, axis=0))
    torque_peak = np.max(np.abs(torques), axis=0)
    sat_pct = np.mean(np.abs(torques) >= 0.95 * ACTUATOR_LIMITS[None, :], axis=0) * 100.0

    summary = {
        "stage": stage_title,
        "steps": n,
        "duration_s": round(duration_s, 2),
        "total_reward": round(float(total_reward), 2),
        "falls": int(falls),
        "height_mae_m": round(float(np.mean(np.abs(z - z_cmd))), 4),
        "vx_mae_ms": round(float(np.mean(np.abs(vx - vx_cmd))), 4),
        "yaw_rate_mae_rads": round(float(np.mean(np.abs(yr - yr_cmd))), 4),
        "pitch_abs_mean_deg": round(float(np.mean(np.abs(pitch))), 2),
        "pitch_abs_max_deg": round(float(np.max(np.abs(pitch))), 2),
        "roll_abs_mean_deg": round(float(np.mean(np.abs(roll))), 2),
        "roll_abs_max_deg": round(float(np.max(np.abs(roll))), 2),
        "wheel_vel_rms_rads": round(float(np.sqrt(0.5 * np.mean(wl ** 2 + wr ** 2))), 2),
        "actuators": {
            ACTUATOR_NAMES[i]: {
                "limit_nm": float(ACTUATOR_LIMITS[i]),
                "torque_rms_nm": round(float(torque_rms[i]), 3),
                "torque_peak_nm": round(float(torque_peak[i]), 3),
                "saturation_pct": round(float(sat_pct[i]), 1),
            }
            for i in range(6)
        },
    }

    # 1. Save eval_metrics.json
    json_path = os.path.join(run_dir, "eval_metrics.json")
    with open(json_path, "w") as f:
        json.dump({"summary": summary, "timeseries": timeseries}, f, indent=2)

    # 2. Build SVG charts
    svg_height = _svg_line_chart(
        "Base Height vs Target",
        t,
        [("base_height", timeseries["base_height"], "#38bdf8", False),
         ("target_height", timeseries["target_height"], "#f59e0b", True)],
        y_unit="m",
    )
    svg_att = _svg_line_chart(
        "Chassis Attitude (Pitch & Roll)",
        t,
        [("pitch", timeseries["pitch_deg"], "#f43f5e", False),
         ("roll", timeseries["roll_deg"], "#a78bfa", False)],
        y_unit="deg",
    )
    svg_vx = _svg_line_chart(
        "Linear Velocity v_x vs Command",
        t,
        [("v_x_local", timeseries["v_x_local"], "#34d399", False),
         ("v_x_cmd", timeseries["v_x_cmd"], "#fbbf24", True)],
        y_unit="m/s",
    )
    svg_yaw = _svg_line_chart(
        "Yaw Rate vs Command",
        t,
        [("yaw_rate", timeseries["yaw_rate"], "#60a5fa", False),
         ("yaw_rate_cmd", timeseries["yaw_rate_cmd"], "#fb923c", True)],
        y_unit="rad/s",
    )
    svg_wheels = _svg_line_chart(
        "Wheel Angular Velocities",
        t,
        [("wheel_L", timeseries["wheel_L_vel"], "#2dd4bf", False),
         ("wheel_R", timeseries["wheel_R_vel"], "#c084fc", False)],
        y_unit="rad/s",
    )
    svg_torques = _svg_line_chart(
        "Actuator Torques (6 Actuators)",
        t,
        [
            ("hip_L", torques[:, 0].tolist(), "#f87171", False),
            ("knee_L", torques[:, 1].tolist(), "#fb923c", False),
            ("hip_R", torques[:, 2].tolist(), "#facc15", True),
            ("knee_R", torques[:, 3].tolist(), "#4ade80", True),
            ("wheel_L", torques[:, 4].tolist(), "#38bdf8", False),
            ("wheel_R", torques[:, 5].tolist(), "#a78bfa", False),
        ],
        y_unit="Nm",
    )

    act_rows_html = "".join(
        f"<tr><td>{name}</td><td>{d['limit_nm']:.2f}</td><td>{d['torque_rms_nm']:.3f}</td>"
        f"<td>{d['torque_peak_nm']:.3f}</td><td>{d['saturation_pct']:.1f}%</td></tr>"
        for name, d in summary["actuators"].items()
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{stage_title} - Evaluation Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0b0f19; color: #e5e7eb; max-width: 960px; margin: 24px auto; padding: 0 16px; }}
  h1, h2 {{ color: #f8fafc; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 16px 0 24px; }}
  .card {{ background: #131722; border: 1px solid #222938; border-radius: 8px; padding: 12px 14px; }}
  .card .k {{ font-size: 12px; color: #94a3b8; }}
  .card .v {{ font-size: 20px; font-weight: 700; color: #38bdf8; margin-top: 4px; }}
  video {{ width: 100%; border-radius: 8px; background: #000; margin-bottom: 20px; }}
  table {{ width: 100%; border-collapse: collapse; background: #131722; border-radius: 8px; overflow: hidden; margin-bottom: 24px; }}
  th, td {{ padding: 8px 12px; border-bottom: 1px solid #222938; text-align: right; font-size: 13px; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #1a2130; color: #cbd5e1; }}
</style>
</head>
<body>
  <h1>{stage_title} — Evaluation Report</h1>
  <div class="grid">
    <div class="card"><div class="k">Duration</div><div class="v">{summary['duration_s']} s</div></div>
    <div class="card"><div class="k">Total Reward</div><div class="v">{summary['total_reward']}</div></div>
    <div class="card"><div class="k">Falls</div><div class="v">{summary['falls']}</div></div>
    <div class="card"><div class="k">Height MAE</div><div class="v">{summary['height_mae_m']} m</div></div>
    <div class="card"><div class="k">v_x MAE</div><div class="v">{summary['vx_mae_ms']} m/s</div></div>
    <div class="card"><div class="k">Yaw Rate MAE</div><div class="v">{summary['yaw_rate_mae_rads']} rad/s</div></div>
    <div class="card"><div class="k">|Pitch| Mean / Max</div><div class="v">{summary['pitch_abs_mean_deg']}° / {summary['pitch_abs_max_deg']}°</div></div>
    <div class="card"><div class="k">|Roll| Mean / Max</div><div class="v">{summary['roll_abs_mean_deg']}° / {summary['roll_abs_max_deg']}°</div></div>
  </div>
  <h2>Evaluation Video (50 FPS)</h2>
  <video controls autoplay loop muted playsinline src="{video_filename}"></video>
  <h2>Telemetry Time Series</h2>
  {svg_height}
  {svg_att}
  {svg_vx}
  {svg_yaw}
  {svg_wheels}
  {svg_torques}
  <h2>Actuator Torques &amp; Saturation</h2>
  <table>
    <thead><tr><th>Actuator</th><th>Limit (Nm)</th><th>RMS (Nm)</th><th>Peak (Nm)</th><th>Saturation (&ge;95%)</th></tr></thead>
    <tbody>{act_rows_html}</tbody>
  </table>
</body>
</html>
"""
    html_path = os.path.join(run_dir, "eval_report.html")
    with open(html_path, "w") as f:
        f.write(html)

    # 3. Save README.md
    act_rows_md = "\n".join(
        f"| `{name}` | {d['limit_nm']:.2f} | {d['torque_rms_nm']:.3f} | {d['torque_peak_nm']:.3f} | {d['saturation_pct']:.1f}% |"
        for name, d in summary["actuators"].items()
    )
    readme = f"""# {stage_title} — Evaluation Summary

- **Video**: [{video_filename}](./{video_filename})
- **Interactive Report**: [eval_report.html](./eval_report.html)
- **Raw Metrics**: [eval_metrics.json](./eval_metrics.json)

## Key Performance Metrics

| Metric | Value |
| :--- | :---: |
| Duration | {summary['duration_s']} s ({summary['steps']} steps @ 50 Hz) |
| Total Reward | {summary['total_reward']} |
| Falls | {summary['falls']} |
| Height MAE | {summary['height_mae_m']} m |
| Linear Velocity (`v_x`) MAE | {summary['vx_mae_ms']} m/s |
| Yaw Rate MAE | {summary['yaw_rate_mae_rads']} rad/s |
| `|pitch|` Mean / Max | {summary['pitch_abs_mean_deg']}° / {summary['pitch_abs_max_deg']}° |
| `|roll|` Mean / Max | {summary['roll_abs_mean_deg']}° / {summary['roll_abs_max_deg']}° |
| Wheel Velocity RMS | {summary['wheel_vel_rms_rads']} rad/s |

## Actuator Torques & Saturation

| Actuator | Limit (Nm) | Torque RMS (Nm) | Torque Peak (Nm) | Saturation (>=95%) |
| :--- | :---: | :---: | :---: | :---: |
{act_rows_md}
"""
    readme_path = os.path.join(run_dir, "README.md")
    with open(readme_path, "w") as f:
        f.write(readme)

    return summary
