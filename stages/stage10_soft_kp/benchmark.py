import argparse
import json
import os
import sys
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import imageio
from PIL import Image, ImageDraw
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

STAGE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(STAGE_DIR))
STAGE3B_DIR = os.path.join(PROJECT_ROOT, "stages", "stage3b_cmd_drive_smooth")

sys.path.insert(0, STAGE_DIR)
from env import WheeledLeggedSoftKpEnv

# Import stage3b env cleanly
import importlib.util
_spec = importlib.util.spec_from_file_location("stage3b_env", os.path.join(STAGE3B_DIR, "env.py"))
_stage3b_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_stage3b_mod)
WheeledLeggedDriveEnv = _stage3b_mod.WheeledLeggedDriveEnv

# 10.0 s deterministic benchmark schedule (500 steps at 50 Hz)
BENCH_SCHEDULE = [
    ("QUIETO", 2.0, 0.0, 0.0, 0.275),       # 0.0 - 2.0 s
    ("AVANZAR", 3.0, 0.45, 0.0, 0.275),     # 2.0 - 5.0 s
    ("GIRAR_IZQ", 2.5, 0.25, 1.0, 0.275),   # 5.0 - 7.5 s
    ("AGACHARSE", 2.5, 0.0, 0.0, 0.235),    # 7.5 - 10.0 s
]

LEG_TORQUE_LIMIT = 1.08
SAT_THRESHOLD = 0.99 * LEG_TORQUE_LIMIT


def get_phase_at_time(t_sec: float):
    acc = 0.0
    for label, dur, vx, yr, h in BENCH_SCHEDULE:
        if t_sec < acc + dur:
            return label, vx, yr, h
        acc += dur
    label, _, vx, yr, h = BENCH_SCHEDULE[-1]
    return label, vx, yr, h


def run_benchmark(
    name: str,
    raw_env,
    model_path: str,
    vecnorm_path: str,
    video_path: str | None = None,
    seed: int = 42,
):
    vec_env = DummyVecEnv([lambda: raw_env])
    vec_env = VecNormalize.load(vecnorm_path, vec_env)
    vec_env.training = False
    vec_env.norm_reward = False
    model = PPO.load(model_path, env=vec_env)

    dt = raw_env.model.opt.timestep * raw_env.n_substeps  # 0.02 s
    total_duration = sum(s[1] for s in BENCH_SCHEDULE)
    total_steps = int(round(total_duration / dt))

    raw_env.set_command(0.0, 0.0, 0.275)
    raw_env.reset(seed=seed)
    obs = vec_env.reset()

    renderer = None
    cam = None
    writer = None
    if video_path is not None:
        renderer = mujoco.Renderer(raw_env.model, height=480, width=640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = mujoco.mj_name2id(raw_env.model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
        cam.distance = 1.25
        cam.elevation = -20.0
        cam.azimuth = 135.0
        writer = imageio.get_writer(video_path, fps=50, codec="libx264", quality=8)

    vx_list, vx_err_list = [], []
    yaw_err_list = []
    roll_list, pitch_list = [], []
    h_list, h_err_list = [], []
    leg_torques = []
    wheel_torques = []
    da_all = []
    da_leg = []
    prev_act = None
    falls = 0
    total_reward = 0.0
    distance_m = 0.0

    for step in range(total_steps):
        t_sec = step * dt
        label, vx, yr, h = get_phase_at_time(t_sec)
        raw_env.set_command(vx, yr, h)

        action, _ = model.predict(obs, deterministic=True)
        act_clipped = np.clip(action[0], -1.0, 1.0)
        if prev_act is not None:
            da_all.append(np.abs(act_clipped - prev_act))
            da_leg.append(np.abs(act_clipped[:4] - prev_act[:4]))
        prev_act = act_clipped.copy()

        obs, reward, done, info = vec_env.step(action)
        inf = info[0]
        total_reward += float(reward[0])

        vx_list.append(inf["v_x_local"])
        vx_err_list.append(abs(inf["v_x_local"] - inf["v_x_cmd"]))
        yaw_err_list.append(abs(inf["yaw_rate"] - inf["yaw_rate_cmd"]))
        roll_list.append(abs(inf["roll_deg"]))
        pitch_list.append(abs(inf["pitch_deg"]))
        h_list.append(inf["base_height"])
        h_err_list.append(abs(inf["base_height"] - inf["target_height"]))
        distance_m += abs(inf["v_x_local"]) * dt

        af = raw_env.data.actuator_force.copy()
        leg_torques.append(af[:4])
        wheel_torques.append(af[4:6])

        if writer is not None:
            renderer.update_scene(raw_env.data, camera=cam)
            frame = renderer.render()
            img = Image.fromarray(frame)
            draw = ImageDraw.Draw(img)
            line1 = f"{name} | {label} | t={t_sec:4.1f}s | pitch={inf['pitch_deg']:+.1f} roll={inf['roll_deg']:+.1f}"
            line2 = (
                f"v_x={inf['v_x_local']:+.2f}/{inf['v_x_cmd']:+.2f} m/s | "
                f"h={inf['base_height']:.3f}/{inf['target_height']:.3f} m"
            )
            draw.rectangle([(8, 8), (632, 46)], fill=(0, 0, 0))
            draw.text((14, 12), line1, fill=(255, 255, 255))
            draw.text((14, 28), line2, fill=(180, 230, 255))
            writer.append_data(np.asarray(img))

        if done[0]:
            falls += 1
            prev_act = None
            obs = vec_env.reset()

    if writer is not None:
        writer.close()
        renderer.close()

    leg_torques = np.array(leg_torques)  # (N, 4)
    wheel_torques = np.array(wheel_torques)  # (N, 2)
    da_all = np.array(da_all)
    da_leg = np.array(da_leg)

    metrics = {
        "name": name,
        "duration_s": total_duration,
        "steps": total_steps,
        "total_reward": round(float(total_reward), 2),
        "falls": int(falls),
        "distance_m": round(float(distance_m), 3),
        "v_x_mean_mps": round(float(np.mean(vx_list)), 3),
        "v_x_mae_mps": round(float(np.mean(vx_err_list)), 3),
        "yaw_rate_mae_rads": round(float(np.mean(yaw_err_list)), 3),
        "roll_abs_mean_deg": round(float(np.mean(roll_list)), 2),
        "roll_max_abs_deg": round(float(np.max(roll_list)), 2),
        "pitch_abs_mean_deg": round(float(np.mean(pitch_list)), 2),
        "pitch_max_abs_deg": round(float(np.max(pitch_list)), 2),
        "height_mean_m": round(float(np.mean(h_list)), 4),
        "height_mae_m": round(float(np.mean(h_err_list)), 4),
        "leg_torque_rms_nm": round(float(np.sqrt(np.mean(leg_torques ** 2))), 4),
        "leg_torque_sat_pct": round(float(100.0 * np.mean(np.abs(leg_torques) >= SAT_THRESHOLD)), 2),
        "wheel_torque_rms_nm": round(float(np.sqrt(np.mean(wheel_torques ** 2))), 4),
        "smoothness_mean_abs_da": round(float(np.mean(da_all)), 4),
        "leg_smoothness_mean_abs_da": round(float(np.mean(da_leg)), 4),
    }
    return metrics


def main():
    parser = argparse.ArgumentParser(description="10s deterministic benchmark: stage3b vs stage10_soft_kp")
    parser.add_argument("--run-dir", type=str, required=True, help="Path to stage10_soft_kp run directory.")
    args = parser.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    media_dir = os.path.join(run_dir, "media")
    os.makedirs(media_dir, exist_ok=True)

    # Baseline stage3b
    base_models_dir = os.path.join(STAGE3B_DIR, "runs", "stage3b_auto", "models")
    base_xml = os.path.join(PROJECT_ROOT, "assets", "wheeled_legged.xml")
    base_env = WheeledLeggedDriveEnv(xml_path=base_xml, auto_command=False, max_episode_steps=1000)
    base_metrics = run_benchmark(
        name="Stage 3b Baseline",
        raw_env=base_env,
        model_path=os.path.join(base_models_dir, "best_model.zip"),
        vecnorm_path=os.path.join(base_models_dir, "vecnormalize.pkl"),
        video_path=None,
        seed=42,
    )

    # New stage10_soft_kp
    s10_models_dir = os.path.join(run_dir, "models")
    s10_xml = os.path.join(PROJECT_ROOT, "assets", "wheeled_legged_stage10_soft_kp.xml")
    s10_env = WheeledLeggedSoftKpEnv(xml_path=s10_xml, auto_command=False, max_episode_steps=1000)
    video_path = os.path.join(media_dir, "benchmark_10s.mp4")
    s10_metrics = run_benchmark(
        name="Stage 10 Soft-Kp",
        raw_env=s10_env,
        model_path=os.path.join(s10_models_dir, "best_model.zip"),
        vecnorm_path=os.path.join(s10_models_dir, "vecnormalize.pkl"),
        video_path=video_path,
        seed=42,
    )

    out = {
        "params": {
            "before": {
                "xml": base_xml,
                "leg_kp": 25.0,
                "leg_kv": 0.0,
                "leg_action_scale_rad": [0.35, 0.75, 0.35, 0.75],
            },
            "after": {
                "xml": s10_xml,
                "leg_kp": 17.5,
                "leg_kv": 1.14,
                "kv_over_kp": round(1.14 / 17.5, 4),
                "leg_action_scale_rad": [0.14, 0.14, 0.14, 0.14],
            },
        },
        "baseline_stage3b": base_metrics,
        "stage10_soft_kp": s10_metrics,
        "video_path": video_path,
    }

    metrics_path = os.path.join(run_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(out, f, indent=2)

    readme_path = os.path.join(run_dir, "README.md")
    readme = f"""# Stage 10 Soft-Kp Run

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
| Falls | {base_metrics['falls']} | {s10_metrics['falls']} |
| Distance (m) | {base_metrics['distance_m']} | {s10_metrics['distance_m']} |
| `v_x` MAE (m/s) | {base_metrics['v_x_mae_mps']} | {s10_metrics['v_x_mae_mps']} |
| `yaw_rate` MAE (rad/s) | {base_metrics['yaw_rate_mae_rads']} | {s10_metrics['yaw_rate_mae_rads']} |
| Roll abs mean / max (deg) | {base_metrics['roll_abs_mean_deg']} / {base_metrics['roll_max_abs_deg']} | {s10_metrics['roll_abs_mean_deg']} / {s10_metrics['roll_max_abs_deg']} |
| Pitch abs mean / max (deg) | {base_metrics['pitch_abs_mean_deg']} / {base_metrics['pitch_max_abs_deg']} | {s10_metrics['pitch_abs_mean_deg']} / {s10_metrics['pitch_max_abs_deg']} |
| Height MAE (m) | {base_metrics['height_mae_m']} | {s10_metrics['height_mae_m']} |
| Leg torque RMS (N·m) | {base_metrics['leg_torque_rms_nm']} | {s10_metrics['leg_torque_rms_nm']} |
| Leg torque saturation (%) | {base_metrics['leg_torque_sat_pct']}% | {s10_metrics['leg_torque_sat_pct']}% |
| Smoothness `mean |Δa|` (all 6) | {base_metrics['smoothness_mean_abs_da']} | {s10_metrics['smoothness_mean_abs_da']} |
| Smoothness `mean |Δa|` (4 legs) | {base_metrics['leg_smoothness_mean_abs_da']} | {s10_metrics['leg_smoothness_mean_abs_da']} |

## Artifacts
- Model: `{os.path.join(s10_models_dir, 'best_model.zip')}`
- VecNormalize: `{os.path.join(s10_models_dir, 'vecnormalize.pkl')}`
- Video: `{video_path}`
- Metrics: `{metrics_path}`
"""
    with open(readme_path, "w") as f:
        f.write(readme)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
