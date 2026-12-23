import argparse
import json
import os
import time
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import mujoco.viewer
import imageio
from PIL import Image, ImageDraw
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env import WheeledLeggedDriveEnv


# Demo sequence: 21.0 s total (1050 steps at 50 Hz)
AUTO_SCHEDULE = [
    ("QUIETO", 3.0, 0.0, 0.0, 0.275),        # 0.0 - 3.0 s
    ("AVANZAR", 4.0, 0.45, 0.0, 0.275),      # 3.0 - 7.0 s
    ("GIRAR IZQ", 4.0, 0.25, 1.0, 0.275),    # 7.0 - 11.0 s
    ("AGACHARSE", 3.5, 0.0, 0.0, 0.235),     # 11.0 - 14.5 s
    ("ESTIRARSE", 3.0, 0.0, 0.0, 0.295),     # 14.5 - 17.5 s
    ("FRENAR", 3.5, 0.0, 0.0, 0.275),        # 17.5 - 21.0 s
]


def get_phase_at_time(t_sec: float):
    acc = 0.0
    for seg in AUTO_SCHEDULE:
        label, dur, vx, yr, h = seg
        if t_sec < acc + dur:
            return label, vx, yr, h
        acc += dur
    label, _, vx, yr, h = AUTO_SCHEDULE[-1]
    return label, vx, yr, h


def main():
    parser = argparse.ArgumentParser(description="Automatic demo evaluation & video recording for Stage 3b.")
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Open interactive MuJoCo viewer in real time instead of headless video recording.",
    )
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    run_dir = os.path.join(base_dir, "runs", "stage3b_auto")
    models_dir = os.path.join(run_dir, "models")
    model_path = os.path.join(models_dir, "best_model.zip")
    vecnorm_path = os.path.join(models_dir, "vecnormalize.pkl")
    video_path = os.path.join(run_dir, "eval_auto.mp4")
    json_path = os.path.join(run_dir, "eval_auto.json")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not os.path.exists(vecnorm_path):
        raise FileNotFoundError(f"VecNormalize stats not found: {vecnorm_path}")

    raw_env = WheeledLeggedDriveEnv(auto_command=False, max_episode_steps=1200)
    vec_env = DummyVecEnv([lambda: raw_env])
    vec_env = VecNormalize.load(vecnorm_path, vec_env)
    vec_env.training = False
    vec_env.norm_reward = False

    model = PPO.load(model_path, env=vec_env)

    dt = raw_env.model.opt.timestep * raw_env.n_substeps  # 0.02 s (50 Hz)
    total_duration = sum(s[1] for s in AUTO_SCHEDULE)
    total_steps = int(round(total_duration / dt))

    if args.viewer:
        with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
            while viewer.is_running():
                raw_env.set_command(0.0, 0.0, 0.275)
                obs = vec_env.reset()
                for step in range(total_steps):
                    if not viewer.is_running():
                        break
                    t0 = time.perf_counter()
                    t_sec = step * dt
                    label, vx, yr, h = get_phase_at_time(t_sec)
                    raw_env.set_command(vx, yr, h)
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, done, info = vec_env.step(action)
                    viewer.sync()
                    elapsed = time.perf_counter() - t0
                    if elapsed < dt:
                        time.sleep(dt - elapsed)
                    if done[0]:
                        break
        return

    # Headless recording + per-phase metrics
    renderer = mujoco.Renderer(raw_env.model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(raw_env.model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
    cam.distance = 1.25
    cam.elevation = -20.0
    cam.azimuth = 135.0

    raw_env.set_command(0.0, 0.0, 0.275)
    obs = vec_env.reset()

    phase_data = {seg[0]: [] for seg in AUTO_SCHEDULE}
    total_reward = 0.0
    falls = 0

    writer = imageio.get_writer(video_path, fps=50, codec="libx264", quality=8)
    for step in range(total_steps):
        t_sec = step * dt
        label, vx, yr, h = get_phase_at_time(t_sec)
        raw_env.set_command(vx, yr, h)

        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = vec_env.step(action)
        inf = info[0]
        total_reward += float(reward[0])

        phase_data[label].append(
            {
                "v_x_local": inf["v_x_local"],
                "v_x_cmd": inf["v_x_cmd"],
                "yaw_rate": inf["yaw_rate"],
                "yaw_rate_cmd": inf["yaw_rate_cmd"],
                "base_height": inf["base_height"],
                "target_height": inf["target_height"],
                "pitch_deg": inf["pitch_deg"],
                "roll_deg": inf["roll_deg"],
            }
        )

        renderer.update_scene(raw_env.data, camera=cam)
        frame = renderer.render()

        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img)
        line1 = f"Stage 3b Smooth | {label} | t={t_sec:4.1f}s | pitch={inf['pitch_deg']:+.1f} deg"
        line2 = (
            f"v_x={inf['v_x_local']:+.2f}/{inf['v_x_cmd']:+.2f} m/s | "
            f"yaw={inf['yaw_rate']:+.2f}/{inf['yaw_rate_cmd']:+.2f} rad/s | "
            f"h={inf['base_height']:.3f}/{inf['target_height']:.3f} m"
        )
        draw.rectangle([(8, 8), (632, 46)], fill=(0, 0, 0))
        draw.text((14, 12), line1, fill=(255, 255, 255))
        draw.text((14, 28), line2, fill=(180, 230, 255))
        writer.append_data(np.asarray(img))

        if done[0]:
            falls += 1
            obs = vec_env.reset()

    writer.close()
    renderer.close()

    # Aggregate per-phase metrics
    summary = {
        "total_steps": total_steps,
        "total_reward": round(total_reward, 2),
        "falls": falls,
        "video_path": video_path,
        "phases": {},
    }
    for label, rows in phase_data.items():
        if not rows:
            continue
        vx_arr = np.array([r["v_x_local"] for r in rows])
        vx_cmd = rows[0]["v_x_cmd"]
        yr_arr = np.array([r["yaw_rate"] for r in rows])
        yr_cmd = rows[0]["yaw_rate_cmd"]
        h_arr = np.array([r["base_height"] for r in rows])
        h_cmd = rows[0]["target_height"]
        pitch_arr = np.array([r["pitch_deg"] for r in rows])

        summary["phases"][label] = {
            "steps": len(rows),
            "v_x_cmd": round(float(vx_cmd), 3),
            "v_x_mean": round(float(np.mean(vx_arr)), 3),
            "yaw_rate_cmd": round(float(yr_cmd), 3),
            "yaw_rate_mean": round(float(np.mean(yr_arr)), 3),
            "yaw_rate_abs_mean": round(float(np.mean(np.abs(yr_arr))), 3),
            "target_height": round(float(h_cmd), 3),
            "height_mean": round(float(np.mean(h_arr)), 3),
            "pitch_abs_mean_deg": round(float(np.mean(np.abs(pitch_arr))), 2),
        }

    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Video saved to: {video_path} ({os.path.getsize(video_path)/1024:.1f} KB, {total_steps} frames)")
    print(f"Metrics saved to: {json_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
