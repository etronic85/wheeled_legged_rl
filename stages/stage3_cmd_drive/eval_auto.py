import argparse
import os
import sys
import time
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import mujoco.viewer
import imageio
from PIL import Image, ImageDraw
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from report_utils import save_stage_report
from env import WheeledLeggedDriveEnv


AUTO_SCHEDULE = [
    ("QUIETO", 3.0, 0.0, 0.0, 0.275),
    ("AVANZAR", 4.0, 0.45, 0.0, 0.275),
    ("GIRAR IZQ", 4.0, 0.25, 1.0, 0.275),
    ("AGACHARSE", 3.5, 0.0, 0.0, 0.235),
    ("ESTIRARSE", 3.0, 0.0, 0.0, 0.295),
    ("FRENAR", 3.5, 0.0, 0.0, 0.275),
]


def get_phase_at_time(t_sec: float):
    acc = 0.0
    for label, dur, vx, yr, h in AUTO_SCHEDULE:
        if t_sec < acc + dur:
            return label, vx, yr, h
        acc += dur
    label, _, vx, yr, h = AUTO_SCHEDULE[-1]
    return label, vx, yr, h


def main():
    parser = argparse.ArgumentParser(description="Automatic demo evaluation & report for Stage 3.")
    parser.add_argument("--viewer", action="store_true", help="Open interactive MuJoCo viewer.")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    run_dir = os.path.join(base_dir, "runs")
    models_dir = os.path.join(run_dir, "models")
    model_path = os.path.join(models_dir, "best_model.zip")
    vecnorm_path = os.path.join(models_dir, "vecnormalize.pkl")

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
                    _, vx, yr, h = get_phase_at_time(step * dt)
                    raw_env.set_command(vx, yr, h)
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, done, _ = vec_env.step(action)
                    viewer.sync()
                    elapsed = time.perf_counter() - t0
                    if elapsed < dt:
                        time.sleep(dt - elapsed)
                    if done[0]:
                        break
        return

    os.makedirs(run_dir, exist_ok=True)
    video_path = os.path.join(run_dir, "eval.mp4")

    renderer = mujoco.Renderer(raw_env.model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(raw_env.model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
    cam.distance = 1.25
    cam.elevation = -20.0
    cam.azimuth = 135.0

    raw_env.set_command(0.0, 0.0, 0.275)
    obs = vec_env.reset()
    ts = {
        "t": [], "base_height": [], "target_height": [],
        "pitch_deg": [], "roll_deg": [],
        "v_x_local": [], "v_x_cmd": [],
        "yaw_rate": [], "yaw_rate_cmd": [],
        "wheel_L_vel": [], "wheel_R_vel": [],
        "actuator_force": [],
    }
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

        wl = float(raw_env.data.sensordata[raw_env._wheel_l_vel_adr])
        wr = float(raw_env.data.sensordata[raw_env._wheel_r_vel_adr])

        ts["t"].append(round(t_sec, 3))
        ts["base_height"].append(float(inf["base_height"]))
        ts["target_height"].append(float(inf["target_height"]))
        ts["pitch_deg"].append(float(inf["pitch_deg"]))
        ts["roll_deg"].append(float(inf["roll_deg"]))
        ts["v_x_local"].append(float(inf["v_x_local"]))
        ts["v_x_cmd"].append(float(inf["v_x_cmd"]))
        ts["yaw_rate"].append(float(inf["yaw_rate"]))
        ts["yaw_rate_cmd"].append(float(inf["yaw_rate_cmd"]))
        ts["wheel_L_vel"].append(wl)
        ts["wheel_R_vel"].append(wr)
        ts["actuator_force"].append([float(x) for x in raw_env.data.actuator_force[:6]])

        renderer.update_scene(raw_env.data, camera=cam)
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        line1 = f"Stage 3 Drive | {label} | t={t_sec:4.1f}s | pitch={inf['pitch_deg']:+.1f} deg"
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

    summary = save_stage_report("Stage 3: Command Drive", run_dir, "eval.mp4", ts, total_reward, falls)
    print(f"Stage 3 report generated in {run_dir} | reward={summary['total_reward']} | falls={falls}")


if __name__ == "__main__":
    main()
