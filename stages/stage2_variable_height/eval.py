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
from env import WheeledLeggedHeightEnv


HEIGHT_SCHEDULE = [
    ("AGACHADO", 4.0, 0.230),
    ("MEDIO", 4.0, 0.270),
    ("ESTIRADO", 4.0, 0.300),
    ("AGACHADO", 3.0, 0.230),
    ("MEDIO", 3.0, 0.270),
]


def get_target_at(t_sec: float):
    total = sum(s[1] for s in HEIGHT_SCHEDULE)
    tm = t_sec % total
    acc = 0.0
    for label, dur, h in HEIGHT_SCHEDULE:
        if tm < acc + dur:
            return label, h
        acc += dur
    return HEIGHT_SCHEDULE[-1][0], HEIGHT_SCHEDULE[-1][2]


def main():
    parser = argparse.ArgumentParser(description="Evaluate Stage 2 variable height and generate runs/ report.")
    parser.add_argument("--viewer", action="store_true", help="Open interactive MuJoCo viewer.")
    parser.add_argument("--infinite", action="store_true", help="Run viewer indefinitely.")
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

    raw_env = WheeledLeggedHeightEnv(auto_command=False, max_episode_steps=1200)
    vec_env = DummyVecEnv([lambda: raw_env])
    vec_env = VecNormalize.load(vecnorm_path, vec_env)
    vec_env.training = False
    vec_env.norm_reward = False
    model = PPO.load(model_path, env=vec_env)

    dt = raw_env.model.opt.timestep * raw_env.n_substeps  # 0.02 s (50 Hz)

    if args.viewer or args.infinite:
        with mujoco.viewer.launch_passive(raw_env.model, raw_env.data) as viewer:
            while viewer.is_running():
                raw_env.set_target_height(0.230)
                obs = vec_env.reset()
                steps = 0
                while viewer.is_running():
                    t0 = time.perf_counter()
                    _, h = get_target_at(steps * dt)
                    raw_env.set_target_height(h)
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, done, _ = vec_env.step(action)
                    steps += 1
                    viewer.sync()
                    elapsed = time.perf_counter() - t0
                    if elapsed < dt:
                        time.sleep(dt - elapsed)
                    if done[0]:
                        break
                if not args.infinite:
                    break
        return

    os.makedirs(run_dir, exist_ok=True)
    video_path = os.path.join(run_dir, "eval.mp4")
    total_duration = sum(s[1] for s in HEIGHT_SCHEDULE)
    total_steps = int(round(total_duration / dt))

    imu_site_id = mujoco.mj_name2id(raw_env.model, mujoco.mjtObj.mjOBJ_SITE, "imu_site")
    imu_gyro_adr = raw_env._imu_gyro_adr

    renderer = mujoco.Renderer(raw_env.model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(raw_env.model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
    cam.distance = 1.15
    cam.elevation = -20.0
    cam.azimuth = 135.0

    raw_env.set_target_height(HEIGHT_SCHEDULE[0][2])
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
        label, target_h = get_target_at(t_sec)
        raw_env.set_target_height(target_h)

        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = vec_env.step(action)
        inf = info[0]
        total_reward += float(reward[0])

        rot_mat = raw_env.data.site_xmat[imu_site_id].reshape(3, 3)
        v_x_local = float(np.dot(rot_mat[:, 0], raw_env.data.qvel[0:3]))
        yaw_rate = float(raw_env.data.sensordata[imu_gyro_adr + 2])
        wl = float(raw_env.data.sensordata[raw_env._wheel_l_vel_adr])
        wr = float(raw_env.data.sensordata[raw_env._wheel_r_vel_adr])

        ts["t"].append(round(t_sec, 3))
        ts["base_height"].append(float(inf["base_height"]))
        ts["target_height"].append(float(inf["target_height"]))
        ts["pitch_deg"].append(float(inf["pitch_deg"]))
        ts["roll_deg"].append(float(inf["roll_deg"]))
        ts["v_x_local"].append(v_x_local)
        ts["v_x_cmd"].append(0.0)
        ts["yaw_rate"].append(yaw_rate)
        ts["yaw_rate_cmd"].append(0.0)
        ts["wheel_L_vel"].append(wl)
        ts["wheel_R_vel"].append(wr)
        ts["actuator_force"].append([float(x) for x in raw_env.data.actuator_force[:6]])

        renderer.update_scene(raw_env.data, camera=cam)
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        draw.rectangle([(8, 8), (632, 34)], fill=(0, 0, 0))
        draw.text(
            (14, 14),
            f"Stage 2 Height | {label} | t={t_sec:4.1f}s | h={inf['base_height']:.3f}/{inf['target_height']:.3f}m | pitch={inf['pitch_deg']:+.1f} deg",
            fill=(255, 255, 255),
        )
        writer.append_data(np.asarray(img))

        if done[0]:
            falls += 1
            obs = vec_env.reset()

    writer.close()
    renderer.close()

    summary = save_stage_report("Stage 2: Variable Height", run_dir, "eval.mp4", ts, total_reward, falls)
    print(f"Stage 2 report generated in {run_dir} | reward={summary['total_reward']} | falls={falls}")


if __name__ == "__main__":
    main()
