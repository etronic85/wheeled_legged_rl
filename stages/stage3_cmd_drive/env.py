import os
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco


def quat_to_euler_xyz(quat: np.ndarray) -> tuple[float, float, float]:
    """Convert MuJoCo quaternion [w, x, y, z] to (roll, pitch, yaw) in radians."""
    w, x, y, z = quat

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


class WheeledLeggedDriveEnv(gym.Env):
    """Stage 3 Command-Driven Driving & Variable Height Environment (50 Hz).

    All 6 actuators are active:
      - action[0:4]: leg position deltas around nominal home posture [hip_L, knee_L, hip_R, knee_R]
      - action[4:6]: normalized wheel torques [wheel_L, wheel_R]

    Commands [v_x_cmd, yaw_rate_cmd, target_height] are sampled at reset and every 4-6 s,
    or can be overridden in real time via set_command() or step(..., cmd_override=...).
    """

    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(
        self,
        xml_path: str | None = None,
        max_episode_steps: int = 1000,
        auto_command: bool = True,
        render_mode: str | None = None,
    ):
        super().__init__()
        if xml_path is None:
            xml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wheeled_legged.xml")

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.n_substeps = 10  # 0.002 s * 10 = 0.02 s -> 50 Hz
        self.max_episode_steps = max_episode_steps
        self.auto_command = auto_command
        self.render_mode = render_mode

        # Nominal flexed leg targets (hip_L, knee_L, hip_R, knee_R)
        self.nominal_leg_ctrl = np.array([-0.5, 1.0, -0.5, 1.0], dtype=np.float64)
        self.leg_delta_scale = np.array([0.35, 0.75, 0.35, 0.75], dtype=np.float64)
        self.leg_ctrl_low = np.array([-0.80, 0.25, -0.80, 0.25], dtype=np.float64)
        self.leg_ctrl_high = np.array([-0.10, 1.75, -0.10, 1.75], dtype=np.float64)

        # Command bounds
        self.vx_range = (-0.6, 0.6)
        self.yaw_rate_range = (-1.5, 1.5)
        self.height_range = (0.230, 0.300)

        self.v_x_cmd = 0.0
        self.yaw_rate_cmd = 0.0
        self.target_height = 0.2756
        self._next_command_step = 250

        # Termination thresholds
        self.max_tilt_rad = math.radians(45.0)
        self.min_height = 0.12

        # Site & sensor IDs
        self._imu_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "imu_site")
        if self._imu_site_id < 0:
            raise ValueError("Site 'imu_site' not found in XML model.")

        self._imu_quat_adr = self._sensor_adr("imu_quat")
        self._imu_gyro_adr = self._sensor_adr("imu_gyro")
        self._hip_l_pos_adr = self._sensor_adr("hip_L_pos")
        self._knee_l_pos_adr = self._sensor_adr("knee_L_pos")
        self._hip_r_pos_adr = self._sensor_adr("hip_R_pos")
        self._knee_r_pos_adr = self._sensor_adr("knee_R_pos")
        self._hip_l_vel_adr = self._sensor_adr("hip_L_vel")
        self._knee_l_vel_adr = self._sensor_adr("knee_L_vel")
        self._hip_r_vel_adr = self._sensor_adr("hip_R_vel")
        self._knee_r_vel_adr = self._sensor_adr("knee_R_vel")
        self._wheel_l_vel_adr = self._sensor_adr("wheel_L_vel")
        self._wheel_r_vel_adr = self._sensor_adr("wheel_R_vel")

        # Action space: [hip_L, knee_L, hip_R, knee_R, wheel_L, wheel_R] in [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)

        # Observation space (26D):
        # [pitch, pitch_vel, roll, roll_vel,
        #  hip_L_pos, knee_L_pos, hip_R_pos, knee_R_pos,
        #  hip_L_vel, knee_L_vel, hip_R_vel, knee_R_vel,
        #  wheel_L_vel, wheel_R_vel,
        #  base_height, v_x_local, yaw_rate,
        #  v_x_cmd, yaw_rate_cmd, target_height,
        #  prev_action (6)]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(26,), dtype=np.float32
        )

        self.prev_action = np.zeros(6, dtype=np.float32)
        self.step_count = 0

    def _sensor_adr(self, name: str) -> int:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            raise ValueError(f"Sensor '{name}' not found in XML model.")
        return int(self.model.sensor_adr[sid])

    def set_command(self, v_x: float, yaw_rate: float, height: float) -> None:
        self.v_x_cmd = float(np.clip(v_x, self.vx_range[0], self.vx_range[1]))
        self.yaw_rate_cmd = float(np.clip(yaw_rate, self.yaw_rate_range[0], self.yaw_rate_range[1]))
        self.target_height = float(np.clip(height, self.height_range[0], self.height_range[1]))

    def _sample_commands(self) -> None:
        if self.np_random.random() < 0.25:
            self.v_x_cmd = 0.0
        else:
            self.v_x_cmd = float(self.np_random.uniform(self.vx_range[0], self.vx_range[1]))

        if self.np_random.random() < 0.25:
            self.yaw_rate_cmd = 0.0
        else:
            self.yaw_rate_cmd = float(
                self.np_random.uniform(self.yaw_rate_range[0], self.yaw_rate_range[1])
            )

        self.target_height = float(
            self.np_random.uniform(self.height_range[0], self.height_range[1])
        )

    def _get_obs(self):
        sd = self.data.sensordata
        quat = sd[self._imu_quat_adr : self._imu_quat_adr + 4]
        gyro = sd[self._imu_gyro_adr : self._imu_gyro_adr + 3]

        roll, pitch, _ = quat_to_euler_xyz(quat)
        roll_vel = float(gyro[0])
        pitch_vel = float(gyro[1])
        yaw_rate = float(gyro[2])

        # Chassis linear velocity in local chassis x-axis
        rot_mat = self.data.site_xmat[self._imu_site_id].reshape(3, 3)
        v_world = self.data.qvel[0:3]
        v_x_local = float(np.dot(rot_mat[:, 0], v_world))

        hip_l_pos = float(sd[self._hip_l_pos_adr])
        knee_l_pos = float(sd[self._knee_l_pos_adr])
        hip_r_pos = float(sd[self._hip_r_pos_adr])
        knee_r_pos = float(sd[self._knee_r_pos_adr])

        hip_l_vel = float(sd[self._hip_l_vel_adr])
        knee_l_vel = float(sd[self._knee_l_vel_adr])
        hip_r_vel = float(sd[self._hip_r_vel_adr])
        knee_r_vel = float(sd[self._knee_r_vel_adr])

        wheel_l_vel = float(sd[self._wheel_l_vel_adr])
        wheel_r_vel = float(sd[self._wheel_r_vel_adr])

        base_height = float(self.data.qpos[2])

        obs = np.array(
            [
                pitch,
                pitch_vel,
                roll,
                roll_vel,
                hip_l_pos,
                knee_l_pos,
                hip_r_pos,
                knee_r_pos,
                hip_l_vel,
                knee_l_vel,
                hip_r_vel,
                knee_r_vel,
                wheel_l_vel,
                wheel_r_vel,
                base_height,
                v_x_local,
                yaw_rate,
                self.v_x_cmd,
                self.yaw_rate_cmd,
                self.target_height,
                *self.prev_action.tolist(),
            ],
            dtype=np.float32,
        )
        return (
            obs,
            pitch,
            roll,
            base_height,
            v_x_local,
            yaw_rate,
            (hip_l_pos, knee_l_pos, hip_r_pos, knee_r_pos),
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)

        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        else:
            mujoco.mj_resetData(self.model, self.data)

        # Small random pitch perturbation (±5 deg) and angular velocity perturbation
        pitch_perturb = self.np_random.uniform(-math.radians(5.0), math.radians(5.0))
        half_p = 0.5 * pitch_perturb
        self.data.qpos[3] = math.cos(half_p)
        self.data.qpos[4] = 0.0
        self.data.qpos[5] = math.sin(half_p)
        self.data.qpos[6] = 0.0

        self.data.qvel[3] = self.np_random.uniform(-0.15, 0.15)
        self.data.qvel[4] = self.np_random.uniform(-0.25, 0.25)
        self.data.qvel[5] = self.np_random.uniform(-0.10, 0.10)

        self.data.ctrl[:4] = self.nominal_leg_ctrl
        self.data.ctrl[4:6] = 0.0

        mujoco.mj_forward(self.model, self.data)

        self.prev_action = np.zeros(6, dtype=np.float32)
        self.step_count = 0

        if self.auto_command:
            self._sample_commands()
            self._next_command_step = int(self.np_random.integers(200, 301))  # 4-6 s at 50 Hz

        obs, *_ = self._get_obs()
        return obs, {
            "v_x_cmd": self.v_x_cmd,
            "yaw_rate_cmd": self.yaw_rate_cmd,
            "target_height": self.target_height,
        }

    def step(self, action: np.ndarray, cmd_override: tuple[float, float, float] | None = None):
        if cmd_override is not None:
            self.set_command(cmd_override[0], cmd_override[1], cmd_override[2])

        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        leg_targets = np.clip(
            self.nominal_leg_ctrl + self.leg_delta_scale * action[:4],
            self.leg_ctrl_low,
            self.leg_ctrl_high,
        )
        self.data.ctrl[:4] = leg_targets
        self.data.ctrl[4] = float(action[4])
        self.data.ctrl[5] = float(action[5])

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1

        if self.auto_command and cmd_override is None and self.step_count >= self._next_command_step:
            self._sample_commands()
            self._next_command_step = self.step_count + int(self.np_random.integers(200, 301))

        obs, pitch, roll, base_height, v_x_local, yaw_rate, leg_pos = self._get_obs()
        hip_l_pos, knee_l_pos, hip_r_pos, knee_r_pos = leg_pos

        # Command tracking rewards
        vx_reward = math.exp(-((v_x_local - self.v_x_cmd) / 0.25) ** 2)
        yaw_reward = math.exp(-((yaw_rate - self.yaw_rate_cmd) / 0.5) ** 2)
        height_reward = math.exp(-((base_height - self.target_height) / 0.03) ** 2)

        # Firmer upright posture reward
        upright_reward = math.exp(-8.0 * (pitch * pitch + roll * roll))
        alive_bonus = 0.5

        # Standstill penalty when commanded to stop
        still_penalty = 0.0
        if abs(self.v_x_cmd) < 0.05 and abs(self.yaw_rate_cmd) < 0.05:
            still_penalty = 0.5 * (v_x_local * v_x_local) + 0.2 * (yaw_rate * yaw_rate)

        # Symmetry, smoothness, and energy penalties
        symmetry_penalty = 0.2 * (
            (hip_l_pos - hip_r_pos) ** 2 + (knee_l_pos - knee_r_pos) ** 2
        )
        action_rate_penalty = 0.05 * float(np.sum((action - self.prev_action) ** 2))
        torque_penalty = 0.015 * float(np.sum(action[4:6] ** 2))

        reward = (
            alive_bonus
            + 1.5 * vx_reward
            + 1.0 * yaw_reward
            + 1.0 * height_reward
            + 1.0 * upright_reward
            - still_penalty
            - symmetry_penalty
            - action_rate_penalty
            - torque_penalty
        )

        self.prev_action = action.copy()

        terminated = bool(
            abs(pitch) > self.max_tilt_rad
            or abs(roll) > self.max_tilt_rad
            or base_height < self.min_height
            or not np.all(np.isfinite(obs))
        )
        truncated = self.step_count >= self.max_episode_steps

        info = {
            "pitch_deg": math.degrees(pitch),
            "roll_deg": math.degrees(roll),
            "base_height": base_height,
            "v_x_local": v_x_local,
            "yaw_rate": yaw_rate,
            "v_x_cmd": self.v_x_cmd,
            "yaw_rate_cmd": self.yaw_rate_cmd,
            "target_height": self.target_height,
        }
        return obs, float(reward), terminated, truncated, info
