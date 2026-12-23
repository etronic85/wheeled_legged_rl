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


class WheeledLeggedHeightEnv(gym.Env):
    """Stage 2 Variable Height Environment for a 2-wheeled legged robot.

    All 6 actuators are active at 50 Hz (10 MuJoCo substeps of 0.002 s):
      - action[0:4]: leg position deltas around nominal home posture [hip_L, knee_L, hip_R, knee_R]
      - action[4:6]: normalized wheel torques [wheel_L, wheel_R]

    Kinematic reachable height range (verified on wheeled_legged.xml):
      - Symmetric crouch (hip=-0.80, knee=1.60): ~0.232 m (extreme crouch ~0.213 m)
      - Nominal home (hip=-0.50, knee=1.00): 0.2756 m
      - Symmetric tall (hip=-0.10, knee=0.20): ~0.304 m
    We sample target_height in [0.225, 0.300] m.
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

        # Target height range (m)
        self.min_target_height = 0.225
        self.max_target_height = 0.300
        self.target_height = 0.2756
        self._next_command_step = 250

        # Termination thresholds
        self.max_tilt_rad = math.radians(45.0)
        self.min_height = 0.12

        # Sensor addresses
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

        # Observation space (22D):
        # [pitch, pitch_vel, roll, roll_vel,
        #  hip_L_pos, knee_L_pos, hip_R_pos, knee_R_pos,
        #  hip_L_vel, knee_L_vel, hip_R_vel, knee_R_vel,
        #  wheel_L_vel, wheel_R_vel,
        #  base_height, target_height,
        #  prev_action (6)]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(22,), dtype=np.float32
        )

        self.prev_action = np.zeros(6, dtype=np.float32)
        self.step_count = 0

    def _sensor_adr(self, name: str) -> int:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            raise ValueError(f"Sensor '{name}' not found in XML model.")
        return int(self.model.sensor_adr[sid])

    def set_target_height(self, height: float) -> None:
        self.target_height = float(np.clip(height, self.min_target_height, self.max_target_height))

    def _sample_target_height(self) -> float:
        return float(self.np_random.uniform(self.min_target_height, self.max_target_height))

    def _get_obs(self):
        sd = self.data.sensordata
        quat = sd[self._imu_quat_adr : self._imu_quat_adr + 4]
        gyro = sd[self._imu_gyro_adr : self._imu_gyro_adr + 3]

        roll, pitch, _ = quat_to_euler_xyz(quat)
        roll_vel = float(gyro[0])
        pitch_vel = float(gyro[1])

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
                self.target_height,
                *self.prev_action.tolist(),
            ],
            dtype=np.float32,
        )
        return obs, pitch, roll, base_height, (hip_l_pos, knee_l_pos, hip_r_pos, knee_r_pos), (wheel_l_vel, wheel_r_vel)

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
            self.target_height = self._sample_target_height()
            self._next_command_step = int(self.np_random.integers(200, 301))  # 4-6 s at 50 Hz

        obs, *_ = self._get_obs()
        return obs, {"target_height": self.target_height}

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        # Map leg actions as bounded deltas around nominal home posture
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

        # Periodically sample a new target height every 4-6 s
        if self.auto_command and self.step_count >= self._next_command_step:
            self.target_height = self._sample_target_height()
            self._next_command_step = self.step_count + int(self.np_random.integers(200, 301))

        obs, pitch, roll, base_height, leg_pos, wheel_vels = self._get_obs()
        hip_l_pos, knee_l_pos, hip_r_pos, knee_r_pos = leg_pos
        wheel_l_vel, wheel_r_vel = wheel_vels

        # Rewards
        height_err = base_height - self.target_height
        height_reward = math.exp(-((height_err / 0.03) ** 2))
        upright_reward = math.exp(-5.0 * (pitch * pitch + roll * roll))
        alive_bonus = 0.5

        # Symmetry penalty
        symmetry_penalty = 0.2 * (
            (hip_l_pos - hip_r_pos) ** 2 + (knee_l_pos - knee_r_pos) ** 2
        )

        # Smoothness and efficiency penalties
        action_rate_penalty = 0.05 * float(np.sum((action - self.prev_action) ** 2))
        wheel_torque_penalty = 0.015 * float(np.sum(action[4:6] ** 2))
        wheel_vel_penalty = 0.002 * (wheel_l_vel * wheel_l_vel + wheel_r_vel * wheel_r_vel)

        reward = (
            alive_bonus
            + 1.5 * height_reward
            + 1.0 * upright_reward
            - symmetry_penalty
            - action_rate_penalty
            - wheel_torque_penalty
            - wheel_vel_penalty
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
            "target_height": self.target_height,
            "height_err": height_err,
        }
        return obs, float(reward), terminated, truncated, info
