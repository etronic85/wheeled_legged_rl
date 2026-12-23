import os
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco


def quat_to_euler_xyz(quat: np.ndarray) -> tuple[float, float, float]:
    """Convert MuJoCo quaternion [w, x, y, z] to (roll, pitch, yaw) in radians."""
    w, x, y, z = quat

    # Roll (x-axis rotation)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis rotation)
    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)

    # Yaw (z-axis rotation)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


class WheeledLeggedBalanceEnv(gym.Env):
    """Stage 1 Balance Environment for a 2-wheeled legged robot (Ascento/Diablo style).

    Leg joints (hip_L, knee_L, hip_R, knee_R) are held fixed at their nominal flexed
    posture via position actuators. The agent controls normalized torques for wheel_L
    and wheel_R at 50 Hz (10 MuJoCo substeps of 0.002 s).
    """

    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(
        self,
        xml_path: str | None = None,
        max_episode_steps: int = 1000,
        render_mode: str | None = None,
    ):
        super().__init__()
        if xml_path is None:
            xml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wheeled_legged.xml")

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.n_substeps = 10  # 0.002 s * 10 = 0.02 s -> 50 Hz
        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode

        # Nominal flexed leg targets (hip_L, knee_L, hip_R, knee_R)
        self.nominal_leg_ctrl = np.array([-0.5, 1.0, -0.5, 1.0], dtype=np.float64)
        self.nominal_height = 0.2756

        # Termination thresholds
        self.max_tilt_rad = math.radians(45.0)
        self.min_height = 0.15

        # Sensor addresses for fast lookup
        self._imu_quat_adr = self._sensor_adr("imu_quat")
        self._imu_gyro_adr = self._sensor_adr("imu_gyro")
        self._wheel_l_vel_adr = self._sensor_adr("wheel_L_vel")
        self._wheel_r_vel_adr = self._sensor_adr("wheel_R_vel")

        # Action space: normalized torque for [wheel_L, wheel_R]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Observation space:
        # [pitch, pitch_vel, roll, roll_vel, wheel_vel_L, wheel_vel_R, prev_action_L, prev_action_R]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32
        )

        self.prev_action = np.zeros(2, dtype=np.float32)
        self.step_count = 0

    def _sensor_adr(self, name: str) -> int:
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            raise ValueError(f"Sensor '{name}' not found in XML model.")
        return int(self.model.sensor_adr[sid])

    def _get_obs(self) -> tuple[np.ndarray, float, float, float]:
        quat = self.data.sensordata[self._imu_quat_adr : self._imu_quat_adr + 4]
        gyro = self.data.sensordata[self._imu_gyro_adr : self._imu_gyro_adr + 3]
        wheel_vel_l = float(self.data.sensordata[self._wheel_l_vel_adr])
        wheel_vel_r = float(self.data.sensordata[self._wheel_r_vel_adr])

        roll, pitch, _ = quat_to_euler_xyz(quat)
        roll_vel = float(gyro[0])
        pitch_vel = float(gyro[1])

        obs = np.array(
            [
                pitch,
                pitch_vel,
                roll,
                roll_vel,
                wheel_vel_l,
                wheel_vel_r,
                float(self.prev_action[0]),
                float(self.prev_action[1]),
            ],
            dtype=np.float32,
        )
        chassis_z = float(self.data.qpos[2])
        return obs, pitch, roll, chassis_z

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)

        # Reset to the 'home' keyframe
        key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        if key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, key_id)
        else:
            mujoco.mj_resetData(self.model, self.data)

        # Small random pitch perturbation (±5 deg) and angular velocity perturbation
        pitch_perturb = self.np_random.uniform(-math.radians(5.0), math.radians(5.0))
        half_p = 0.5 * pitch_perturb
        self.data.qpos[3] = math.cos(half_p)  # w
        self.data.qpos[4] = 0.0               # x
        self.data.qpos[5] = math.sin(half_p)  # y (pitch)
        self.data.qpos[6] = 0.0               # z

        # Angular velocity perturbation (roll_vel, pitch_vel, yaw_vel)
        self.data.qvel[3] = self.np_random.uniform(-0.15, 0.15)
        self.data.qvel[4] = self.np_random.uniform(-0.25, 0.25)
        self.data.qvel[5] = self.np_random.uniform(-0.10, 0.10)

        # Set nominal leg control targets and zero wheel torque
        self.data.ctrl[:4] = self.nominal_leg_ctrl
        self.data.ctrl[4:6] = 0.0

        mujoco.mj_forward(self.model, self.data)

        self.prev_action = np.zeros(2, dtype=np.float32)
        self.step_count = 0

        obs, _, _, _ = self._get_obs()
        return obs, {}

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        # Hold legs fixed at nominal flexed posture; apply wheel torques
        self.data.ctrl[:4] = self.nominal_leg_ctrl
        self.data.ctrl[4] = float(action[0])
        self.data.ctrl[5] = float(action[1])

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        obs, pitch, roll, chassis_z = self._get_obs()

        wheel_vel_l = float(obs[4])
        wheel_vel_r = float(obs[5])

        # Reward shaping
        upright_reward = math.exp(-5.0 * (pitch * pitch + roll * roll))
        height_reward = math.exp(-20.0 * ((chassis_z - self.nominal_height) ** 2))
        alive_bonus = 0.5

        wheel_vel_penalty = 0.002 * (wheel_vel_l * wheel_vel_l + wheel_vel_r * wheel_vel_r)
        torque_penalty = 0.02 * float(np.sum(action * action))
        action_rate_penalty = 0.05 * float(np.sum((action - self.prev_action) ** 2))

        reward = (
            alive_bonus
            + 1.0 * upright_reward
            + 0.5 * height_reward
            - wheel_vel_penalty
            - torque_penalty
            - action_rate_penalty
        )

        self.prev_action = action.copy()

        # Termination condition
        terminated = bool(
            abs(pitch) > self.max_tilt_rad
            or abs(roll) > self.max_tilt_rad
            or chassis_z < self.min_height
            or not np.all(np.isfinite(obs))
        )
        truncated = self.step_count >= self.max_episode_steps

        info = {
            "pitch_deg": math.degrees(pitch),
            "roll_deg": math.degrees(roll),
            "chassis_z": chassis_z,
        }
        return obs, float(reward), terminated, truncated, info
