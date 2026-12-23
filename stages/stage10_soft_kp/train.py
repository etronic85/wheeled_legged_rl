import argparse
import datetime
import os
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecNormalize,
    sync_envs_normalization,
)

from env import WheeledLeggedSoftKpEnv


class SyncNormEvalCallback(EvalCallback):
    """EvalCallback that syncs VecNormalize stats before evaluation and saves them with the best model."""

    def __init__(self, *args, vecnorm_save_path: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.vecnorm_save_path = vecnorm_save_path

    def _on_step(self) -> bool:
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            sync_envs_normalization(self.training_env, self.eval_env)
        prev_best = self.best_mean_reward
        result = super()._on_step()
        if self.best_mean_reward > prev_best and isinstance(self.training_env, VecNormalize):
            self.training_env.save(self.vecnorm_save_path)
        return result


def make_env(rank: int, seed: int = 0):
    def _init():
        env = Monitor(WheeledLeggedSoftKpEnv())
        env.reset(seed=seed + rank)
        return env
    return _init


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Stage 10 soft-kp driving with PPO + SubprocVecEnv.")
    parser.add_argument("--timesteps", type=int, default=1_000_000, help="Total fine-tuning timesteps.")
    parser.add_argument("--n-envs", type=int, default=2, help="Number of parallel SubprocVecEnv workers.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Fine-tuning learning rate.")
    parser.add_argument("--run-name", type=str, default=None, help="Optional run folder name.")
    args = parser.parse_args()

    stage_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(stage_dir))

    if args.run_name is None:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{ts}_soft_kp"
    else:
        run_name = args.run_name

    run_dir = os.path.join(stage_dir, "runs", run_name)
    logs_dir = os.path.join(run_dir, "logs")
    models_dir = os.path.join(run_dir, "models")
    media_dir = os.path.join(run_dir, "media")
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(media_dir, exist_ok=True)

    # Read-only starting checkpoint from stage3b_cmd_drive_smooth
    src_models_dir = os.path.join(
        project_root, "stages", "stage3b_cmd_drive_smooth", "runs", "stage3b_auto", "models"
    )
    src_model_path = os.path.join(src_models_dir, "best_model.zip")
    src_vecnorm_path = os.path.join(src_models_dir, "vecnormalize.pkl")

    if not os.path.exists(src_model_path):
        raise FileNotFoundError(f"Source model not found: {src_model_path}")
    if not os.path.exists(src_vecnorm_path):
        raise FileNotFoundError(f"Source VecNormalize not found: {src_vecnorm_path}")

    vecnorm_save_path = os.path.join(models_dir, "vecnormalize.pkl")

    train_env = SubprocVecEnv([make_env(i, seed=100) for i in range(args.n_envs)])
    train_env = VecNormalize.load(src_vecnorm_path, train_env)
    train_env.training = True
    train_env.norm_reward = True

    eval_env = DummyVecEnv([make_env(0, seed=999)])
    eval_env = VecNormalize.load(src_vecnorm_path, eval_env)
    eval_env.training = False
    eval_env.norm_reward = False

    # eval_freq is per callback call (each call advances n_envs timesteps)
    eval_freq = max(1, 25_000 // args.n_envs)
    eval_callback = SyncNormEvalCallback(
        eval_env,
        best_model_save_path=models_dir,
        log_path=logs_dir,
        eval_freq=eval_freq,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
        vecnorm_save_path=vecnorm_save_path,
    )

    model = PPO.load(
        src_model_path,
        env=train_env,
        tensorboard_log=logs_dir,
        custom_objects={"learning_rate": args.lr},
    )
    model.learning_rate = args.lr
    model.lr_schedule = get_schedule_fn(args.lr)

    print(f"Starting Stage 10 soft-kp fine-tuning: run_dir={run_dir}")
    print(f"timesteps={args.timesteps}, n_envs={args.n_envs}, lr={args.lr}")
    model.learn(
        total_timesteps=args.timesteps,
        callback=eval_callback,
        reset_num_timesteps=True,
        progress_bar=False,
    )

    best_model_path = os.path.join(models_dir, "best_model.zip")
    if not os.path.exists(best_model_path):
        model.save(best_model_path)
    if not os.path.exists(vecnorm_save_path):
        train_env.save(vecnorm_save_path)

    train_env.close()
    eval_env.close()

    print(f"Fine-tuning finished. Best mean eval reward: {eval_callback.best_mean_reward:.2f}")
    print(f"RUN_DIR={run_dir}")
    print(f"Best model saved to: {best_model_path}")
    print(f"VecNormalize stats saved to: {vecnorm_save_path}")


if __name__ == "__main__":
    main()
