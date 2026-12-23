import argparse
import os
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, sync_envs_normalization

from env import WheeledLeggedBalanceEnv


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


def make_env():
    def _init():
        return Monitor(WheeledLeggedBalanceEnv())
    return _init


def main():
    parser = argparse.ArgumentParser(description="Train Stage 1 wheeled-legged balance with PPO.")
    parser.add_argument("--timesteps", type=int, default=300_000, help="Total training timesteps.")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "runs", "models")
    os.makedirs(models_dir, exist_ok=True)

    vecnorm_path = os.path.join(models_dir, "vecnormalize.pkl")

    train_env = DummyVecEnv([make_env()])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_env = DummyVecEnv([make_env()])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)

    eval_freq = min(10_000, max(1_000, args.timesteps // 10))
    eval_callback = SyncNormEvalCallback(
        eval_env,
        best_model_save_path=models_dir,
        log_path=None,
        eval_freq=eval_freq,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
        vecnorm_save_path=vecnorm_path,
    )

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        verbose=1,
        tensorboard_log=None,
    )

    model.learn(total_timesteps=args.timesteps, callback=eval_callback, progress_bar=False)

    best_model_path = os.path.join(models_dir, "best_model.zip")
    if not os.path.exists(best_model_path):
        model.save(best_model_path)
    if not os.path.exists(vecnorm_path):
        train_env.save(vecnorm_path)

    print(f"Training finished. Best mean eval reward: {eval_callback.best_mean_reward:.2f}")
    print(f"Best model saved to: {best_model_path}")
    print(f"VecNormalize stats saved to: {vecnorm_path}")


if __name__ == "__main__":
    main()
