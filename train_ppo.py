from __future__ import annotations

import argparse
import os
from pathlib import Path

import gymnasium as gym

# Registers PandaPush-v0 as an importable side effect.
import panda_push_env  # noqa: F401

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env-id", default="PandaPush-v0")
    p.add_argument("--total-timesteps", type=int, default=500_000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-dir", default="./runs/ppo_panda_push")
    p.add_argument("--save-path", default="./models/ppo_panda_push.zip")
    p.add_argument("--vecnorm-path", default="./models/ppo_panda_push_vecnorm.pkl")
    p.add_argument("--checkpoint-freq", type=int, default=50_000,
                   help="Env steps between checkpoints (per-env count).")
    p.add_argument("--eval-freq", type=int, default=25_000,
                   help="Env steps between evaluations (per-env count).")
    p.add_argument("--n-eval-episodes", type=int, default=10)
    p.add_argument("--subproc", action="store_true",
                   help="Use SubprocVecEnv instead of DummyVecEnv.")
    return p.parse_args()


def make_env_fn(env_id: str, rank: int, seed: int, log_dir: str):
    def _thunk():
        env = gym.make(env_id)
        env = Monitor(env, filename=os.path.join(log_dir, f"monitor_{rank}"))
        env.reset(seed=seed + rank)
        return env
    return _thunk


def main() -> None:
    args = parse_args()

    log_dir = Path(args.log_dir)
    tb_dir = log_dir / "tb"
    ckpt_dir = log_dir / "checkpoints"
    best_dir = log_dir / "best_model"
    eval_log_dir = log_dir / "eval"
    for d in (log_dir, tb_dir, ckpt_dir, best_dir, eval_log_dir):
        d.mkdir(parents=True, exist_ok=True)

    save_path = Path(args.save_path)
    vecnorm_path = Path(args.vecnorm_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    vecnorm_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Training vec env ---
    env_fns = [make_env_fn(args.env_id, i, args.seed, str(log_dir))
               for i in range(args.n_envs)]
    VecCls = SubprocVecEnv if args.subproc and args.n_envs > 1 else DummyVecEnv
    train_env = VecCls(env_fns)
    train_env = VecNormalize(
        train_env, norm_obs=True, norm_reward=True, clip_obs=10.0,
    )

    # --- Eval vec env (single env, no reward normalization) ---
    eval_env = DummyVecEnv([make_env_fn(args.env_id, 999, args.seed + 12345, str(log_dir))])
    eval_env = VecNormalize(
        eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0,
        training=False,
    )
    # Share running statistics with the training env so eval sees normalized obs.
    eval_env.obs_rms = train_env.obs_rms
    eval_env.ret_rms = train_env.ret_rms

    # --- Callbacks ---
    checkpoint_cb = CheckpointCallback(
        save_freq=max(args.checkpoint_freq // args.n_envs, 1),
        save_path=str(ckpt_dir),
        name_prefix="ppo_panda_push",
        save_replay_buffer=False,
        save_vecnormalize=True,
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(best_dir),
        log_path=str(eval_log_dir),
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=args.n_eval_episodes,
        deterministic=True,
        render=False,
    )

    # --- Model ---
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
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        seed=args.seed,
        tensorboard_log=str(tb_dir),
        verbose=1,
    )

    print(f"[train_ppo] Training PPO on {args.env_id} for {args.total_timesteps} timesteps "
          f"across {args.n_envs} envs.")
    print(f"[train_ppo] TensorBoard logs: {tb_dir}")

    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=[checkpoint_cb, eval_cb],
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("[train_ppo] Interrupted \u2014 saving current model before exit.")

    # Persist final model + normalization stats.
    model.save(str(save_path))
    train_env.save(str(vecnorm_path))
    print(f"[train_ppo] Saved final model to {save_path}")
    print(f"[train_ppo] Saved VecNormalize stats to {vecnorm_path}")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
