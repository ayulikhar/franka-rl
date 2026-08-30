from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

# Registers PandaPush-v0 as a side-effect of import.
import panda_push_env  # noqa: F401

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Open MuJoCo and simulate a trained PandaPush PPO policy."
    )
    p.add_argument(
        "--model",
        default="./models/ppo_panda_push.zip",
        help="Path to the PPO .zip checkpoint from train_ppo.py.",
    )
    p.add_argument(
        "--vecnorm",
        default="./models/ppo_panda_push_vecnorm.pkl",
        help="Path to VecNormalize stats saved by train_ppo.py.",
    )
    p.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of episodes to run (loops forever if <= 0).",
    )
    p.add_argument(
        "--max-episode-steps",
        type=int,
        default=500,
        help="Max steps per episode during simulation (longer than training default).",
    )
    p.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions instead of using the deterministic policy mean.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--realtime",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sleep between steps to roughly match wall-clock sim time.",
    )
    return p.parse_args()


def resolve_checkpoint(path: str, kind: str) -> Path:
    """Prefer the given path; fall back to best_model for the policy zip."""
    candidate = Path(path)
    if candidate.exists():
        return candidate

    if kind == "model":
        fallback = Path("./runs/ppo_panda_push/best_model/best_model.zip")
        if fallback.exists():
            print(f"[simulate] {path} not found; using {fallback}")
            return fallback

    raise FileNotFoundError(
        f"{kind} not found: {path}\n"
        "Train first with: python train_ppo.py"
    )


def make_env(seed: int, max_episode_steps: int):
    def _thunk():
        # Override both the env's internal limit and Gymnasium's TimeLimit.
        env = gym.make("PandaPush-v0", max_episode_steps=max_episode_steps)
        env.unwrapped.max_episode_steps = max_episode_steps
        env.reset(seed=seed)
        return env
    return _thunk


def main() -> None:
    args = parse_args()
    model_path = resolve_checkpoint(args.model, "model")
    vecnorm_path = Path(args.vecnorm)

    venv = DummyVecEnv([make_env(args.seed, args.max_episode_steps)])
    if vecnorm_path.exists():
        venv = VecNormalize.load(str(vecnorm_path), venv)
        venv.training = False
        venv.norm_reward = False
    else:
        print(f"[warn] VecNormalize file not found at {vecnorm_path}; "
              "running without observation normalization.")

    model = PPO.load(str(model_path), env=venv, device="auto")

    # Same MjModel / MjData instance the policy steps — viewer tracks it live.
    # Walk down through VecNormalize -> DummyVecEnv -> gym wrappers to the base env.
    inner = venv
    while hasattr(inner, "venv"):
        inner = inner.venv
    base_env = inner.envs[0].unwrapped
    dt = float(base_env.model.opt.timestep * base_env.substeps)

    print(f"[simulate] Model:    {model_path}")
    print(f"[simulate] VecNorm:  {vecnorm_path if vecnorm_path.exists() else '(none)'}")
    print(f"[simulate] Episodes: {'infinite' if args.episodes <= 0 else args.episodes}")
    print(f"[simulate] Max steps/episode: {args.max_episode_steps}")
    print("[simulate] Close the MuJoCo window to stop.")

    successes = 0
    ep_idx = 0

    with mujoco.viewer.launch_passive(base_env.model, base_env.data) as viewer:
        while viewer.is_running():
            if args.episodes > 0 and ep_idx >= args.episodes:
                break

            obs = venv.reset()
            viewer.sync()
            done = False
            ep_reward = 0.0
            ep_len = 0
            info: dict = {}

            while viewer.is_running() and not done:
                action, _ = model.predict(obs, deterministic=not args.stochastic)
                obs, reward, dones, infos = venv.step(action)
                ep_reward += float(reward[0])
                ep_len += 1
                info = infos[0]
                done = bool(dones[0])
                viewer.sync()
                if args.realtime:
                    time.sleep(dt)

            if not viewer.is_running():
                break

            is_success = bool(info.get("is_success", False))
            successes += int(is_success)
            ep_idx += 1
            print(
                f"Episode {ep_idx:3d}  "
                f"reward={ep_reward:8.2f}  length={ep_len:3d}  "
                f"success={is_success}"
            )

            # On success, hold the scene for 2s so the goal state is visible.
            # Otherwise a short pause before the next reset.
            hold_s = 2.0 if is_success else 0.75
            pause_until = time.time() + hold_s
            while viewer.is_running() and time.time() < pause_until:
                mujoco.mj_forward(base_env.model, base_env.data)
                viewer.sync()
                time.sleep(0.02)

    if ep_idx > 0:
        print("\n=== Simulation summary ===")
        print(f"  Episodes:     {ep_idx}")
        print(f"  Success rate: {successes / ep_idx * 100:.1f}%  ({successes}/{ep_idx})")

    venv.close()


if __name__ == "__main__":
    main()
