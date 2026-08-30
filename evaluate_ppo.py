"""Evaluate a trained PPO policy for the Panda cube-pushing task.

Usage:
    python evaluate_ppo.py --episodes 20
    python evaluate_ppo.py --render
    python evaluate_ppo.py --stochastic --seed 42
    python evaluate_ppo.py --model ./models/ppo_panda_push.zip --vecnorm ./models/ppo_panda_push_vecnorm.pkl
"""

import argparse
import os
import sys
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO push policy.")
    parser.add_argument(
        "--model",
        default=None,
        help="Path to the model zip. Defaults to runs/ppo_panda_push/best_model/best_model.zip, "
             "falling back to models/ppo_panda_push.zip.",
    )
    parser.add_argument(
        "--vecnorm",
        default=None,
        help="Path to the VecNormalize pickle. Defaults to "
             "runs/ppo_panda_push/vecnormalize.pkl, falling back to "
             "models/ppo_panda_push_vecnorm.pkl.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=20,
        help="Number of evaluation episodes (default: 20).",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Open the MuJoCo viewer during evaluation.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions stochastically instead of using the deterministic mean.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (default: 0).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=500,
        help="Maximum steps per episode (default: 500).",
    )
    return parser.parse_args()


def resolve_path(user_path, *fallbacks):
    """Return the first path that exists, or raise if none do."""
    if user_path is not None:
        if os.path.exists(user_path):
            return user_path
        print(f"[warn] Specified path not found: {user_path}")
    for p in fallbacks:
        if os.path.exists(p):
            return p
    return None


def main():
    args = parse_args()

    # imports
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    except ImportError:
        sys.exit(
            "stable-baselines3 not found. "
            "Activate the venv: source ~/sb3_venv/bin/activate"
        )

    try:
        import gymnasium as gym
    except ImportError:
        sys.exit("gymnasium not found. Activate the venv: source ~/sb3_venv/bin/activate")

    # Register the environment
    import importlib.util
    env_module_path = os.path.join(os.path.dirname(__file__), "panda_push_env.py")
    spec = importlib.util.spec_from_file_location("panda_push_env", env_module_path)
    env_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(env_module)

    # model path
    model_path = resolve_path(
        args.model,
        "runs/ppo_panda_push/best_model/best_model.zip",
        "models/ppo_panda_push.zip",
    )
    if model_path is None:
        sys.exit(
            "No trained model found. Train first with:\n"
            "  python train_ppo.py --total-timesteps 500000"
        )
    print(f"Loading model: {model_path}")

    # vecnorm path
    vecnorm_path = resolve_path(
        args.vecnorm,
        "runs/ppo_panda_push/vecnormalize.pkl",
        "models/ppo_panda_push_vecnorm.pkl",
    )
    if vecnorm_path is None:
        print("[warn] No VecNormalize pickle found — running without observation normalization.")

    # build env
    render_mode = "human" if args.render else None

    def make_env():
        env = gym.make("PandaPush-v0", render_mode=render_mode, max_episode_steps=args.max_steps)
        return env

    vec_env = DummyVecEnv([make_env])

    if vecnorm_path is not None:
        print(f"Loading VecNormalize: {vecnorm_path}")
        vec_env = VecNormalize.load(vecnorm_path, vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
    else:
        print("[warn] Skipping VecNormalize — observations will not be normalized.")

    # load model
    model = PPO.load(model_path, env=vec_env)

    # Set seeds
    np.random.seed(args.seed)

    # eval loop
    deterministic = not args.stochastic
    episode_rewards = []
    episode_lengths = []
    successes = []

    print(f"\nEvaluating {args.episodes} episodes (deterministic={deterministic}) ...\n")

    for ep in range(args.episodes):
        obs = vec_env.reset()
        ep_reward = 0.0
        ep_length = 0
        ep_success = False
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, done, info = vec_env.step(action)
            ep_reward += float(reward[0])
            ep_length += 1

            # Check success from info dict
            if isinstance(info, (list, tuple)) and len(info) > 0:
                ep_info = info[0]
            else:
                ep_info = info
            if ep_info.get("is_success", False):
                ep_success = True

            if done:
                break

        episode_rewards.append(ep_reward)
        episode_lengths.append(ep_length)
        successes.append(ep_success)

        status = "SUCCESS" if ep_success else "fail"
        print(
            f"  Episode {ep + 1:3d}/{args.episodes}  "
            f"reward={ep_reward:8.2f}  "
            f"length={ep_length:4d}  "
            f"{status}"
        )

    vec_env.close()

    # summary
    success_rate = np.mean(successes) * 100.0
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    mean_length = np.mean(episode_lengths)

    print("\n" + "=" * 55)
    print(f"  Episodes evaluated : {args.episodes}")
    print(f"  Success rate       : {success_rate:.1f}%")
    print(f"  Mean reward        : {mean_reward:.2f} ± {std_reward:.2f}")
    print(f"  Mean episode length: {mean_length:.1f} steps")
    print("=" * 55)


if __name__ == "__main__":
    main()
