"""Train an ensemble of PPO value heads (different seeds) for OOD scoring.

Trains N independent PPO agents on the same in-distribution task. At inference
time, the variance of their value predictions on a state is used as an epistemic
uncertainty signal: high variance => out-of-distribution input.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from backend.envs import ObjectDescriptor, make_env


def train_one(seed: int, timesteps: int, n_envs: int, out_path: Path):
    in_dist_desc = ObjectDescriptor()

    def env_fn(rank: int):
        return make_env(descriptor=in_dist_desc, seed=seed * 1000 + rank)

    vec = VecMonitor(SubprocVecEnv([env_fn(i) for i in range(n_envs)]))
    model = PPO(
        "MlpPolicy",
        vec,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=512,
        n_epochs=10,
        gamma=0.98,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        seed=seed,
        policy_kwargs={"net_arch": [128, 128]},
        verbose=0,
    )
    model.learn(total_timesteps=timesteps)
    model.save(str(out_path))
    print(f"[ensemble] seed={seed} -> {out_path.name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble-size", type=int, default=5)
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--out", type=str, default="backend/checkpoints/ensemble")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.ensemble_size):
        out_path = out_dir / f"member_{i:02d}.zip"
        train_one(seed=100 + i, timesteps=args.timesteps, n_envs=args.n_envs, out_path=out_path)


if __name__ == "__main__":
    main()
