"""Train PPO on the in-distribution ReachEnv and save staged checkpoints.

Saves checkpoints at 0%, 30%, 60%, 90%, 100% of training plus a 70% checkpoint
intended for the live "continue training" demo segment.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from backend.envs import ObjectDescriptor, make_env


CHECKPOINT_FRACTIONS = (0.0, 0.30, 0.60, 0.70, 0.90, 1.0)


class StagedCheckpointCallback(BaseCallback):
    def __init__(self, total_timesteps: int, out_dir: Path, fractions=CHECKPOINT_FRACTIONS):
        super().__init__()
        self.total_timesteps = total_timesteps
        self.out_dir = out_dir
        self.fractions = sorted(fractions)
        self._next_idx = 0

    def _on_step(self) -> bool:
        while (
            self._next_idx < len(self.fractions)
            and self.num_timesteps >= int(self.fractions[self._next_idx] * self.total_timesteps)
        ):
            frac = self.fractions[self._next_idx]
            path = self.out_dir / f"ppo_reach_{int(frac * 100):03d}.zip"
            self.model.save(str(path))
            print(f"[ckpt] saved {path.name} at step {self.num_timesteps}")
            self._next_idx += 1
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=400_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="backend/checkpoints")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    in_dist_desc = ObjectDescriptor(shape="box", color_rgb=(0.85, 0.15, 0.15), size=0.03, alpha=1.0)

    def env_fn(rank: int):
        return make_env(descriptor=in_dist_desc, seed=args.seed + rank)

    vec = SubprocVecEnv([env_fn(i) for i in range(args.n_envs)])
    vec = VecMonitor(vec)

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
        vf_coef=0.5,
        policy_kwargs={"net_arch": [128, 128]},
        seed=args.seed,
        verbose=1,
        tensorboard_log=str(out_dir / "tb"),
    )

    cb = StagedCheckpointCallback(args.timesteps, out_dir)
    cb.model = model
    model.learn(total_timesteps=args.timesteps, callback=cb)
    model.save(str(out_dir / "ppo_reach_final.zip"))
    print(f"[done] final model -> {out_dir / 'ppo_reach_final.zip'}")


if __name__ == "__main__":
    main()
