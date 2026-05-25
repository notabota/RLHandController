"""Standalone live training segment.

Loads the 70% checkpoint and continues PPO training for a short budget while
saving incremental checkpoints. The demo server can be pointed at the output
directory to swap in newer policies on the fly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from backend.envs import ObjectDescriptor, make_env


class IncrementalSaveCallback(BaseCallback):
    def __init__(self, out_dir: Path, every_steps: int = 5_000):
        super().__init__()
        self.out_dir = out_dir
        self.every_steps = every_steps
        self._last = 0
        self._idx = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self.every_steps:
            self._last = self.num_timesteps
            path = self.out_dir / f"live_{self._idx:03d}.zip"
            self.model.save(str(path))
            print(f"[live] saved {path.name} at {self.num_timesteps}")
            self._idx += 1
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-from", type=str, default="backend/checkpoints/ppo_reach_070.zip")
    parser.add_argument("--timesteps", type=int, default=60_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--out", type=str, default="backend/checkpoints/live")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    desc = ObjectDescriptor()
    vec = VecMonitor(SubprocVecEnv([make_env(descriptor=desc, seed=42 + i) for i in range(args.n_envs)]))

    model = PPO.load(args.start_from, env=vec, device="cpu")
    cb = IncrementalSaveCallback(out_dir, every_steps=5_000)
    cb.model = model
    model.learn(total_timesteps=args.timesteps, callback=cb, reset_num_timesteps=False)
    model.save(str(out_dir / "live_final.zip"))


if __name__ == "__main__":
    main()
