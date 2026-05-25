"""Train SAC on the reach env, save staged checkpoints.

SAC is far more sample-efficient than PPO for continuous control. Position
actuators in the env make this easy to converge.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from backend.envs import ObjectDescriptor, make_env


CHECKPOINT_FRACTIONS = (0.0, 0.20, 0.40, 0.60, 0.70, 0.85, 1.0)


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
    parser.add_argument("--timesteps", type=int, default=120_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="backend/checkpoints")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    in_dist_desc = ObjectDescriptor()

    def env_fn(rank: int):
        return make_env(descriptor=in_dist_desc, seed=args.seed + rank)

    vec = VecMonitor(SubprocVecEnv([env_fn(i) for i in range(args.n_envs)]))

    from stable_baselines3.common.noise import NormalActionNoise
    n_actions = vec.action_space.shape[0]
    action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.3 * np.ones(n_actions))

    model = SAC(
        "MlpPolicy",
        vec,
        learning_rate=3e-4,
        buffer_size=200_000,
        batch_size=256,
        tau=0.005,
        gamma=0.98,
        train_freq=1,
        gradient_steps=1,
        learning_starts=5000,
        ent_coef=0.1,
        action_noise=action_noise,
        policy_kwargs={"net_arch": [256, 256]},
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
