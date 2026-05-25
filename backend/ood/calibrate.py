"""One-shot calibration: collect in-dist observations and fit scorer stats."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from backend.envs import ObjectDescriptor, ReachEnv
from backend.ood.ensemble_ood import EnsembleOODScorer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble-dir", type=str, default="backend/checkpoints/ensemble")
    parser.add_argument("--n-obs", type=int, default=2000)
    parser.add_argument("--out", type=str, default="backend/checkpoints/ood_stats.pkl")
    args = parser.parse_args()

    scorer = EnsembleOODScorer(args.ensemble_dir)
    env = ReachEnv(descriptor=ObjectDescriptor())
    obs_list = []
    obs, _ = env.reset(seed=0)
    for _ in range(args.n_obs):
        obs_list.append(obs.copy())
        a = env.action_space.sample()
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            obs, _ = env.reset()
    obs_arr = np.array(obs_list, dtype=np.float32)
    scorer.calibrate(obs_arr)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump({
            "mean_in_dist": scorer._mean_in_dist,
            "std_in_dist": scorer._std_in_dist,
        }, f)
    print(f"[calibrate] mean={scorer._mean_in_dist:.4f} std={scorer._std_in_dist:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
