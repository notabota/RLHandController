"""Roll out the IK oracle on the in-distribution task to build a BC dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from backend.envs import ObjectDescriptor, ReachEnv
from backend.policies.ik_policy import IKPolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-eps", type=int, default=400)
    parser.add_argument("--out", type=str, default="backend/checkpoints/bc_data.npz")
    args = parser.parse_args()

    desc = ObjectDescriptor()
    env = ReachEnv(descriptor=desc, seed=0)
    pi = IKPolicy()

    obs_list, act_list, next_obs_list = [], [], []

    for ep in range(args.n_eps):
        obs, _ = env.reset(seed=ep)
        pi.reset()
        for _ in range(200):
            a, _ = pi.predict(obs)
            next_obs, r, term, trunc, info = env.step(a)
            obs_list.append(obs.astype(np.float32))
            act_list.append(a.astype(np.float32))
            next_obs_list.append(next_obs.astype(np.float32))
            obs = next_obs
            if trunc:
                break

    obs_arr = np.array(obs_list, dtype=np.float32)
    act_arr = np.array(act_list, dtype=np.float32)
    next_arr = np.array(next_obs_list, dtype=np.float32)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, obs=obs_arr, action=act_arr, next_obs=next_arr)
    print(f"[bc-data] saved {obs_arr.shape[0]} transitions -> {args.out}")


if __name__ == "__main__":
    main()
