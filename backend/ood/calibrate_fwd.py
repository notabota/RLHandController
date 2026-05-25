"""Calibrate forward-ensemble OOD scorer using rollouts of the trained BC policy."""
import argparse
from pathlib import Path

import numpy as np
import torch

from backend.envs import ObjectDescriptor, ReachEnv
from backend.ood.fwd_ensemble_ood import FwdEnsembleOOD
from backend.training.train_bc import BCPolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bc-ckpt", type=str, default="backend/checkpoints/bc_policy_final.pt")
    parser.add_argument("--ensemble-dir", type=str, default="backend/checkpoints/fwd_ensemble")
    parser.add_argument("--out", type=str, default="backend/checkpoints/fwd_ood_stats.pkl")
    parser.add_argument("--n-eps", type=int, default=120)
    args = parser.parse_args()

    ck = torch.load(args.bc_ckpt, map_location="cpu", weights_only=True)
    policy = BCPolicy(ck["obs_dim"], ck["action_dim"])
    policy.load_state_dict(ck["state_dict"])
    policy.eval()

    env = ReachEnv(descriptor=ObjectDescriptor(), seed=0)
    scorer = FwdEnsembleOOD(args.ensemble_dir)

    obs_list, act_list = [], []
    for ep in range(args.n_eps):
        obs, _ = env.reset(seed=ep)
        for _ in range(200):
            with torch.no_grad():
                a = policy(torch.from_numpy(obs).float().unsqueeze(0)).squeeze(0).numpy()
            obs_list.append(obs.copy())
            act_list.append(a.copy())
            obs, r, t, tr, info = env.step(a)
            if tr:
                break

    obs_arr = np.array(obs_list, dtype=np.float32)
    act_arr = np.array(act_list, dtype=np.float32)
    # match the server's velocity clamp
    obs_arr[:, 3:6] = np.clip(obs_arr[:, 3:6], -2.5, 2.5)
    scorer.calibrate(obs_arr, act_arr)
    print(f"[calibrate-fwd] BC rollout mean={scorer._mean_in_dist:.5f} std={scorer._std_in_dist:.5f} "
          f"over {obs_arr.shape[0]} samples")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    scorer.save_stats(args.out)
    print(f"[calibrate-fwd] saved -> {args.out}")


if __name__ == "__main__":
    main()
