"""Ensemble of forward-dynamics MLPs trained on (obs, action) -> next_obs.

Variance across members at test time = epistemic uncertainty. Used as the OOD
signal: novel object descriptors push (obs, action) outside the training
distribution, so member predictions diverge.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class FwdModel(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, obs_dim),
        )

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, action], dim=-1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="backend/checkpoints/bc_data.npz")
    parser.add_argument("--out-dir", type=str, default="backend/checkpoints/fwd_ensemble")
    parser.add_argument("--n-members", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    data = np.load(args.data)
    obs = torch.from_numpy(data["obs"]).to(args.device)
    act = torch.from_numpy(data["action"]).to(args.device)
    next_obs = torch.from_numpy(data["next_obs"]).to(args.device)
    obs_dim = obs.shape[1]
    action_dim = act.shape[1]
    n = obs.shape[0]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loss_fn = nn.MSELoss()
    for m_idx in range(args.n_members):
        torch.manual_seed(100 + m_idx)
        # bootstrap sample: each member sees a random subsample with replacement
        idx_boot = torch.randint(0, n, (n,), device=args.device)
        obs_m = obs[idx_boot]
        act_m = act[idx_boot]
        next_m = next_obs[idx_boot]

        model = FwdModel(obs_dim, action_dim).to(args.device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        for epoch in range(args.epochs):
            perm = torch.randperm(n, device=args.device)
            ep_loss = 0.0
            batches = 0
            for i in range(0, n, args.batch_size):
                ids = perm[i : i + args.batch_size]
                pred = model(obs_m[ids], act_m[ids])
                loss = loss_fn(pred, next_m[ids])
                opt.zero_grad()
                loss.backward()
                opt.step()
                ep_loss += loss.item()
                batches += 1
        path = out_dir / f"fwd_{m_idx:02d}.pt"
        torch.save({"state_dict": model.state_dict(), "obs_dim": obs_dim, "action_dim": action_dim}, path)
        print(f"[fwd] member {m_idx} final epoch loss={ep_loss / max(1,batches):.5f} -> {path.name}")


if __name__ == "__main__":
    main()
