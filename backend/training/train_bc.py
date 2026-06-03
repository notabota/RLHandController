"""Behaviour cloning: train an MLP to map observations to the IK demonstrator's
actions. Snapshots at several points during training feed the demo's progression
scrubber, which shows the policy improving from random to smooth control.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


SNAPSHOT_FRACTIONS = (0.0, 0.20, 0.40, 0.70, 1.0)


class BCPolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
            nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="backend/checkpoints/bc_data.npz")
    parser.add_argument("--out-dir", type=str, default="backend/checkpoints")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    data = np.load(args.data)
    obs = torch.from_numpy(data["obs"]).to(args.device)
    act = torch.from_numpy(data["action"]).to(args.device)

    obs_dim = obs.shape[1]
    action_dim = act.shape[1]
    model = BCPolicy(obs_dim, action_dim).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    n = obs.shape[0]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fraction_done = {f: False for f in SNAPSHOT_FRACTIONS}

    def save_snap(frac: float):
        path = out_dir / f"bc_policy_{int(frac * 100):03d}.pt"
        torch.save({"state_dict": model.state_dict(), "obs_dim": obs_dim, "action_dim": action_dim}, path)
        print(f"saved {path.name}")

    # the 0% snapshot is the untrained baseline used in the evaluation
    save_snap(0.0)
    fraction_done[0.0] = True

    for epoch in range(args.epochs):
        perm = torch.randperm(n, device=args.device)
        ep_loss = 0.0
        batches = 0
        for i in range(0, n, args.batch_size):
            idx = perm[i : i + args.batch_size]
            pred = model(obs[idx])
            loss = loss_fn(pred, act[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()
            batches += 1
        ep_loss /= max(1, batches)
        prog = (epoch + 1) / args.epochs
        print(f"epoch {epoch + 1}/{args.epochs} loss={ep_loss:.5f}")
        for f in SNAPSHOT_FRACTIONS:
            if not fraction_done[f] and prog >= f:
                save_snap(f)
                fraction_done[f] = True

    save_snap(1.0)
    final = out_dir / "bc_policy_final.pt"
    torch.save({"state_dict": model.state_dict(), "obs_dim": obs_dim, "action_dim": action_dim}, final)
    print(f"saved {final.name}")


if __name__ == "__main__":
    main()
