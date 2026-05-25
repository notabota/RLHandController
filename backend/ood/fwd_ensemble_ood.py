"""OOD scorer using forward-dynamics ensemble variance.

Loads N forward-dynamics models trained on in-distribution rollouts. At
inference, all members predict next_obs given (obs, action). Their pairwise
disagreement (per-feature std averaged) is the OOD signal.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Optional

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


class FwdEnsembleOOD:
    def __init__(self, dir_path: str | Path, device: str = "cpu"):
        self.device = device
        self.members: List[FwdModel] = []
        for path in sorted(Path(dir_path).glob("fwd_*.pt")):
            ck = torch.load(path, map_location=device, weights_only=True)
            m = FwdModel(ck["obs_dim"], ck["action_dim"]).to(device)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            self.members.append(m)
        if not self.members:
            raise FileNotFoundError(f"no forward-dynamics members under {dir_path}")
        self._mean_in_dist: Optional[float] = None
        self._std_in_dist: Optional[float] = None

    @torch.no_grad()
    def predictions(self, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a = torch.as_tensor(action, dtype=torch.float32, device=self.device).unsqueeze(0)
        out = np.empty((len(self.members), o.shape[1]), dtype=np.float32)
        for i, m in enumerate(self.members):
            out[i] = m(o, a).cpu().numpy().squeeze(0)
        return out

    def raw_score(self, obs: np.ndarray, action: np.ndarray) -> float:
        preds = self.predictions(obs, action)
        return float(preds.std(axis=0).mean())

    def member_summary(self, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        preds = self.predictions(obs, action)
        # one scalar per member: the L2 norm of its predicted next-obs delta
        return np.linalg.norm(preds - obs[None, :], axis=1)

    def calibrate(self, observations: np.ndarray, actions: np.ndarray):
        scores = np.array([self.raw_score(o, a) for o, a in zip(observations, actions)])
        self._mean_in_dist = float(scores.mean())
        self._std_in_dist = float(scores.std() + 1e-6)

    def score(self, obs: np.ndarray, action: np.ndarray) -> float:
        s = self.raw_score(obs, action)
        if self._mean_in_dist is None or self._std_in_dist is None:
            return s
        z = (s - self._mean_in_dist) / self._std_in_dist
        return float(1.0 / (1.0 + np.exp(-z)))

    def save_stats(self, path: str | Path):
        with open(path, "wb") as f:
            pickle.dump({
                "mean_in_dist": self._mean_in_dist,
                "std_in_dist": self._std_in_dist,
            }, f)

    def load_stats(self, path: str | Path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        self._mean_in_dist = d["mean_in_dist"]
        self._std_in_dist = d["std_in_dist"]
