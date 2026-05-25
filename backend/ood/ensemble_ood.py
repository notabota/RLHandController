"""Epistemic-uncertainty OOD scorer using a PPO value-head ensemble.

The ensemble is trained with `backend.training.train_ensemble`. At inference,
each member's value V(s) prediction is collected for the same observation; the
standard deviation across members is the epistemic uncertainty signal. The
scorer also tracks running in-distribution stats for normalization and exposes
a calibrated `score(obs) -> float in [0,1]` and `is_ood(obs) -> bool`.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from stable_baselines3 import PPO


class EnsembleOODScorer:
    def __init__(self, ensemble_dir: str | Path, device: str = "cpu"):
        self.device = device
        self.members: List[PPO] = []
        ensemble_dir = Path(ensemble_dir)
        for path in sorted(ensemble_dir.glob("member_*.zip")):
            self.members.append(PPO.load(str(path), device=device))
        if not self.members:
            raise FileNotFoundError(f"no ensemble members under {ensemble_dir}")
        self._mean_in_dist: Optional[float] = None
        self._std_in_dist: Optional[float] = None

    @torch.no_grad()
    def _value_per_member(self, obs: np.ndarray) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        out = np.empty(len(self.members), dtype=np.float32)
        for i, m in enumerate(self.members):
            features = m.policy.extract_features(obs_t)
            if isinstance(features, tuple):
                _, vf_feat = features
            else:
                vf_feat = features
            latent_vf = m.policy.mlp_extractor.forward_critic(vf_feat)
            v = m.policy.value_net(latent_vf).cpu().numpy().squeeze()
            out[i] = float(v)
        return out

    def calibrate(self, in_dist_observations: np.ndarray):
        """Fit normalization stats on in-distribution observations."""
        stds = np.array([self._value_per_member(o).std() for o in in_dist_observations])
        self._mean_in_dist = float(stds.mean())
        self._std_in_dist = float(stds.std() + 1e-6)

    def raw_std(self, obs: np.ndarray) -> float:
        return float(self._value_per_member(obs).std())

    def score(self, obs: np.ndarray) -> float:
        """Returns OOD score in roughly [0, 1+], higher = more OOD."""
        s = self.raw_std(obs)
        if self._mean_in_dist is None or self._std_in_dist is None:
            return s
        z = (s - self._mean_in_dist) / self._std_in_dist
        return float(1.0 / (1.0 + np.exp(-z)))

    def is_ood(self, obs: np.ndarray, threshold: float = 0.75) -> bool:
        return self.score(obs) > threshold

    def member_values(self, obs: np.ndarray) -> np.ndarray:
        return self._value_per_member(obs)
