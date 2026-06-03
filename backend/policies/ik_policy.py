"""Closed-form inverse kinematics for the 3-DOF arm, used as the demonstrator.

The arm is a yaw joint followed by two pitch joints. The yaw aligns the arm with
the target's bearing; the two pitch joints form a planar two-link reach solved by
the law of cosines. The resulting joint angles are converted to actions in the
range the environment expects, with a per-step limit so the motion stays smooth.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


L1, L2, L3 = 0.25, 0.25, 0.22
ACTION_SCALE = np.array([1.5, 1.0, 1.4], dtype=np.float32)


def solve_ik(target_xyz: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Joint angles placing the end-effector at target_xyz, or None if unreachable."""
    x, y, z = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    q1 = float(np.arctan2(y, x))

    r = float(np.hypot(x, y))
    h = z - L1
    d2 = r * r + h * h
    d = float(np.sqrt(d2))
    if d > (L2 + L3) * 0.999 or d < abs(L2 - L3) + 0.01:
        return None

    elbow = float(np.arccos(np.clip((L2 * L2 + L3 * L3 - d2) / (2 * L2 * L3), -1.0, 1.0)))
    phi = float(np.arctan2(h, r))
    psi = float(np.arccos(np.clip((L2 * L2 + d2 - L3 * L3) / (2 * L2 * d), -1.0, 1.0)))
    q2 = -(phi - psi)
    q3 = -(np.pi - elbow)
    return q1, q2, q3


@dataclass
class IKPolicy:
    max_delta: float = 0.06
    _last_action: Optional[np.ndarray] = None

    def reset(self):
        self._last_action = None

    def predict(self, obs: np.ndarray, deterministic: bool = True):
        target = obs[9:12].astype(np.float64)
        solved = solve_ik(target)
        if solved is None:
            base = self._last_action if self._last_action is not None else np.zeros(3, dtype=np.float32)
        else:
            base = np.clip(np.array(solved, dtype=np.float32) / ACTION_SCALE, -1.0, 1.0)
        if self._last_action is not None:
            delta = np.clip(base - self._last_action, -self.max_delta, self.max_delta)
            base = self._last_action + delta
        self._last_action = base
        return base, None
