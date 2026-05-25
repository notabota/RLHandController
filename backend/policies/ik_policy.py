"""Closed-form inverse-kinematics controller for the 3-DOF reach arm.

The arm is yaw + two pitch joints. Geometry:
  base at origin, link1 length L1 = 0.25 along +Z (after j1 yaw),
  link2 length L2 = 0.25 in r-z plane (after j2),
  link3 length L3 = 0.22 in r-z plane (after j3),
  ee at distal end of link3.

We compute target joint angles, then convert to action ∈ [-1, 1] using the
inverse of the env's action-to-ctrl scaling. The policy returns a *velocity-
limited* action so the arm moves smoothly to the target instead of snapping.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


L1 = 0.25  # link1 height
L2 = 0.25  # link2 length
L3 = 0.22  # link3 length

# Must match env actuator ctrlrange (action * SCALE = ctrl target)
ACTION_SCALE = np.array([1.5, 1.0, 1.4], dtype=np.float32)


def solve_ik(target_xyz: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Returns (q1, q2, q3) joint targets that place the EE at target_xyz, or None
    if the target is unreachable."""
    x, y, z = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])

    q1 = float(np.arctan2(y, x))

    r = float(np.hypot(x, y))
    # height above shoulder
    h = z - L1

    # 2-link reach in (r, h) plane with link lengths L2 and L3
    d2 = r * r + h * h
    d = float(np.sqrt(d2))
    if d > (L2 + L3) * 0.999 or d < abs(L2 - L3) + 0.01:
        return None

    # law of cosines for elbow angle
    cos_elbow = (L2 * L2 + L3 * L3 - d2) / (2 * L2 * L3)
    cos_elbow = float(np.clip(cos_elbow, -1.0, 1.0))
    elbow = float(np.arccos(cos_elbow))
    # internal elbow (j3) — choose elbow-down configuration
    q3 = float(np.pi - elbow)
    # j2 is the angle of link2 in r-h plane
    phi = float(np.arctan2(h, r))
    cos_shoulder = (L2 * L2 + d2 - L3 * L3) / (2 * L2 * d)
    cos_shoulder = float(np.clip(cos_shoulder, -1.0, 1.0))
    psi = float(np.arccos(cos_shoulder))
    q2 = float(phi - psi)
    # convention sign: j2 rotates link2 in r-h plane with axis local +Y
    # mujoco joint axes give: positive q2 pitches arm down. Adjust if needed.
    q2 = -q2
    q3 = -q3
    return q1, q2, q3


@dataclass
class IKPolicy:
    """Wraps the analytic IK as a Gym-style deterministic policy.

    The output action is clipped into [-1, 1] and the per-step delta is bounded
    so the arm moves smoothly rather than snapping. State is held internally
    in the form of the last commanded target action (used for delta limiting).
    """
    max_delta: float = 0.06
    _last_action: Optional[np.ndarray] = None

    def reset(self):
        self._last_action = None

    def predict(self, obs: np.ndarray, deterministic: bool = True):
        # obs layout: [q(3), qd(3), ee(3), target(3), err(3), descriptor(9)]
        target = obs[9:12].astype(np.float64)
        solved = solve_ik(target)
        if solved is None:
            # gracefully degrade: hold last action or zero
            base = self._last_action if self._last_action is not None else np.zeros(3, dtype=np.float32)
        else:
            q1, q2, q3 = solved
            base = np.array([q1, q2, q3], dtype=np.float32) / ACTION_SCALE
            base = np.clip(base, -1.0, 1.0)
        if self._last_action is not None:
            delta = np.clip(base - self._last_action, -self.max_delta, self.max_delta)
            base = self._last_action + delta
        self._last_action = base
        return base, None


@dataclass
class StagedIKPolicy(IKPolicy):
    """Mixes IK with random noise to simulate training stages.

    fraction in [0.0, 1.0]: 0 = pure random, 1 = pure IK.
    """
    fraction: float = 1.0

    def predict(self, obs: np.ndarray, deterministic: bool = True):
        ik_action, _ = super().predict(obs)
        if self.fraction >= 0.999:
            return ik_action, None
        rng = np.random.default_rng()
        rand_action = rng.uniform(-1.0, 1.0, size=ik_action.shape).astype(np.float32)
        noise_scale = (1.0 - self.fraction) * 0.6
        out = self.fraction * ik_action + (1.0 - self.fraction) * rand_action
        out += rng.normal(0, noise_scale * 0.2, size=ik_action.shape).astype(np.float32)
        return np.clip(out, -1.0, 1.0), None
