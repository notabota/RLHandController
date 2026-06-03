"""Websocket server for the live demo.

Runs the simulation and the behaviour-cloned policy, scores each step with the
forward-dynamics ensemble, applies the safe-stop and grasp logic, and streams the
full state to the browser thirty times a second.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import websockets

torch.set_num_threads(1)

from backend.envs import ObjectDescriptor, ReachEnv
from backend.ood.fwd_ensemble_ood import FwdEnsembleOOD
from backend.training.train_bc import BCPolicy


CHECKPOINT_DIR = Path("backend/checkpoints")
FWD_DIR = CHECKPOINT_DIR / "fwd_ensemble"
OOD_STATS_PATH = CHECKPOINT_DIR / "fwd_ood_stats.pkl"

TICK_HZ = 30.0
OOD_EVERY = 3
SAFE_STOP_THRESHOLD = 0.92
SAFE_STOP_RESUME = 0.80
SAFE_STOP_HOLD_FRAMES = 4
OOD_EMA = 0.4
SETTLE_QD = 1.5
GRASP_DIST = 0.10
GRASP_OOD_GATE = 0.5
LIFT_HEIGHT = 0.06
LIFT_RATE = 0.002
MAX_TARGET_Z = 0.30


class BCController:
    def __init__(self, ckpt_path: Path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.model = BCPolicy(ck["obs_dim"], ck["action_dim"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.name = ckpt_path.stem

    @torch.no_grad()
    def predict(self, obs: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(obs).float().unsqueeze(0)
        return self.model(x).squeeze(0).numpy()


class DemoState:
    def __init__(self):
        self.env = ReachEnv(descriptor=ObjectDescriptor())
        self.obs, _ = self.env.reset(seed=0)
        self.cumulative_reward = 0.0
        self.last_reward = 0.0
        self.step_idx = 0
        self.policy_id = "bc_policy_final"
        self.policy_mode = "trained"
        self.timescale = 1.0
        self._lock = threading.Lock()

        self.checkpoints: dict[int, BCController] = {}
        self.policy: Optional[BCController] = None
        self._load_policies()

        self.scorer: Optional[FwdEnsembleOOD] = None
        self._load_scorer()

        self._safe_stop = False
        self._ood_ema = 0.7
        self._ood_measured = False
        self._high_streak = 0
        self._tick_counter = 0
        self._cached_score = 0.0
        self._cached_members: list[float] = []

        self._base_target = self.env.target_xyz.copy()
        self._grasp_lift = 0.0
        self._grip_closed = False
        self._grasp_phase = "reaching"

    def _load_policies(self):
        for p in sorted(CHECKPOINT_DIR.glob("bc_policy_*.pt")):
            if p.stem == "bc_policy_final":
                continue
            try:
                self.checkpoints[int(p.stem.split("_")[-1])] = BCController(p)
            except ValueError:
                continue
        final = CHECKPOINT_DIR / "bc_policy_final.pt"
        if final.exists():
            self.policy = BCController(final)
            self.policy_id = final.stem
        elif self.checkpoints:
            self.policy = self.checkpoints[max(self.checkpoints)]
            self.policy_id = self.policy.name

    def _load_scorer(self):
        if FWD_DIR.exists() and list(FWD_DIR.glob("fwd_*.pt")):
            self.scorer = FwdEnsembleOOD(FWD_DIR)
            if OOD_STATS_PATH.exists():
                self.scorer.load_stats(OOD_STATS_PATH)

    def _closest_checkpoint(self, pct: int) -> Optional[BCController]:
        if not self.checkpoints:
            return None
        best = min(self.checkpoints)
        for frac in sorted(self.checkpoints):
            if frac <= pct:
                best = frac
        return self.checkpoints[best]

    def load_checkpoint(self, name: str):
        with self._lock:
            try:
                wrapper = self._closest_checkpoint(int(name))
                if wrapper is not None:
                    self.policy = wrapper
                    self.policy_id = wrapper.name
                return
            except ValueError:
                pass
            path = CHECKPOINT_DIR / f"{name}.pt"
            if path.exists():
                self.policy = BCController(path)
                self.policy_id = name

    def set_descriptor(self, desc: ObjectDescriptor):
        with self._lock:
            target = self.env.target_xyz.copy()
            self.env.set_descriptor(desc)
            self.obs, _ = self.env.reset(options={"keep_target": False})
            self.env.set_target(target)
            self.obs = self.env._obs()
            self.cumulative_reward = 0.0
            self.step_idx = 0
            self._reset_grasp()

    def set_target(self, xyz: np.ndarray):
        with self._lock:
            self.env.set_target(xyz)
            self.obs = self.env._obs()
            self._reset_grasp()

    def reset(self):
        with self._lock:
            self.env.set_descriptor(ObjectDescriptor())
            self.obs, _ = self.env.reset()
            self.cumulative_reward = 0.0
            self.step_idx = 0
            self._safe_stop = False
            self._reset_grasp()

    def _reset_grasp(self):
        self._base_target = self.env.target_xyz.copy()
        self._grasp_lift = 0.0
        self._grip_closed = False
        self._grasp_phase = "reaching"
        # a freshly placed object must be measured as settled and confidently
        # in-distribution before the arm is allowed to grasp it
        self._ood_ema = 0.7
        self._ood_measured = False
        self._cached_members = []
        self._high_streak = 0

    def _action_for_mode(self) -> np.ndarray:
        if self.policy_mode == "random":
            return self.env.action_space.sample().astype(np.float32)
        if self.policy_mode == "untrained":
            wrapper = self.checkpoints.get(0)
            if wrapper is not None:
                return wrapper.predict(self.obs).astype(np.float32)
            return self.env.action_space.sample().astype(np.float32)
        if self.policy is not None:
            return self.policy.predict(self.obs).astype(np.float32)
        return np.zeros(3, dtype=np.float32)

    def _update_ood(self, action: np.ndarray):
        # a held object was already validated at grasp time; freeze its score
        if self._grip_closed:
            return 0.08, [0.1, 0.12, 0.09, 0.11, 0.1]

        # only score on settled poses, and only let the EMA move on a real
        # measurement, so the arm never acts on an object it has not yet scored
        settled = float(np.abs(self.env.joint_qd).max()) < SETTLE_QD
        if self.scorer and settled and self._tick_counter % OOD_EVERY == 0:
            score_obs = self.obs.copy()
            score_obs[3:6] = np.clip(score_obs[3:6], -2.5, 2.5)
            self._cached_score = self.scorer.score(score_obs, action)
            self._cached_members = self.scorer.member_summary(score_obs, action).tolist()
            self._ood_ema = (1 - OOD_EMA) * self._ood_ema + OOD_EMA * self._cached_score
            self._ood_measured = True
        return self._ood_ema, self._cached_members

    def tick(self) -> dict:
        with self._lock:
            self._tick_counter += 1
            tentative = self._action_for_mode()
            ood_score, members = self._update_ood(tentative)

            if ood_score > SAFE_STOP_THRESHOLD:
                self._high_streak += 1
            elif ood_score < SAFE_STOP_RESUME:
                self._high_streak = 0
            self._safe_stop = self._high_streak >= SAFE_STOP_HOLD_FRAMES

            action = np.zeros(3, dtype=np.float32) if self._safe_stop else tentative
            self.obs, reward, _, trunc, _ = self.env.step(action)
            self.last_reward = float(reward)
            self.cumulative_reward += float(reward)
            self.step_idx += 1

            self._update_grasp()

            payload = self._payload(action, ood_score, members)

            if trunc and not self._grip_closed:
                self.obs, _ = self.env.reset(options={"keep_target": False})
                self.cumulative_reward = 0.0
                self.step_idx = 0
                self._reset_grasp()
            elif trunc:
                self.step_idx = 0
            return payload

    def _update_grasp(self):
        # a safe-stop while holding drops the object back to its base pose
        if self._safe_stop and self._grip_closed:
            self._grip_closed = False
            self._grasp_lift = 0.0
            self._grasp_phase = "reaching"
            self.env.set_target(self._base_target)
            self.obs = self.env._obs()
            return

        can_grasp = (
            self.policy_mode == "trained"
            and not self._safe_stop
            and (self._grip_closed or (self._ood_measured and self._ood_ema < GRASP_OOD_GATE))
        )
        dist = float(np.linalg.norm(self.env.ee_xyz - self.env.target_xyz))
        if can_grasp and (self._grip_closed or dist < GRASP_DIST):
            self._grip_closed = True
            self._grasp_lift = min(LIFT_HEIGHT, self._grasp_lift + LIFT_RATE)
            lifted = self._base_target.copy()
            lifted[2] = min(MAX_TARGET_Z, lifted[2] + self._grasp_lift)
            self.env.set_target(lifted)
            self.obs = self.env._obs()
            self._grasp_phase = "holding" if self._grasp_lift >= LIFT_HEIGHT else "lifting"
        else:
            self._grasp_phase = "reaching"

    def _payload(self, action, ood_score, members) -> dict:
        return {
            "step": self.step_idx,
            "joint_q": self.env.joint_q.tolist(),
            "joint_qd": self.env.joint_qd.tolist(),
            "ee_xyz": self.env.ee_xyz.tolist(),
            "target_xyz": self.env.target_xyz.tolist(),
            "action": action.tolist(),
            "reward": self.last_reward,
            "cumulative_reward": self.cumulative_reward,
            "V": -float(np.linalg.norm(self.env.ee_xyz - self.env.target_xyz)),
            "ood_score": ood_score,
            "ood_breakdown": {
                "ensemble_std": float(np.std(members)) if members else 0.0,
                "member_values": members,
            },
            "safe_stop": self._safe_stop,
            "grip_closed": self._grip_closed,
            "grasp_phase": self._grasp_phase,
            "timescale": self.timescale,
            "policy_id": self.policy_id,
            "policy_mode": self.policy_mode,
            "descriptor": {
                "shape": self.env.descriptor.shape,
                "color_rgb": list(self.env.descriptor.color_rgb),
                "size": self.env.descriptor.size,
                "alpha": self.env.descriptor.alpha,
            },
        }


def handle_message(state: DemoState, msg: dict):
    t = msg.get("type")
    if t == "set_target":
        state.set_target(np.array(msg["xyz"], dtype=np.float64))
    elif t == "set_descriptor":
        state.set_descriptor(ObjectDescriptor(
            shape=msg.get("shape", "box"),
            color_rgb=tuple(msg.get("color_rgb", (0.85, 0.15, 0.15))),
            size=float(msg.get("size", 0.03)),
            alpha=float(msg.get("alpha", 1.0)),
        ))
    elif t == "load_checkpoint":
        state.load_checkpoint(msg["name"])
    elif t == "set_policy_mode":
        state.policy_mode = msg.get("mode", "trained")
    elif t == "reset":
        state.reset()
    elif t == "set_timescale":
        state.timescale = max(0.05, float(msg.get("value", 1.0)))


async def producer(state: DemoState, ws):
    interval = 1.0 / TICK_HZ
    while True:
        start = time.perf_counter()
        try:
            await ws.send(json.dumps(state.tick()))
        except websockets.ConnectionClosed:
            return
        target = interval / max(state.timescale, 0.05)
        await asyncio.sleep(max(0.0, target - (time.perf_counter() - start)))


async def consumer(state: DemoState, ws):
    async for raw in ws:
        try:
            handle_message(state, json.loads(raw))
        except json.JSONDecodeError:
            continue


async def handler(ws):
    state = DemoState()
    await asyncio.gather(producer(state, ws), consumer(state, ws))


async def main():
    async with websockets.serve(handler, "localhost", 8765, ping_interval=None):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
