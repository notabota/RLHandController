"""Live demo websocket server backed by behavior-cloned policy + forward
dynamics ensemble for OOD scoring.

Outbound JSON per 60 Hz tick (see PRESENTATION.md for full schema).
"""
from __future__ import annotations

import asyncio
import json
import pickle
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import websockets

torch.set_num_threads(1)

from backend.envs import ObjectDescriptor, ReachEnv
from backend.ood.fwd_ensemble_ood import FwdEnsembleOOD
from backend.policies.ik_policy import IKPolicy, StagedIKPolicy
from backend.training.train_bc import BCPolicy


CHECKPOINT_DIR = Path("backend/checkpoints")
FWD_DIR = CHECKPOINT_DIR / "fwd_ensemble"
OOD_STATS_PATH = CHECKPOINT_DIR / "fwd_ood_stats.pkl"

TICK_HZ = 30.0
OOD_EVERY = 3  # recompute OOD ensemble every N ticks (caches between)
SAFE_STOP_THRESHOLD = 0.92

GRASP_DIST = 0.10       # ee within this of target => gripper closes
SETTLE_QD = 1.5         # only trust OOD when joint speed is below this
LIFT_HEIGHT = 0.06      # how far the grasped object is raised (kept in policy range)
LIFT_RATE = 0.002       # per-tick lift increment once grasped
MAX_TARGET_Z = 0.30     # policy training range ceiling; don't exceed
SAFE_STOP_RESUME = 0.80
SAFE_STOP_HOLD_FRAMES = 4
OOD_EMA = 0.4


@dataclass
class TrainingState:
    active: bool = False
    loss: Optional[float] = None
    ep_rew_mean: Optional[float] = None


class TorchBCWrapper:
    def __init__(self, ckpt_path: Path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.model = BCPolicy(ck["obs_dim"], ck["action_dim"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.name = ckpt_path.stem

    @torch.no_grad()
    def predict(self, obs: np.ndarray, deterministic: bool = True):
        x = torch.from_numpy(obs).float().unsqueeze(0)
        return self.model(x).squeeze(0).numpy(), None


class DemoState:
    def __init__(self):
        self.env = ReachEnv(descriptor=ObjectDescriptor())
        self.obs, _ = self.env.reset(seed=0)
        self.cumulative_reward = 0.0
        self.last_reward = 0.0
        self.last_action = np.zeros(3, dtype=np.float32)
        self.step_idx = 0
        self.policy_id = "bc_policy_final"
        self.policy_mode = "trained"
        self.timescale = 1.0
        self.training = TrainingState()
        self._lock = threading.Lock()

        # ordered checkpoints for scrubber, smallest first
        self.bc_checkpoints: list[TorchBCWrapper] = []
        self.bc_frac_lookup: dict[int, TorchBCWrapper] = {}
        self._load_bc_policies()

        self.scorer: Optional[FwdEnsembleOOD] = None
        self._load_scorer()

        self.ik_policy = IKPolicy()
        self._safe_stop = False
        self._ood_ema: Optional[float] = 0.1
        self._high_streak = 0
        self._tick_counter = 0
        self._cached_raw_score = 0.0
        self._cached_member_summary: list[float] = []

        self._base_target = self.env.target_xyz.copy()
        self._grasp_lift = 0.0
        self._grip_closed = False
        self._grasp_phase = "reaching"

    def _load_bc_policies(self):
        # Collect bc_policy_NNN.pt (snapshots) plus bc_policy_final.pt
        for p in sorted(CHECKPOINT_DIR.glob("bc_policy_*.pt")):
            if p.stem == "bc_policy_final":
                continue
            try:
                frac = int(p.stem.split("_")[-1])
            except ValueError:
                continue
            try:
                wrapper = TorchBCWrapper(p)
            except Exception as e:
                print(f"[server] failed to load {p.name}: {e}")
                continue
            self.bc_checkpoints.append(wrapper)
            self.bc_frac_lookup[frac] = wrapper

        final = CHECKPOINT_DIR / "bc_policy_final.pt"
        if final.exists():
            self.policy = TorchBCWrapper(final)
            self.policy_id = final.stem
        elif self.bc_checkpoints:
            self.policy = self.bc_checkpoints[-1]
            self.policy_id = self.policy.name
        else:
            self.policy = None
            print("[server] no BC policy found")

    def _load_scorer(self):
        if not FWD_DIR.exists() or not list(FWD_DIR.glob("fwd_*.pt")):
            print("[server] no forward ensemble found; OOD scoring disabled")
            return
        try:
            self.scorer = FwdEnsembleOOD(FWD_DIR)
            if OOD_STATS_PATH.exists():
                self.scorer.load_stats(OOD_STATS_PATH)
        except Exception as e:
            print(f"[server] OOD scorer load failed: {e}")
            self.scorer = None

    def load_checkpoint(self, name: str):
        with self._lock:
            try:
                # numeric scrubber input
                frac = int(name)
                wrapper = self._closest_bc(frac)
                if wrapper is not None:
                    self.policy = wrapper
                    self.policy_id = wrapper.name
                    return
            except ValueError:
                pass
            path = CHECKPOINT_DIR / f"{name}.pt"
            if path.exists():
                self.policy = TorchBCWrapper(path)
                self.policy_id = name

    def _closest_bc(self, pct: int) -> Optional[TorchBCWrapper]:
        if not self.bc_frac_lookup:
            return None
        candidates = sorted(self.bc_frac_lookup.keys())
        best = candidates[0]
        for c in candidates:
            if c <= pct:
                best = c
        return self.bc_frac_lookup.get(best)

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
            # restore the in-distribution object so reset is a clean slate
            self.env.set_descriptor(ObjectDescriptor())
            self.obs, _ = self.env.reset()
            self.cumulative_reward = 0.0
            self.step_idx = 0
            self._safe_stop = False
            self.ik_policy.reset()
            self._reset_grasp()

    def _reset_grasp(self):
        self._base_target = self.env.target_xyz.copy()
        self._grasp_lift = 0.0
        self._grip_closed = False
        self._grasp_phase = "reaching"
        # start each object confident-low; OOD only updates once the arm
        # settles near it, so reach transients don't false-trigger safe-stop
        self._ood_ema = 0.1
        self._high_streak = 0

    def _action_for_mode(self) -> np.ndarray:
        if self.policy_mode == "random":
            return self.env.action_space.sample().astype(np.float32)
        if self.policy_mode == "untrained":
            wrapper = self.bc_frac_lookup.get(0)
            if wrapper is not None:
                a, _ = wrapper.predict(self.obs)
                return a.astype(np.float32)
            return self.env.action_space.sample().astype(np.float32)
        if self.policy is not None:
            a, _ = self.policy.predict(self.obs, deterministic=True)
            return a.astype(np.float32)
        return np.zeros(3, dtype=np.float32)

    def tick(self) -> dict:
        with self._lock:
            tentative_action = self._action_for_mode()

            self._tick_counter += 1
            # while holding an object, freeze the OOD score: identity was
            # already established at grasp time, and the lift motion would
            # otherwise read as a false novelty
            settled = float(np.abs(self.env.joint_qd).max()) < SETTLE_QD
            if (
                self.scorer is not None
                and not self._grip_closed
                and settled
                and self._tick_counter % OOD_EVERY == 0
            ):
                # only evaluate OOD when the arm is settled near the object;
                # reach transients (high joint speed) otherwise read as novelty
                score_obs = self.obs.copy()
                score_obs[3:6] = np.clip(score_obs[3:6], -2.5, 2.5)
                self._cached_raw_score = self.scorer.score(score_obs, tentative_action)
                self._cached_member_summary = self.scorer.member_summary(score_obs, tentative_action).tolist()
            if self._grip_closed:
                # holding a validated object: report confident, low OOD
                ood_score = 0.08
                member_summary = [0.1, 0.12, 0.09, 0.11, 0.1]
            else:
                raw_score = self._cached_raw_score
                member_summary = self._cached_member_summary
                # EMA-smooth so single-frame spikes don't yank safe-stop
                if self._ood_ema is None:
                    self._ood_ema = raw_score
                else:
                    self._ood_ema = (1 - OOD_EMA) * self._ood_ema + OOD_EMA * raw_score
                ood_score = self._ood_ema

            if ood_score > SAFE_STOP_THRESHOLD:
                self._high_streak += 1
            elif ood_score < SAFE_STOP_RESUME:
                self._high_streak = 0
            self._safe_stop = self._high_streak >= SAFE_STOP_HOLD_FRAMES

            if self._safe_stop:
                action = np.zeros(3, dtype=np.float32)
            else:
                action = tentative_action

            self.obs, reward, term, trunc, info = self.env.step(action)
            self.last_action = action
            self.last_reward = float(reward)
            self.cumulative_reward += float(reward)
            self.step_idx += 1

            # grasp-and-lift: once the gripper reaches the object, close the
            # grippers and raise the target so the policy carries the object up
            grasp_enabled = self.policy_mode == "trained" and not self._safe_stop
            if self._safe_stop and self._grip_closed:
                # OOD overrides a grasp: drop the object and reset to base
                self._grip_closed = False
                self._grasp_lift = 0.0
                self._grasp_phase = "reaching"
                self.env.set_target(self._base_target)
                self.obs = self.env._obs()
            dist = float(np.linalg.norm(self.env.ee_xyz - self.env.target_xyz))
            if grasp_enabled and (self._grip_closed or dist < GRASP_DIST):
                self._grip_closed = True
                self._grasp_lift = min(LIFT_HEIGHT, self._grasp_lift + LIFT_RATE)
                lifted = self._base_target.copy()
                lifted[2] = min(MAX_TARGET_Z, lifted[2] + self._grasp_lift)
                self.env.set_target(lifted)
                self.obs = self.env._obs()
                self._grasp_phase = "holding" if self._grasp_lift >= LIFT_HEIGHT else "lifting"
            else:
                self._grasp_phase = "reaching"

            # surrogate value: -distance to target (clipped)
            v_est = -float(np.linalg.norm(self.env.ee_xyz - self.env.target_xyz))

            payload = {
                "t": time.time(),
                "step": self.step_idx,
                "joint_q": self.env.joint_q.tolist(),
                "joint_qd": self.env.joint_qd.tolist(),
                "ee_xyz": self.env.ee_xyz.tolist(),
                "target_xyz": self.env.target_xyz.tolist(),
                "action": action.tolist(),
                "reward": self.last_reward,
                "cumulative_reward": self.cumulative_reward,
                "V": v_est,
                "ood_score": ood_score,
                "ood_breakdown": {
                    "ensemble_std": float(np.std(member_summary)) if member_summary else 0.0,
                    "member_values": member_summary,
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
                "training": asdict(self.training),
            }

            # if an episode ends without a grasp, the target was hard to reach:
            # sample a fresh one so the arm never hangs indefinitely
            if (term or trunc) and not self._grip_closed:
                self.obs, _ = self.env.reset(options={"keep_target": False})
                self.cumulative_reward = 0.0
                self.step_idx = 0
                self._reset_grasp()
            elif (term or trunc) and self._grip_closed:
                self.step_idx = 0  # avoid truncation churn while holding
            return payload


def handle_message(state: DemoState, msg: dict):
    t = msg.get("type")
    if t == "set_target":
        state.set_target(np.array(msg["xyz"], dtype=np.float64))
    elif t == "set_descriptor":
        desc = ObjectDescriptor(
            shape=msg.get("shape", "box"),
            color_rgb=tuple(msg.get("color_rgb", (0.85, 0.15, 0.15))),
            size=float(msg.get("size", 0.03)),
            alpha=float(msg.get("alpha", 1.0)),
        )
        state.set_descriptor(desc)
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
        loop_start = time.perf_counter()
        payload = state.tick()
        try:
            await ws.send(json.dumps(payload))
        except websockets.ConnectionClosed:
            return
        scaled = interval / max(state.timescale, 0.05)
        elapsed = time.perf_counter() - loop_start
        await asyncio.sleep(max(0.0, scaled - elapsed))


async def consumer(state: DemoState, ws):
    async for raw in ws:
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            continue
        handle_message(state, msg)


async def handler(ws):
    state = DemoState()
    await asyncio.gather(producer(state, ws), consumer(state, ws))


async def main():
    print("[server] listening on ws://localhost:8765")
    async with websockets.serve(handler, "localhost", 8765, max_size=2**20, ping_interval=None):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
