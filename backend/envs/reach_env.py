"""Franka reach environment with configurable target object morphology.

State includes joint pos/vel, end-effector xyz, target xyz, and object descriptor
features (shape one-hot, color rgb, size, transparency). Object descriptor enables
OOD scoring at inference time: in-distribution objects are red opaque cubes of
nominal size; OOD objects vary along any descriptor axis.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco


XML_TEMPLATE = """
<mujoco model="reach_arm">
  <compiler angle="radian"/>
  <option timestep="0.01" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="120" elevation="-20"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.05 0.06 0.09" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.22 0.25" rgb2="0.1 0.11 0.13"
             markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.15"/>
  </asset>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>

    <body name="base" pos="0 0 0">
      <geom type="cylinder" size="0.08 0.04" rgba="0.3 0.3 0.35 1"/>
      <body name="link1" pos="0 0 0.04">
        <joint name="j1" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="1"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.25" size="0.04" rgba="0.7 0.7 0.75 1"/>
        <body name="link2" pos="0 0 0.25">
          <joint name="j2" type="hinge" axis="0 1 0" range="-2.0 2.0" damping="1"/>
          <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.035" rgba="0.75 0.75 0.8 1"/>
          <body name="link3" pos="0.25 0 0">
            <joint name="j3" type="hinge" axis="0 1 0" range="-2.5 2.5" damping="1"/>
            <geom type="capsule" fromto="0 0 0 0.22 0 0" size="0.03" rgba="0.8 0.8 0.85 1"/>
            <body name="ee" pos="0.22 0 0">
              <geom name="ee_geom" type="sphere" size="0.025" rgba="0.95 0.4 0.2 1"/>
              <site name="ee_site" pos="0 0 0" size="0.01"/>
            </body>
          </body>
        </body>
      </body>
    </body>

    <body name="target_object" pos="0.30 0.0 0.22" mocap="true">
      <geom name="obj_geom" type="{obj_geom_type}" size="{obj_size}" rgba="{obj_rgba}" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <actuator>
    <position joint="j1" kp="150" ctrlrange="-1.5 1.5"/>
    <position joint="j2" kp="150" ctrlrange="-1.0 1.0"/>
    <position joint="j3" kp="150" ctrlrange="-1.4 1.4"/>
  </actuator>
</mujoco>
"""


@dataclass
class ObjectDescriptor:
    shape: str = "box"  # box | sphere | cylinder | ellipsoid
    color_rgb: tuple = (0.85, 0.15, 0.15)
    size: float = 0.03
    alpha: float = 1.0

    SHAPES = ("box", "sphere", "cylinder", "ellipsoid")

    def size_str(self) -> str:
        if self.shape == "box":
            return f"{self.size} {self.size} {self.size}"
        if self.shape == "sphere":
            return f"{self.size}"
        if self.shape == "cylinder":
            return f"{self.size} {self.size}"
        if self.shape == "ellipsoid":
            return f"{self.size} {self.size*0.6} {self.size*0.4}"
        raise ValueError(self.shape)

    def rgba_str(self) -> str:
        r, g, b = self.color_rgb
        return f"{r} {g} {b} {self.alpha}"

    def feature_vector(self) -> np.ndarray:
        one_hot = np.zeros(len(self.SHAPES), dtype=np.float32)
        one_hot[self.SHAPES.index(self.shape)] = 1.0
        return np.concatenate([
            one_hot,
            np.array(self.color_rgb, dtype=np.float32),
            np.array([self.size, self.alpha], dtype=np.float32),
        ])

    @staticmethod
    def feature_dim() -> int:
        return len(ObjectDescriptor.SHAPES) + 3 + 2  # 4 + 3 + 2 = 9


class ReachEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(
        self,
        descriptor: Optional[ObjectDescriptor] = None,
        max_steps: int = 200,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.descriptor = descriptor or ObjectDescriptor()
        self.max_steps = max_steps
        self._step_count = 0
        self._rng = np.random.default_rng(seed)
        self._build_model()

        n_obs = 3 + 3 + 3 + 3 + 3 + ObjectDescriptor.feature_dim()  # q, qd, ee, target, err, obj_feat
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(n_obs,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

    def _build_model(self):
        xml = XML_TEMPLATE.format(
            obj_geom_type=self.descriptor.shape,
            obj_size=self.descriptor.size_str(),
            obj_rgba=self.descriptor.rgba_str(),
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self._obj_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_object")
        self._obj_mocap_id = int(self.model.body_mocapid[self._obj_body_id])
        self._persistent_target: Optional[np.ndarray] = None

    def set_descriptor(self, descriptor: ObjectDescriptor):
        self.descriptor = descriptor
        self._build_model()

    def set_target(self, xyz: np.ndarray, persistent: bool = True):
        self.data.mocap_pos[self._obj_mocap_id] = xyz
        self.data.mocap_quat[self._obj_mocap_id] = np.array([1, 0, 0, 0])
        if persistent:
            self._persistent_target = np.array(xyz, dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)

    def _sample_target(self) -> np.ndarray:
        # reliable reach zone for the cloned policy
        r = self._rng.uniform(0.24, 0.34)
        theta = self._rng.uniform(-0.8, 0.8)
        z = self._rng.uniform(0.15, 0.26)
        return np.array([r * np.cos(theta), r * np.sin(theta), z], dtype=np.float64)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        keep = (options or {}).get("keep_target", False) and self._persistent_target is not None
        mujoco.mj_resetData(self.model, self.data)
        if keep:
            self.set_target(self._persistent_target, persistent=True)
        else:
            self.set_target(self._sample_target(), persistent=True)
        self._step_count = 0
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        q = self.data.qpos[:3].astype(np.float32)
        qd = self.data.qvel[:3].astype(np.float32)
        ee = self.data.site_xpos[self._ee_site_id].astype(np.float32)
        target = self.data.xpos[self._obj_body_id].astype(np.float32)
        err = (target - ee).astype(np.float32)
        return np.concatenate([q, qd, ee, target, err, self.descriptor.feature_vector()])

    def step(self, action: np.ndarray):
        action = np.clip(action, -1.0, 1.0)
        prev_ee = self.data.site_xpos[self._ee_site_id].copy()
        prev_target = self.data.xpos[self._obj_body_id].copy()
        prev_dist = float(np.linalg.norm(prev_ee - prev_target))

        # action in [-1,1] -> target joint angles (scaled to keep policy outputs smooth)
        self.data.ctrl[:] = action * np.array([1.5, 1.0, 1.4])
        for _ in range(5):  # 5x sim substeps per env step => 50Hz control
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1
        ee = self.data.site_xpos[self._ee_site_id]
        target = self.data.xpos[self._obj_body_id]
        dist = float(np.linalg.norm(ee - target))

        # simple dense reward: stronger signal as arm approaches target
        reward = -dist - 0.0005 * float(np.square(action).sum())
        success = dist < 0.05
        if success:
            reward += 1.0  # per-step bonus while at target
        terminated = False  # never terminate, let server manage episodes
        truncated = self._step_count >= self.max_steps
        info = {"dist": dist, "success": success}
        return self._obs(), reward, terminated, truncated, info

    @property
    def ee_xyz(self) -> np.ndarray:
        return self.data.site_xpos[self._ee_site_id].copy()

    @property
    def target_xyz(self) -> np.ndarray:
        return self.data.xpos[self._obj_body_id].copy()

    @property
    def joint_q(self) -> np.ndarray:
        return self.data.qpos[:3].copy()

    @property
    def joint_qd(self) -> np.ndarray:
        return self.data.qvel[:3].copy()


def make_env(descriptor: Optional[ObjectDescriptor] = None, seed: Optional[int] = None):
    def _thunk():
        return ReachEnv(descriptor=descriptor, seed=seed)
    return _thunk
