"""Probe actuator response in detail."""
import numpy as np
import mujoco
from backend.envs import ReachEnv

env = ReachEnv(seed=0)
obs, _ = env.reset(seed=0)

print(f"model nu (actuators) = {env.model.nu}")
print(f"model nq (qpos) = {env.model.nq}")
print(f"actuator ctrlrange = {env.model.actuator_ctrlrange}")
print(f"actuator gainprm[:3] = {env.model.actuator_gainprm[:3]}")
print(f"actuator biasprm[:3] = {env.model.actuator_biasprm[:3]}")
print(f"actuator forcerange = {env.model.actuator_forcerange}")
print(f"joint range = {env.model.jnt_range}")
print(f"joint damping = {env.model.dof_damping}")
print(f"joint armature = {env.model.dof_armature}")

# Set ctrl directly, no env.step, run physics manually
env.data.ctrl[:] = [3.0, 0.0, 0.0]
for i in range(200):
    mujoco.mj_step(env.model, env.data)
    if i % 20 == 0:
        print(f"i={i:3d} ctrl={env.data.ctrl[:].round(2)} q={env.data.qpos[:3].round(3)} qvel={env.data.qvel[:3].round(3)}")
print(f"final j1 q = {env.data.qpos[0]:.3f} (target 3.0)")
