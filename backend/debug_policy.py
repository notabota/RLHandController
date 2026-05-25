"""Inspect what the 20% checkpoint actually outputs."""
import numpy as np
from stable_baselines3 import SAC
from backend.envs import ReachEnv

env = ReachEnv(seed=0)
m = SAC.load("backend/checkpoints/ppo_reach_020.zip", device="cpu")
obs, _ = env.reset(seed=0)
print(f"init target={env.target_xyz.round(3)} ee={env.ee_xyz.round(3)}")
for step in range(0, 200, 20):
    a, _ = m.predict(obs, deterministic=True)
    a_stoch, _ = m.predict(obs, deterministic=False)
    print(f"step={step} det_action={a.round(3)} stoch_action={a_stoch.round(3)} q={env.joint_q.round(2)} dist={np.linalg.norm(env.ee_xyz-env.target_xyz):.3f}")
    for _ in range(20):
        a, _ = m.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        if trunc: break
    if trunc: break
print(f"final dist {info['dist']:.3f}")
