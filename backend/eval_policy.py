"""Evaluate the latest trained SAC checkpoint."""
import numpy as np
from stable_baselines3 import SAC
from backend.envs import ReachEnv

env = ReachEnv(seed=0)
m = SAC.load("backend/checkpoints/ppo_reach_020.zip", device="cpu")

for s in range(5):
    obs, _ = env.reset(seed=s)
    init = float(np.linalg.norm(env.ee_xyz - env.target_xyz))
    last_info = None
    for _ in range(200):
        a, _ = m.predict(obs, deterministic=True)
        obs, r, t, tr, info = env.step(a)
        last_info = info
        if tr:
            break
    print(f"s={s} init={init:.3f} final={last_info['dist']:.3f} q={env.joint_q.round(2)}")
