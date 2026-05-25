"""Drive arm with analytic IK controller and report reach error."""
import numpy as np
from backend.envs import ReachEnv
from backend.policies.ik_policy import IKPolicy

env = ReachEnv(seed=0)
pi = IKPolicy()

succ = 0
for s in range(8):
    obs, _ = env.reset(seed=s)
    pi.reset()
    init = float(np.linalg.norm(env.ee_xyz - env.target_xyz))
    last_info = None
    for _ in range(200):
        a, _ = pi.predict(obs)
        obs, r, t, tr, info = env.step(a)
        last_info = info
        if tr:
            break
    print(f"s={s} init={init:.3f} final={last_info['dist']:.3f} success={last_info['success']}")
    if last_info["success"]:
        succ += 1
print(f"\nsuccess rate: {succ}/8")
