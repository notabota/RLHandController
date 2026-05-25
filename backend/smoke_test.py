"""Quick smoke test of env + ensemble loader stubs."""
import numpy as np
from backend.envs import ReachEnv, ObjectDescriptor

env = ReachEnv()
obs, _ = env.reset(seed=0)
print("obs shape:", obs.shape, "action space:", env.action_space.shape)
total = 0.0
for i in range(50):
    a = env.action_space.sample()
    obs, r, term, trunc, info = env.step(a)
    total += r
    if term or trunc:
        obs, _ = env.reset()
print(f"50 random steps OK, sum_reward={total:.3f}")

env2 = ReachEnv(descriptor=ObjectDescriptor(shape="sphere", color_rgb=(0.1, 0.8, 0.2), size=0.05, alpha=0.6))
obs2, _ = env2.reset(seed=1)
print("OOD env obs shape:", obs2.shape, "desc features:", env2.descriptor.feature_vector())
