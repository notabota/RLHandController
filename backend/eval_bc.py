"""Verify the BC policy actually reaches."""
import numpy as np
import torch

from backend.envs import ReachEnv
from backend.training.train_bc import BCPolicy

env = ReachEnv(seed=0)
ck = torch.load("backend/checkpoints/bc_policy_final.pt", map_location="cpu", weights_only=True)
model = BCPolicy(ck["obs_dim"], ck["action_dim"])
model.load_state_dict(ck["state_dict"])
model.eval()

succ = 0
for s in range(10):
    obs, _ = env.reset(seed=s)
    last_info = None
    for _ in range(200):
        with torch.no_grad():
            a = model(torch.from_numpy(obs).float().unsqueeze(0)).squeeze(0).numpy()
        obs, r, term, trunc, info = env.step(a)
        last_info = info
        if trunc:
            break
    init_d = float(np.linalg.norm(env.target_xyz))  # bogus but ok
    print(f"s={s} final={last_info['dist']:.3f} success={last_info['success']}")
    if last_info["success"]:
        succ += 1
print(f"\nBC success: {succ}/10")
