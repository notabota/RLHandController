"""Probe forward-ensemble raw scores under in-dist vs OOD object descriptors."""
import numpy as np
import torch
from backend.envs import ObjectDescriptor, ReachEnv
from backend.ood.fwd_ensemble_ood import FwdEnsembleOOD
from backend.training.train_bc import BCPolicy

bc = torch.load("backend/checkpoints/bc_policy_final.pt", map_location="cpu", weights_only=True)
policy = BCPolicy(bc["obs_dim"], bc["action_dim"])
policy.load_state_dict(bc["state_dict"])
policy.eval()

scorer = FwdEnsembleOOD("backend/checkpoints/fwd_ensemble")
scorer.load_stats("backend/checkpoints/fwd_ood_stats.pkl")
print(f"calibration: mean={scorer._mean_in_dist:.5f} std={scorer._std_in_dist:.5f}")

for label, desc in [
    ("in-dist (red cube)", ObjectDescriptor()),
    ("color shift", ObjectDescriptor(color_rgb=(0.1, 0.85, 0.2))),
    ("sphere", ObjectDescriptor(shape="sphere")),
    ("tiny", ObjectDescriptor(size=0.008)),
    ("transparent", ObjectDescriptor(alpha=0.3)),
]:
    env = ReachEnv(descriptor=desc, seed=0)
    obs, _ = env.reset(seed=0)
    raws = []
    scores = []
    for _ in range(50):
        with torch.no_grad():
            a = policy(torch.from_numpy(obs).float().unsqueeze(0)).squeeze(0).numpy()
        raws.append(scorer.raw_score(obs, a))
        scores.append(scorer.score(obs, a))
        obs, r, t, tr, info = env.step(a)
        if tr:
            break
    print(f"{label:25s} raw mean={np.mean(raws):.5f} score mean={np.mean(scores):.4f}")
