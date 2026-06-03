# Robotic Arm Control 3D: MDP, Behaviour Cloning, and Epistemic OOD Detection

A 3-DOF MuJoCo arm runs an inverse-kinematics-cloned reach-grasp-lift policy
inside a live React + Three.js demonstration. A five-member forward-dynamics
ensemble produces a calibrated epistemic out-of-distribution score; when an
unfamiliar object is placed in front of the arm, ensemble disagreement crosses
a threshold and the system triggers a safe-stop that releases any held object
and freezes the arm.

## Layout

```
group_project/
  backend/
    envs/reach_env.py             MuJoCo 3-DOF reach env with object descriptor
    policies/ik_policy.py         analytic IK oracle (demonstrator)
    training/bc_dataset.py        IK rollouts to (s, a, s') dataset
    training/train_bc.py          BC MLP policy + staged snapshots
    training/train_fwd_ensemble.py 5x forward-dynamics ensemble
    training/train_ppo.py         PPO baseline (untrained checkpoint only)
    training/train_sac.py         SAC baseline (alternative experiment)
    ood/fwd_ensemble_ood.py       forward-dynamics ensemble OOD scorer
    ood/calibrate_fwd.py          fit calibration stats on BC rollouts
    server/demo_server.py         30 Hz websocket bridge
    checkpoints/                  saved BC snapshots + fwd ensemble + stats
  frontend/
    src/scene/                    R3F arm, target object, floor shader
    src/hud/                      state, action, reward, OOD, Bellman, grasp
    src/net/                      websocket client
    src/state/                    zustand store
```

## Setup

Backend (Python 3.11 venv under `.venv/`):

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = (Get-Location).Path
python backend\smoke_test.py
```

Frontend:

```powershell
cd frontend
npm install
npm run dev
```

## Offline training pipeline

```powershell
$env:PYTHONPATH = (Get-Location).Path
python backend\training\bc_dataset.py
python backend\training\train_bc.py --epochs 30
python backend\training\train_fwd_ensemble.py --epochs 20
python backend\ood\calibrate_fwd.py
```

Total wall time on the target laptop (i5-11400H, no GPU needed): roughly
60-90 seconds end to end. The result is a behaviour-cloned policy whose loss
converges to about 5e-5 MSE, five forward-dynamics models, and a calibration
file used to map raw ensemble disagreement into a [0, 1] score.

## Live demo

Two terminals:

```powershell
# terminal 1: backend
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = (Get-Location).Path
python backend\server\demo_server.py

# terminal 2: frontend
cd frontend
npm run dev
```

Open http://localhost:5174. The page auto-reconnects to the websocket.

Note: if the 3D canvas goes black after repeated page reloads, the browser has
exhausted its WebGL context budget. Close the tab and open a fresh one rather
than reloading.

## Stage flow (2:45)

| Time | Beat | What the audience sees |
|------|------|------------------------|
| 0:00 | MDP primer | HUD comes alive, state / action / reward / Bellman panels stream |
| 0:30 | Policy progression | Scrubber 0% to 100%, cumulative reward climbs across staged BC snapshots |
| 1:30 | Grasp and lift | Trained policy reaches the red cube, gripper closes, cube lifts, OBJECT SECURED |
| 2:00 | OOD reveal | Switch object to sphere or green: safe-stop banner, gripper red, cube released |
| 2:30 | Interactive | Audience picks an object, slow-mo finale |

## Design notes

The runtime policy is a behaviour-cloned MLP trained on rollouts from an
analytic inverse-kinematics oracle. PPO and SAC were investigated during
development; they remain in the codebase as baselines (PPO's 0% snapshot
backs the "untrained" mode), but neither converged within the project's
compute budget on a laptop. BC produces a deterministic, reproducible
controller that converges in seconds and presents cleanly, which is the
operating condition for a live demonstration.

The OOD signal is the per-feature standard deviation across the predictions
of five forward-dynamics MLPs trained on the same demonstration data. It is
computed only when the arm is settled (max joint speed below 1.5 rad/s) and
the held-object override forces it to a confident low while gripping. The
safe-stop uses EMA smoothing, hysteresis between an activation threshold of
0.92 and a release threshold of 0.80, and a minimum hold of four ticks.

The custom 3-DOF arm was chosen over a Franka URDF for laptop-class hardware:
it trains in under a minute, renders trivially, and reads cleanly on stage.
