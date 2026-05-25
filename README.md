# Robotic Arm Control 3D — MDP + RL + OOD Live Demo

3-DOF MuJoCo arm trained with PPO. Live demo streams state to a React + Three.js
frontend with MDP HUD overlays. The signature contribution is **epistemic OOD
detection** via a deep PPO value-head ensemble: when an unfamiliar object is
placed in front of the arm, ensemble disagreement spikes and the arm performs a
safe stop.

## Layout

```
group_project/
  backend/
    envs/reach_env.py            MuJoCo 3-DOF reach with object descriptor
    training/train_ppo.py        base PPO + staged checkpoints
    training/train_ensemble.py   5x ensemble members (different seeds)
    training/live_train.py       continue training segment
    ood/ensemble_ood.py          epistemic OOD scorer
    ood/calibrate.py             fit in-dist normalization stats
    server/demo_server.py        60 Hz websocket bridge
    checkpoints/                 saved policies + ensemble
  frontend/
    src/scene/                   R3F arm, target, floor shader
    src/hud/                     state, action, reward, OOD, Bellman, controls
    src/net/                     websocket client
    src/state/                   zustand store
```

## Setup

Backend (Python 3.11 venv already provisioned under `.venv/`):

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

## Training pipeline

```powershell
$env:PYTHONPATH = (Get-Location).Path
python backend\training\train_ppo.py --timesteps 400000
python backend\training\train_ensemble.py --ensemble-size 5 --timesteps 200000
python backend\ood\calibrate.py
```

Total wall time on the target laptop (i5-11400H, 8 envs): ~30 min PPO + ~50 min
ensemble. Run overnight.

## Live demo

Two terminals:

```powershell
# terminal 1 — backend
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = (Get-Location).Path
python backend\server\demo_server.py

# terminal 2 — frontend
cd frontend
npm run dev
```

Open http://localhost:5173. Page auto-reconnects to the websocket.

Note: if the 3D canvas goes black after many page reloads, the browser has
exhausted its WebGL context budget. Close the tab and open a fresh one rather
than reloading repeatedly.

## Stage flow (2:45)

| Time | Beat | What audience sees |
|------|------|---------------------|
| 0:00 | MDP primer | HUD lights up, S/A/R/V panels stream live |
| 0:30 | Live training | scrubber 70% → 100%, reward climbs |
| 1:30 | OOD reveal | switch object preset, halo + floor red, safe stop |
| 2:15 | Interactive | pick another OOD object, slow-mo finale |

## Notes on choices

- 3-DOF custom arm beats Franka URDF for this rig (RTX 3050 4GB): trains in
  minutes, renders trivially, and reads cleanly on stage.
- Deep ensemble (n=5) on value heads is the simplest credible epistemic signal.
  No extra network to train beyond PPO itself.
- Safe stop is triggered server-side at `ood_score > 0.78` and surfaced both as
  a banner and as zero-torque actions.
