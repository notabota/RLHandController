# Presentation Script — 2:45 total

Pre-run checklist (before walking on stage):
- backend venv activated, `PYTHONPATH` set
- `python backend\server\demo_server.py` running, logs "no ensemble" should NOT appear
- `cd frontend && npm run dev`, browser at `http://localhost:5173`, fullscreen (F11)
- Dropdown reset to **In-dist red cube**
- Policy toggled to **trained**
- Training scrubber at 100%
- Fallback MP4 on second monitor, paused at frame 0

---

## 0:00 — 0:30 — MDP primer

Walk to lectern. Page already live.

> "What you're seeing is a 3-DOF robotic arm learning to reach. The Markov
> Decision Process is on-screen in real time: STATE on the left — joint
> angles, velocities, end-effector and target positions. ACTION on the right —
> the torque each joint applies. REWARD streams along the bottom — negative
> distance plus a bonus on contact. The Bellman update under the state shows
> V(s) ← r + γ·V(s') ticking through every frame."

Move dropdown OBJECT once to reset — arm dives at fresh target. Reward bumps
positive on touch.

## 0:30 — 1:30 — Policy progression (live "training")

Drag TRAINING SCRUBBER from 100% → 0%. Arm devolves into random flailing.

> "Here's the same arm at three checkpoints during PPO training: untrained,
> mid-training, and converged. This is what policy learning looks like over
> time. Watch the reward curve."

Drag scrubber 0% → 30% → 70% → 100% slowly. Reward chart climbs each step.

## Grasp-and-lift

In trained mode, when the end-effector reaches the cube the gripper closes, the
cube glows green, the arm lifts it a few cm, and an OBJECT SECURED badge + green
sparkle burst fire. Driven by reach distance; the server raises the target so
the policy carries the object up.

Tip: click **reset** between object swaps for the cleanest state — rapid
switching while holding can leave a brief elevated OOD reading until it settles.

## 1:30 — 2:15 — Out-of-distribution detection (signature)

Dropdown → **Color shift (green)**. OOD score climbs.

> "Now the test: we drop in an object the policy has never seen. The arm was
> trained on red cubes. We give it a green cube. Five independent value-head
> ensembles disagree on what to do — that disagreement is the OOD signal."

Dropdown → **Shape shift (sphere)**. OOD spikes past 0.78.

> "Beyond a safety threshold, the arm refuses to act. It surfaces a SAFE STOP
> banner and waits for a human. This is the contribution: epistemic
> uncertainty as a safety primitive, not as a post-hoc metric."

Dropdown → **Transparent**, then **Tiny**. OOD pulses, halo flickers red.

## 2:15 — 2:45 — Interactive finale

> "We'll let the audience pick the next object."

Take one suggestion from audience, switch dropdown. Press **slow-mo**, dolly
camera once. Final reach in slow motion.

> "MDP, RL, OOD — all running on a laptop, all live."

End.

---

## Risk plan

| Symptom | Action |
|---------|--------|
| WS shows DISCONNECTED | F5 reload page; if persistent, restart `demo_server.py` |
| 3D canvas black | F5 reload; if persistent, switch to fallback MP4 |
| OOD score stuck at 0.000 | server failed to load ensemble — restart `demo_server.py` after `python backend\ood\calibrate.py` |
| Arm freezes mid-talk | Click **reset**. If still stuck, click **random** policy then **trained** |

## Talking points (in order of importance)

1. The MDP is *visible*, not hidden in a paper. Every term in the Bellman
   equation has a corresponding panel updating live.
2. The OOD detector is **epistemic** (model disagreement), not **aleatoric**
   (sensor noise). It tells us when the policy itself is unsure.
3. The signal is built from the same value heads PPO already trains — no extra
   network, no extra training stage beyond fitting more seeds.
4. Safe-stop is policy-level, not env-level. The agent itself declines to act,
   which is the alignment-relevant property.

## Stretch (if time)

- Open MuJoCo viewer via `python -m mujoco.viewer --mjcf=...` for "raw" view
- Open TensorBoard at `localhost:6006` showing the original training curves
