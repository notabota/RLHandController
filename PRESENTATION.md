# Presentation Script: 2:45 total

Pre-run checklist (before walking on stage):
- backend venv activated, `PYTHONPATH` set
- `python backend\server\demo_server.py` running, logs show ensemble loaded
- `cd frontend && npm run dev`, browser at `http://localhost:5174`, fullscreen (F11)
- Object dropdown reset to **In-dist red cube**
- Policy toggled to **trained**
- Training scrubber at 100%
- Fallback PNGs (or short MP4) on second monitor, ready

---

## 0:00 to 0:30: MDP primer

Walk to lectern. Page already live.

> "What you are seeing is a 3-DOF robotic arm learning to reach. The Markov
> Decision Process is on-screen in real time: STATE on the left lists joint
> angles, velocities, end-effector and target positions. ACTION on the right
> shows the torque each joint applies. REWARD streams along the bottom: a
> shaped progress signal that prefers shorter distance to the target. The
> Bellman update under the state ticks live as V(s) <- r + gamma * V(s')."

Move the object dropdown once to reset; the arm dives at a fresh target and
the reward bumps positive on contact.

## 0:30 to 1:30: policy progression

Drag TRAINING SCRUBBER from 100% to 0%. The arm devolves into random twitching.

> "Here is the same agent at staged behaviour-cloning snapshots: untrained,
> mid-training, and converged. This is what policy learning looks like over
> time. Watch the cumulative reward curve when we put it back."

Drag the scrubber back 0% -> 30% -> 70% -> 100% slowly. Cumulative reward
climbs in each step.

## 1:30 to 2:00: grasp and lift

In trained mode and in-distribution, the end-effector reaches the cube, the
gripper closes, the cube glows green, the OBJECT SECURED badge appears, and
the arm raises the cube a few centimetres. Behind the scenes the server lifts
the target so the policy carries the cube up.

## 2:00 to 2:30: out-of-distribution detection

Dropdown -> **Shape shift (sphere)**.

> "Now the test: an object the policy has not been trained on. A five-member
> forward-dynamics ensemble disagrees on how the next state should look. That
> disagreement is the OOD signal."

Wait roughly two seconds for the smoothed score to cross the safety threshold.

> "Past the threshold, the arm refuses to act. It releases the object, freezes,
> and surfaces a SAFE STOP banner. Epistemic uncertainty used as a safety
> primitive, not as a post-hoc metric."

Press **reset**. The in-distribution red cube returns, OOD drops, the arm
re-grasps cleanly.

## 2:30 to 2:45: interactive finale

> "We will let the audience pick the next object."

Take one suggestion, switch the dropdown. Press **slow-mo** for the closing
beat. Press **normal** before any further interaction.

> "MDP, behaviour-cloned policy, deep ensemble OOD: all running on a laptop,
> all live."

End.

---

## Risk plan

| Symptom | Action |
|---|---|
| WS shows DISCONNECTED | F5 reload page. If persistent, restart `demo_server.py` |
| 3D canvas black | Close the tab and open a fresh one (browser WebGL contexts are limited per window) |
| OOD stays low on a known OOD object | Wait for the arm to settle; OOD only updates when joint speed is below 1.5 rad/s |
| Arm freezes mid-talk | Click **reset**. If still stuck, switch to **random** then back to **trained** |

## Talking points (in priority order)

1. The MDP is visible, not hidden. Every term in the Bellman update has a
   corresponding panel updating live.
2. The OOD detector is epistemic (forward-model ensemble disagreement), not
   aleatoric (sensor noise). It says when the policy is unsure.
3. The signal is calibrated to the in-distribution data and gated to settled
   states with hysteresis on the safe-stop, so it does not false-trigger on
   the arm's own reach transients.
4. Safe-stop is policy-level: the agent itself declines to act, which is the
   alignment-relevant property.

## Stretch (if time)

- Open the MuJoCo viewer via `python -m mujoco.viewer --mjcf=...` for the raw
  unstyled physics.
- Open TensorBoard at `localhost:6006` to show the BC training loss curves.
