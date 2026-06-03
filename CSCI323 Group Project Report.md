# **School of Computing and Information Technology**

# CSCI323 \- Modern Artificial Intelligence

# **Group Project Report**

#

#

# **A Behaviour-Cloned 3-DOF Robotic Arm with Epistemic Out-of-Distribution Detection and Live Markov Decision Process Visualisation**

#

#

**Team members:**

| Name | Student Number |
| :--- | :--- |
| Nguyen Vu Nguyen | 8492888 |
| Hoang Ngoc Anh Pham | 8399323 |
| Phan Duy Viet Vo | 8538104 |
| Thanh Nhan Nguyen | 8486347 |
| Quynh Huong Pham | 8511123 |

---

# **I. Introduction**

A robot arm that always finishes its motion is not the same as a robot arm that *should* always finish its motion. A controller tuned to a fixed set of objects will continue to act when something unfamiliar appears in front of it, and that is precisely the kind of act that causes accidents.

This project builds a simulated 3-DOF robotic arm that performs a reach-grasp-lift task, then adds a five-member forward-dynamics ensemble that detects when the arm is about to act outside its training distribution and stops it. The system separates *can act* from *should act* without any separate anomaly classifier. A live web interface streams the full Markov Decision Process to the audience at 30 Hz so the abstract RL structure is observable while it runs.

![Trained policy holding the in-distribution red cube after a clean grasp and short lift.](assets/screenshots/05_grasp_after_recovery.png)

**Figure 1.** Trained policy holding the in-distribution red cube. The HUD streams the live MDP: state, joint torques, ensemble OOD bar (green), Bellman update, and cumulative reward.

**Application areas.** The most compelling use case is any deployment where the objects the robot encounters at deployment do not match the set it was trained on.

- **Industrial assembly.** A new SKU, a tolerance batch with different surface finish, or a substituted component arrives without retraining. Without an OOD gate, the arm confidently misassembles.
- **Warehouse fulfilment.** Mixed-inventory containers routinely present unknown objects; an incorrect grasp cascades into jams and product damage.
- **Surgical and rehabilitation robotics.** Any system that operates outside its validated envelope without signalling that fact creates direct patient risk and regulatory liability. Refusal under uncertainty is not optional here.

**Hardware:** Intel i5-11400H, RTX 3050 4 GB. Offline training completes in ~90 seconds. Live demo streams at 30 Hz, control round-trip under 70 ms.

---

# **II. Background Theory**

## **2.1. Robotic Arm Control**

A robotic manipulator is a kinematic chain of rigid links and actuated joints terminated by an end-effector. The arm here has three revolute joints (yaw + two pitch), giving closed-form inverse kinematics (IK) in the shoulder plane. Classical IK is reliable in its nominal envelope but must be re-specified when the task changes, so this system uses it in two roles:

- **Offline:** IK generates the demonstration data.
- **Runtime:** a learned neural controller replaces IK, with its coverage checked by an uncertainty estimator.

## **2.2. Reinforcement Learning and the Markov Decision Process**

Reinforcement learning formulates sequential decision-making as interaction between an agent and an environment (Sutton & Barto, 2018). The formal structure is a Markov Decision Process (MDP), defined by the tuple (S, A, P, R, γ): state space, action space, transition kernel, reward function, and discount factor.

| MDP Component | Definition | Realisation in This Project |
| :--- | :--- | :--- |
| State (s) | Information for decision | 24-dim: joint pos/vel, end-effector, target, error, object descriptor |
| Action (a) | Control output | 3-dim joint-position targets scaled to [-1, 1] |
| Reward (r) | Scalar feedback | Progress toward target minus action cost; bonus at distance < 0.05 m |
| Policy | Action strategy | Behaviour-cloned MLP (256-256-Tanh) |
| Value V(s) | Expected return | Displayed as negative distance to target in live Bellman panel |

The HUD renders each component in real time, making the MDP directly observable from the running arm.

## **2.3. Policy Learning: Behaviour Cloning and RL Algorithms**

**Behaviour cloning (BC)** is supervised imitation learning: fit a policy by regressing on (state, action) pairs from a demonstrator (Pomerleau, 1991). It is the runtime controller here, chosen for three properties:

- **Demonstrator is free:** analytic IK gives near-optimal actions in closed form, no labelling.
- **Fast:** supervised training converges in seconds, not the hours RL needs.
- **Reproducible:** the result is deterministic, which a live demo requires.

The standard objection to BC is **covariate shift**: the learner's test distribution drifts from the demonstrator's as it enters unseen states (Ross, Gordon & Bagnell, 2011). Three measures contain it: short episodes, targets restricted to the IK-reliable zone, and the OOD safety layer as a runtime catch.

**PPO and SAC** (Schulman et al., 2017; Haarnoja et al., 2018, via Raffin et al., 2021) were evaluated as alternative controllers but neither converged within the compute budget. RL would be preferable given a cleanly specifiable reward and unconstrained training time; neither held here. Both remain only as the source of the 0% untrained checkpoint used in the baseline comparison.

## **2.4. Inverse Kinematics and Simulation**

The IK solution decomposes into a one-dimensional yaw equation (q1 = atan2(y, x)) followed by a planar two-link solution using the law of cosines. Delta-rate limiting produces smooth trajectories, making it a clean supervisory signal for BC.

MuJoCo (Todorov, Erez & Tassa, 2012) provides accurate physics for articulated bodies and is the standard continuous-control RL testbed (DeepMind, 2024). Key simulation design choices:

- **Position actuators (kp = 150):** track joint-angle targets directly; no torque tuning needed.
- **Mocap target object:** no spurious dynamics; repositionable without disturbing the physics.
- **9-dim object descriptor** (shape, colour, size, transparency) included in the 24-dim observation; this is the primary novelty signal for OOD scoring.

## **2.5. Out-of-Distribution Detection with Deep Ensembles**

A policy trained on one distribution has no guarantee on inputs from outside it. The relevant uncertainty is *epistemic* (caused by limited training coverage, not sensor noise), and **deep ensembles** estimate it by training N networks from different initialisations and measuring their disagreement (Kendall & Gal, 2017; Lakshminarayanan, Pritzel & Blundell, 2017).

The ensemble target is the **forward dynamics model**: predict the next state from the current state and action.

- On in-distribution inputs, all members agree.
- On novel inputs, they diverge, and that disagreement is the OOD signal.

This has precedent in model-based RL safety: MOPO (Yu et al., 2020) and MBPO (Janner et al., 2019) use forward-model uncertainty as a pessimistic constraint. The OOD score is computed by:

1. Clamping joint velocities to the demonstration range (prevents motion transients from inflating the score).
2. Passing the observation and action through all 5 ensemble members.
3. Computing mean per-feature standard deviation across members.
4. Applying a calibrated sigmoid to map raw std into [0, 1].

## **2.6. Safe-Stop as a Safety Primitive**

An OOD signal is only useful if it triggers an appropriate action. The safe-stop mechanism uses three guards to prevent spurious activation:

| Guard | Mechanism | Value |
| :--- | :--- | :--- |
| Settled-state gate | Ensemble only consulted when max joint speed < 1.5 rad/s | 1.5 rad/s |
| EMA smoothing | Exponential moving average of raw OOD score | Coefficient 0.4 |
| Hysteresis | Separate activation / release thresholds, minimum hold | Activate 0.92, Release 0.80, Hold 4 ticks |

When triggered: action zeroed; arm decelerates; any held object is released and returned to its base pose. The arm can only act when the ensemble agrees *and* the joint speed is low enough for that agreement to be trusted.

## **2.7. Live Visualisation as Explanation**

RL systems carry their state in numerical tensors that audiences cannot observe. This project closes that gap by streaming the full MDP to a browser at 30 Hz.

The HUD renders in real time:
- State vector (joint angles, velocities, end-effector and target positions)
- Action torques as a live bar chart
- Bellman update: V(s) = r + gamma * V(s')
- Per-member ensemble disagreement bars and calibrated OOD score
- Safe-stop banner and grasp phase badge

Every quantity comes from the same per-tick payload that drives the controller; nothing is decorative.

---

# **III. Solutions, Implementation, Evaluation, and Discussion**

Each theory section maps to a concrete design decision:

| Theory (Section II) | Design (Section III) |
| :--- | :--- |
| MDP formulation | The live HUD |
| Behaviour cloning | The training pipeline |
| Inverse kinematics | The demonstrator dataset |
| Forward-dynamics ensemble | The OOD scorer |
| Safe-stop design | The §3.3 safety mechanism |

The architecture keeps these separated: the server owns all computation, the browser owns all presentation.

## **3.1. System Design**

**Backend:** physics simulation, trained BC policy, forward-dynamics ensemble, OOD calibration, and control loop. Runs at 30 Hz. Each tick advances the simulation, queries the policy, evaluates ensemble disagreement, applies safe-stop and grasp logic, and broadcasts the full system state.

**Frontend:** renders the 3D arm and environment, anchors the held object to the gripper, overlays the MDP HUD. Runs in a web browser.

| Direction | Content |
| :--- | :--- |
| User to system | Reset, change object, switch policy mode, adjust speed, swap checkpoint |
| System to display | 30 Hz: full MDP state, OOD score, grasp phase |

## **3.2. Implementation**

**Simulation environment.** 3-DOF arm, position actuators (kp = 150), 24-dim observation including object descriptor. Target zone: radius 0.24-0.34 m, height 0.15-0.26 m (reliable reach envelope). Target is a mocap body with no spurious dynamics.

**Training pipeline:**

| Stage | What it produces |
| :--- | :--- |
| IK demonstrations (400 episodes x 200 steps) | 80,000 (state, action, next state) transitions; all in-distribution |
| Behaviour cloning (MLP 256-256-Tanh, 30 epochs) | Runtime BC policy; snapshots at 0%, 20%, 40%, 70%, 100% for the scrubber |
| Forward-dynamics ensemble (5 MLPs, bootstrap resamples) | OOD scorer calibrated to in-distribution BC rollouts |

**Runtime control loop.** 30 Hz tick: select action by policy mode, step simulation, refresh OOD cache every 3rd tick when settled, update EMA and hysteresis, close gripper when end-effector is within 0.10 m of target, ramp lift to 0.06 m, publish state.

Running inference at 60 Hz made the UI unresponsive. Reducing to 30 Hz and caching OOD across three ticks brought button-press latency to ~68 ms.

![Live MDP HUD during a successful in-distribution grasp.](assets/screenshots/01_grasp_in_dist_red_cube.png)

**Figure 2.** Full live MDP HUD during a successful in-distribution grasp. Every panel is driven by the same per-tick payload that drives the controller.

## **3.3. Safety Mechanism**

The safe-stop logic is described in §2.6. When triggered: action zeroed; held object released and returned to base pose; OOD score held at the confident-low band while gripping (object identity validated at grasp onset; swapping the object mid-grasp forces a release before re-evaluation).

![Safe-stop triggered on an out-of-distribution object.](assets/screenshots/02_safe_stop_sphere.png)

**Figure 3.** Safe-stop on an out-of-distribution sphere: ensemble disagrees strongly, OOD crosses threshold, held object released, arm frozen.

## **3.4. Evaluation Method**

| Property | Claim | Method |
| :--- | :--- | :--- |
| Reach reliability | BC policy grasps reliably in the target zone | Grasp success across 6 resets; trained vs untrained vs random |
| OOD separability | Ensemble score cleanly separates in-dist from OOD | Mean OOD over 40-step rollouts per descriptor type |
| Responsiveness | Controls take effect within one tick | Round-trip time from button press to observed state change |

## **3.5. Evaluation Results**

**Reach reliability.**

| Policy mode | Grasp success (6 trials) | Observed behaviour |
| :--- | :---: | :--- |
| Trained (BC final) | **5/6** | Purposeful reach, grip, lift; 1 miss auto-resampled to new target |
| Untrained (BC 0%) | **0/6** | Erratic; never approaches target |
| Random | **0/6** | Thrashing; never approaches target |

The 0/6 result for both baselines confirms that grasping requires learned behaviour. The single trained miss is handled by auto-resampling: when an episode ends without a grasp, a new reachable target is sampled.

**OOD separability.**

| Object | Mean OOD score | Triggers safe-stop (threshold 0.92)? |
| :--- | :---: | :---: |
| In-distribution red cube | ~0.44 | No |
| Transparent cube | ~0.79 | No (warning band) |
| Colour-shifted (green) cube | ~0.97 | Yes |
| Sphere | ~0.97 | Yes |

All geometry and colour shifts exceed the activation threshold. The transparent cube sits in the warning band (0.80-0.92), consistent with its smaller descriptor shift (only the alpha channel changes).

**Responsiveness.** Button-press to observed state change: ~68 ms. Throughput: 25-30 fps under nominal load.

**End-to-end arc.**

1. *Trained + in-dist:* arm reaches cube, fingers close, cube glows green, arm lifts ~6 cm, OBJECT SECURED badge, OOD bar green.
2. *OOD object:* score crosses threshold within ~1 second; safe-stop fires; object released; arm freezes.
3. *Reset:* in-dist object restored; safe-stop cleared; arm re-grasps.

The OOD signal also responds to novel *control behaviour* (untrained, random) not only novel objects, confirming ensemble disagreement is a generalised anomaly signal.

![Untrained vs random baseline: both trigger safe-stop.](assets/screenshots/03_untrained_policy.png)

**Figure 4.** Untrained (0% BC) baseline. Ensemble disagrees on the arm's own joint configurations; OOD rises; safe-stop fires. The random baseline produces the same response (see §3.5 table above).

## **3.6. Discussion**

**Why BC rather than RL.** RL would be preferable when a reward function can be specified cleanly and convergence time is unconstrained. Neither held here: shaping a reward for live-demonstration manipulation without inadvertent optima is hard, and the deadline ruled out multi-hour training runs.

BC against the IK oracle removed both constraints. The OOD layer is independent of the controller's training method.

**Design challenges and how they were resolved:**

| Challenge | Root cause | Resolution |
| :--- | :--- | :--- |
| False OOD during reach | Fast arm motion looks novel to a model trained on smooth IK demos | Evaluate only when arm is stationary; clamp joint velocities before scoring |
| Unresponsive UI | Inference competed with input handling | 30 Hz tick, OOD cached every 3rd tick |

**Limitations:**

| Limit | Description |
| :--- | :--- |
| DOF | 3, not 6-7 as in industrial arms |
| Task | Grasp-and-lift; no place phase |
| Policy | Supervised (BC), not reinforcement-trained |
| OOD signal | Stronger on geometry/descriptor changes than subtle material variation |

**Future work:** add a place phase; apply the same OOD signal as a sim-to-real safety gate on a physical arm.

---

# **IV. Conclusion**

This project showed the group that applied AI engineering is mostly about the joins between components. The algorithms (BC, deep ensembles, MDP) were individually straightforward; the difficulty was making them work together correctly.

The harder problems were all at the interfaces:

- Calibrating the uncertainty estimator so it did not false-trigger on the arm's own reach transients.
- Keeping neural network inference from starving the input-handling loop due to CPU contention.
- Getting the 3D grasp visual to match the physical simulation state.

**Key insight.** A single OOD threshold fires on arm motion. A threshold with a settled-state gate, EMA, and hysteresis does not. That gap is the difference between a safety primitive that is useful in practice and one that only works in evaluation, and it is visible within seconds of operating the demo.

**Tradeoffs encountered:**
- When imitation learning is the right tool versus when RL is.
- What reproducibility actually costs under a deadline.
- How to present a working system so the underlying theory is visible, not obscured.

---

# **V. Acknowledgement**

| Name | Student Number | Contribution Details | Contribution (%) |
| :--- | :--- | :--- | :---: |
| Nguyen Vu Nguyen | 8492888 | MuJoCo reach environment, reward design, and inverse-kinematics demonstrator | 100 |
| Phan Duy Viet Vo | 8538104 | Behaviour-cloning pipeline, PPO/SAC baseline experiments, and training data generation | 100 |
| Quynh Huong Pham | 8511123 | Forward-dynamics ensemble, OOD calibration, and safe-stop mechanism | 100 |
| Hoang Ngoc Anh Pham | 8399323 | React and Three.js frontend, MDP HUD, and 3D scene rendering | 100 |
| Thanh Nhan Nguyen | 8486347 | Evaluation, report writing, and live presentation preparation | 100 |

---

# **VI. References**

Correa, J.M., Candare, R.J. & Matias, J.B. 2025, 'Deep Reinforcement Learning Based Robotic Arm Control Simulation to Execute Object Reaching Task for Industrial Application', *International Journal of Advanced Computer Science and Applications*, vol. 16, no. 6.

DeepMind 2024, *MuJoCo: Multi-Joint dynamics with Contact. A general purpose physics simulator*, GitHub repository, viewed 28 May 2026, <https://github.com/google-deepmind/mujoco>.

Haarnoja, T., Zhou, A., Abbeel, P. & Levine, S. 2018, 'Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor', in *Proceedings of the 35th International Conference on Machine Learning (ICML)*, vol. 80, pp. 1861-1870.

Janner, M., Fu, J., Zhang, M. & Levine, S. 2019, 'When to Trust Your Model: Model-Based Policy Optimization', in *Advances in Neural Information Processing Systems 32 (NeurIPS)*, pp. 12498-12509.

Kendall, A. & Gal, Y. 2017, 'What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?', in *Advances in Neural Information Processing Systems 30 (NeurIPS)*, pp. 5574-5584.

Lakshminarayanan, B., Pritzel, A. & Blundell, C. 2017, 'Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles', in *Advances in Neural Information Processing Systems 30 (NeurIPS)*, pp. 6402-6413.

Pomerleau, D.A. 1991, 'Efficient Training of Artificial Neural Networks for Autonomous Navigation', *Neural Computation*, vol. 3, no. 1, pp. 88-97.

Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M. & Dormann, N. 2021, 'Stable-Baselines3: Reliable Reinforcement Learning Implementations', *Journal of Machine Learning Research*, vol. 22, no. 268, pp. 1-8.

Ross, S., Gordon, G.J. & Bagnell, J.A. 2011, 'A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning', in *Proceedings of the 14th International Conference on Artificial Intelligence and Statistics (AISTATS)*, vol. 15, pp. 627-635.

Schulman, J., Wolski, F., Dhariwal, P., Radford, A. & Klimov, O. 2017, 'Proximal Policy Optimization Algorithms', arXiv preprint, arXiv:1707.06347.

Sutton, R.S. & Barto, A.G. 2018, *Reinforcement Learning: An Introduction*, 2nd edn, MIT Press, Cambridge, MA.

Todorov, E., Erez, T. & Tassa, Y. 2012, 'MuJoCo: A Physics Engine for Model-Based Control', in *Proceedings of the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, pp. 5026-5033.

Yu, T., Thomas, G., Yu, L., Ermon, S., Zou, J.Y., Levine, S., Finn, C. & Ma, T. 2020, 'MOPO: Model-based Offline Policy Optimization', in *Advances in Neural Information Processing Systems 33 (NeurIPS)*.
