# Project Outline: Universal Capability Discovery & Closed-Loop Mastery

## 1. Long-Term Goal & 3-Stage North-Star Vision

Given **any robot body** (an arbitrary kinematic/dynamic model with local dimensions, masses, sensors, joint ranges, actuator force/torque limits, and local pain/fatigue limits) and **any locally-smooth world** (flat ground, stepped obstacles, slopes, low/high/non-uniform gravity, or `0-g`), **automatically discover, unify, and generalize what the body can physically do in that world** — without body-part priors or human motion capture.

> **Why We Train Constrained Specialists First (See [CAPABILITY_TAXONOMY_AND_VISION.md](CAPABILITY_TAXONOMY_AND_VISION.md)):**
> 1. **Stage 1 — Systematic Mechanical Auxiliary Grid (*Proving Feasibility & Example Trajectories*):** Unconstrained RL easily settles into tiny variations on the floor; partitioning universal 3D multi-body mechanics into constrained auxiliary tasks forces exploration across large physical barriers. Each specialist mastering a constrained cell proves feasibility and provides verified demonstration trajectories.
> 2. **Stage 2 — Unified Multi-Skill Controller & Smooth Transitions (*Immortality*):** Distill/compose all feasible specialists + transitions (`Task A <-> Ready <-> Task B` and fall/perturbation recovery) into **one unified `60 FPS` controller** that can perform every skill and switch smoothly and robustly between them.
> 3. **Stage 3 — Generalization & Invention of Unseen Skills (*True Goal*):** Use the unified motor representation learned across the flat-ground mechanical basis to **generalize to unseen tasks/terrains** and **invent/recombine new movements not explicitly trained on** — ultimately automating the exploration of new mechanical subspaces itself.

Specifically, the general algorithm should naturally discover, organize, and distill into a fast (`60 FPS` real-time) closed-loop controller:
1. **Viable Equilibrium & High-Empowerment Ready Stances (`v ≈ 0, ω ≈ 0`):** Postures the body can hold sustainably without external force (`F_ext === 0`), ranked by reachability/empowerment and robustness to noise and external attacks across noise regimes (calm precision stances vs. braced storm postures).
2. **State-to-State Transitions (`State A -> State B`):** Reliable transitions across the feasible state manifold (for example, on a supine-spawned humanoid, transitioning from the initial supine floor state into a Ready stance — "getting up" — emerges simply as an edge to Ready).
3. **Clean Isolated Fundamental Controls (across viable heights & body attitudes):**
   - **Pure translation without rotation:** Sustainable constant-velocity movement along any feasible direction $\hat{\mathbf{d}}$ (`ω ≈ 0`), preserving the active viable attitude (e.g., upright walking, crouch walking, prone crawling, or wheeled rolling on a car).
   - **Pure rotation without translation:** Clean rotation around any feasible axis $\hat{\mathbf{a}}$ (`v ≈ 0`, e.g., in-place yaw turning where physically possible).
   - **Combined twists / steering & clean stopping:** Translating while turning (`v ≠ 0, ω ≠ 0`) and decelerating smoothly back to a Ready stance.
4. **Empirical Single-Axis & Combinatorial Extremes / Tricks:** Highest reach/stand, highest zero-contact jump, fastest sustainable travel, fastest CoM or body-part strike velocity through a target point/direction, fastest 3-axis spins/flips, and combinations (`Fast + High`, `High + Spin`, `Air + Flip`), plus dynamic object skills (chasing, catching, striking) — **reporting empirical extremes only after sustainable mastery within local pain/fatigue limits**.

---

## 2. Hard Requirements & User Preferences

### Technical Invariants
- **Strict Config vs. Solver Separation:** Changing the robot body (humanoid, car, rover, scorpion, snake, ant-scale, elephant-scale) or world must **never** modify `core/` solver files. All hardware limits (including `humanoid_neck`'s fragile skull/neck pain limits and local muscle fatigue) live strictly in `configs/`.
- **Dimensionless Unit Scaling:** Express lengths in characteristic body span $L$, mass in $M$, time in $\tau_0 = \sqrt{L/g_{\text{eff}}}$ (or inertial-torque time $\sqrt{I_{\max}/\sum\tau_{\max}}$ in `0-g`), linear speed in $v_0 = L/\tau_0$, angular speed in $\omega_0 = 1/\tau_0$, and force in $F_0 = M g_{\text{eff}}$.
- **Arbitrary Bolted Local Frame:** Principal moments of inertia + 3rd-order mass skewness at neutral pose define an arbitrary reproducible local coordinate basis `(e_1, e_2, e_3)` bolted to the heaviest core link (`core/axes_and_biology.py`) solely for consistent user-facing direction labeling — **never** assume `e_3` must point along world `+Z`.
- **Local Functional Pain & Fatigue:** Overloading or fatiguing a specific joint/body part degrades *that* joint's available torque authority physically in simulation, not merely a global scalar penalty.
- **Strict `fp64` CPU Physics Verification (`xfrc_applied === 0`):** All archived capabilities and reported metrics are verified in `fp64` CPU MuJoCo (`250 Hz` substeps) with zero external assist forces and First-Law work-energy consistency.
- **Smooth `60 FPS` Playability:** All live viewers must run at `>= 1.0×` real-time (`60 FPS`, `< 15 ms` GUI frame time) with live progress / hot-reload and hands-free auto-demo + interactive control.

### Collaboration & Engineering Preferences
- **Concise 1-to-1 Responses:** Address every sentence the user writes, briefly and clearly.
- **Discuss Before Architectural Changes:** Answer questions directly without jumping into unapproved rewrites or background compute.
- **Iterate Incrementally:** Build on working engines and checkpoints (`runs/humanoid_neck`, `milestones/natural_capability_discovery_v2`) rather than starting over from scratch.
- **Visual Ground Truth:** Always inspect rendered filmstrips (`read_file` on `.png`), never numbers alone.
- **Document Every Temporary Decision:** Any magic number or temporary workaround must be recorded in [WORKAROUNDS_AND_MAGIC_NUMBERS.md](WORKAROUNDS_AND_MAGIC_NUMBERS.md).

---

## 3. How Persistence Works Across Sessions, Compactions & Computers in Antigravity

Because this project is managed entirely through Gemini in Antigravity across long sessions and machine transfers, here is exactly what persists vs. what does not:

1. **Persists Everywhere (`git push` / `git clone` across any computer, model, or thinking level):**
   - **[AGENTS.md](../AGENTS.md):** Automatically injected by Antigravity into the system context on **every single turn** in this repository (`<= 24 KB` always-on workspace rule). This guarantees hard rules, file routing, and checklists are never lost when chat history compacts or when switching models/computers.
   - **`docs/` ([PROJECT_OUTLINE.md](PROJECT_OUTLINE.md), [IDEA_TREE.md](IDEA_TREE.md), [LESSONS_LEARNED.md](LESSONS_LEARNED.md), [WORKAROUNDS_AND_MAGIC_NUMBERS.md](WORKAROUNDS_AND_MAGIC_NUMBERS.md)):** Version-controlled engineering memory and persistent BFS/DFS research idea tree.
   - **`configs/`, `core/`, `queries/`, `play/`, and `milestones/`:** All code, robot configs, and compact frozen milestone checkpoints/playable `.npz` bundles (`< 3 MB` each, explicitly un-ignored in `.gitignore`).
2. **Persists Locally on One Machine Only (Git-Ignored due to size `30–100 MB`):**
   - **`runs/` (`checkpoints_natural_discovery/`, etc.):** Full optimizer states and large replay/archive resume checkpoints (`checkpoint_resume.pt`). When moving to a new computer, either copy `runs/` or cold-bootstrap from `milestones/`.
   - **Conversation Brain Directory (`~/.gemini/antigravity/brain/<conversation-id>/`):** Holds the raw chat transcript (`transcript.jsonl`) and UI artifacts for *one* conversation on *one* machine.
3. **Compacts Over Time Within a Long Conversation:**
   - When a single chat exceeds the model's context window, older chat turns are replaced by a `<CONTEXT_SUMMARY>`. Any unwritten nuance not saved into `AGENTS.md` or `docs/` can blur across multiple compactions — which is why all project invariants now live permanently in `AGENTS.md` and `docs/`.

---

## 4. Clean Modular Code Map

- `AGENTS.md` — Always-loaded guardrails, routing index, and checklists.
- `configs/`
  - `configs/robots/` — Custom MJCF `.xml` bodies & worlds (`scorpion_quad.xml`, `triped_alien.xml`, `humanoid_parkour_steps.xml`, `humanoid_lunar_lowg.xml`, `humanoid_slope15.xml`, `humanoid_zero_g.xml`).
  - `configs/biology/` — Optional local biological config (`humanoid_neck_biology.json`).
  - `configs/envs/` — Procedural built-in `MjSpec` environments (`humanoid_playpen.py`, `snake_playpen.py`, `playpen.py` wheeled rover).
- `core/` *(Frozen General-Purpose Engine — never touched for body/world changes)*
  - `core/kinematics.py` — Scale-invariant `BodyPhysicalScale`, morphology introspection, spline basis & knot shifting.
  - `core/axes_and_biology.py` — Bolted principal-inertia local frame `(e_1, e_2, e_3)` + dimensionless local fatigue/pain torque degradation.
  - `core/blind_env.py` & `core/universal_gpu_env.py` — Body/world-blind `fp64` CPU & CUDA Graph `MJWarp` batch physics.
  - `core/general_hang_rl_core.py` — Multi-geom `Hang-and-Stand -> F_ext === 0` solver, obstacle projection, and `SE3MultiGeomActorCritic`.
  - `core/hang_mpc_core.py` — Unassisted (`F_ext === 0`) GPU Predictive Spline / Dial-MPC planner.
  - `core/discovery_combinatorial.py` & `core/standby_empowerment.py` — Combinatorial waves & intrinsic empowerment/Ready ranker.
  - `core/natural_discovery_engine.py` — Unified resumable Discovery $\leftrightarrow$ Closed-Loop RL engine.
- `queries/`
  - `queries/minimal_se3_modes.py` — **Primary minimal, self-contained, portable tube-free `192+` `SE(3)` mode discovery solver** (`~1,330` lines; pure `r = (max(0, v_par) / v_0) * gate`, `r_fall = 0`, `0` teacher BC buffer, `xfrc_applied === 0` everywhere, `100%` real onboard sensors, hardware-invariant `M_ALGO = 1,344, MBS = 1,024` across any GPU, optional `--cot-weight`).
  - `queries/minimal_physics_jumps.py` — **Body-blind `250 Hz` substep pure-physics `6`-jump discovery solver** (`max z_max`, `max z_CoM`, `max z_min` floor clearance, `max t_air`, `max d_CoM_air`, and `max` post-landing sandpit contact gap; `0` tie-breakers, `< 1e-4` GPU/CPU substep parity, `~101k sps`).
  - `queries/exploration_strategies.py`, `queries/ppo_solver.py`, `queries/task_physics_jumps.py`, `queries/task_locomotion.py`, `queries/run_modular.py` — **Modular `Task x Exploration x Body` discovery engine** supporting `white`, `pink_adaptive`, `rnd_pink`, `levy_quench`, `layer_craziness`, and `domino_diverse` across both jumps and unconstrained/queried locomotion.
  - `queries/catalog.py` — Body-blind movement query specs & archive selectors for clean isolated basics and extremes.
  - `queries/hard_tube_3L_core.py`, `queries/warp_bubble_islands_core.py`, `queries/train_se3_islands_warp_bubble.py` — Preserved Hard-Tube & Open-Front Warp-Bubble solvers (`Milestone v3`; superseded one-off research scripts archived under `archive/legacy_experiments/`).
- `play/`
  - `play/watch_minimal_modes.py`, `play/immortal_arena.py`, `play/watch.py`, `play/watch_hang_rl.py`, `play/watch_hard_tube_3L.py`, `play/watch_warp_islands.py` — Real-time `60 FPS` (`< 0.25 ms` closed-loop CPU) interactive & replay viewers.
- `milestones/`
  - `milestones/natural_capability_discovery_v1/`, `milestones/natural_capability_discovery_v2/`, `milestones/se3_warp_islands_v3/` — Compact GitHub-versioned checkpoints, `fp64` free-floor playable `.npz` bundles, JSON reports, and visual proof filmstrips.
- Root CLI Entrypoints: [discover.py](../discover.py), [play_immortal_arena.py](../play_immortal_arena.py), [watch.py](../watch.py).

---

## 5. Current Milestone Status & Active Roadmap (What Next)

See [docs/IDEA_TREE.md](IDEA_TREE.md) and [docs/reports/LOCOMOTION_AND_WARP_ISLANDS_SUMMARY.md](reports/LOCOMOTION_AND_WARP_ISLANDS_SUMMARY.md) for the full record of what we tried, what worked, and what didn't.

1. **Completed Breakthroughs (`Milestone v3` Warp-Bubble & `Milestone v4` Cleaned Tube-Free Pure `max(0, v) * gate` PPO):**
   - **Cleaned Tube-Free First-Principles Solver (`queries/minimal_se3_modes.py`):** Stripping away the Hard Tube, Warp Bubble, virtual bubble sensors, teacher BC buffer, `+0.25` alive bonus, `-25.0` fall penalty, and all additive shaping terms down to a single first-principles objective `r = (max(0, v_par) / v_0) * gate` (`r_fall = 0`) reached **`4.22 m/s` peak / `4.20 m/s` asymptote (`+122.8 m / 30.0 s`, `1.23 v_0`, `meanZ = 0.533 m`, `CoT = 1.05–1.11`, symmetric contra-lateral arm swing)** on `fp64` CPU free open floor **launched from dead-stop rest** (`runs/humanoid_neck/minimal_pure_v_gate_front_high/`), surpassing both cold-start (`3.72 m/s`) and warm-started (`3.99 m/s`) Warp-Bubble records.
   - **Broad Mode & Cross-Body Coverage (Shaped+BC Baseline, `docs/reports/MINIMAL_TUBE_FREE_192_AND_CROSS_BODY_SUMMARY.md`):** Already verified `33/36` humanoid modes (`Wave 1: 17/18`, `Wave 2: 16/18`) plus `scorpion_quad` (`4/6`), `triped_alien` (`6/6`), `snake` (`6/6`), `rover_open` (`3/6`), `humanoid_lunar_lowg` (`5/6` + aerial Gainer backflips), and `humanoid_titan_4m` (`4/6`) under the earlier `shaped_v1` + teacher BC baseline (`1.76 m/s` `front_high`).
2. **Next Queued Tasks (`Branch 2.1g` in [IDEA_TREE.md](IDEA_TREE.md) — Saved in Notes, Do Not Run Until Requested):**
   - **Re-run all other humanoid modes (`humanoid_priority_18.json`, `humanoid_wave2_18.json`, `humanoid_wave3_18.json` -> `modes_192_full_taxonomy.json`) and cross-body / scale suites (`scorpion_quad`, `triped_alien`, `snake`, `rover_open`, `humanoid_lunar_lowg`, `humanoid_titan_4m`, `humanoid_mini_24cm`)** with the cleaned pure `max(0, v) * gate` + pure PPO solver to see how much faster/cleaner all other modes become without the `1.76 m/s` shaping/BC brake (and test whether pure PPO cold-starts fragile balances like handstand/headspin without an Update-0 teacher).
   - **Unconstrained Speed-Ceiling & Solver-Limit Checks (`Branch 2.1e`):** Test posture-free `r = max(0, v)` (`gate === 1.0`), exploration `log_std` / entropy decay below `std = 0.64`, and `action_smoothing` (`0.55` vs `0.0`).
   - **MoE Common Recovery/Transition Router & Standalone User Policy Bundle (`Branch 2.1f`), and Phase-2 Efficiency (`--cot-weight > 0`), Local Pain, Torque-Degrading Fatigue & Noise (`Branch 2.2`).**
