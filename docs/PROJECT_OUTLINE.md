# Project Outline: Universal Capability Discovery & Closed-Loop Mastery

## 1. Long-Term Goal

Given **any robot body** (an arbitrary kinematic/dynamic model with local dimensions, masses, sensors, joint ranges, actuator force/torque limits, and local pain/fatigue limits) and **any locally-smooth world** (flat ground, stepped obstacles, slopes, low/high/non-uniform gravity, or `0-g`), **automatically discover and master what the body can physically do in that world** — without task-specific rewards, body-part priors, or human motion capture.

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
   - **`docs/` ([PROJECT_OUTLINE.md](PROJECT_OUTLINE.md), [LESSONS_LEARNED.md](LESSONS_LEARNED.md), [WORKAROUNDS_AND_MAGIC_NUMBERS.md](WORKAROUNDS_AND_MAGIC_NUMBERS.md)):** Version-controlled engineering memory.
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
  - `queries/catalog.py` — Body-blind movement query specs & archive selectors for filling out clean isolated basics (Ready, pure translation `ω = 0`, pure rotation `v = 0`, steering, stop) and extremes.
- `play/`
  - `play/immortal_arena.py`, `play/watch.py`, `play/watch_hang_rl.py` — Real-time `60 FPS` interactive & replay viewers.
- Root CLI Entrypoints: [discover.py](../discover.py), [play_immortal_arena.py](../play_immortal_arena.py), [watch.py](../watch.py).

---

## 5. Active Roadmap (Next Steps After Organization)

1. **Extend Queries on Top of the Existing Working Engine (`queries/catalog.py` + `core/`):**
   - Plug `DimensionlessBiologyEngine` + bolted local axes `(e_1, e_2, e_3)` cleanly into our working discovery + RL pipeline (`runs/humanoid_neck` / `milestones/natural_capability_discovery_v2`).
   - Query the existing GPU Predictive Spline + Closed-Loop RL engine to **fill out and master clean isolated basic controls** from discovered viable Ready stances:
     - Robust Ready stances across heights (resisting motor noise & external weak-point attacks without head/neck pain),
     - Sustainable constant-velocity translations without rotation (`ω ≈ 0`, forward/backward/lateral & across attitudes),
     - Clean isolated rotations/turns without translation (`v ≈ 0`) and steered turns (`v ≠ 0, ω ≠ 0`) + clean stop to Ready,
     - Single-axis & combined empirical extremes (reported only after sustainable closed-loop mastery).
2. **Cross-Body Sanity Verification (`rover` / `scorpion` / `snake`):**
   - Confirm zero code edits in `core/` when running the exact same pipeline on a wheeled vehicle (`rover`) or non-humanoid morphology.
