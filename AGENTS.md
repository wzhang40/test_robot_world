# AGENTS.md — Project Charter, Architecture Guardrails & File Routing

> **Always-On Workspace Rule:** Read and obey these rules on every turn. They exist to prevent repeated failure modes (scratch rewrites, magic numbers, humanoid-specific tunnel vision, and unapproved architectural pivots) across context compactions, model switches, and machines.

---

## 1. Collaboration & Communication Rules

1. **Address Every User Sentence Concisely:** The user writes compact, high-density messages. In every reply, address **every sentence/question** the user typed, briefly and directly. Keep prose tight.
2. **Questions Mean Discuss, Not Rewrite:** When the user asks a question (*"What do you think?"*, *"Why..."*, *"What if..."*, *"What are you doing?"*), **answer directly and wait for alignment**. Do **not** silently modify architecture or launch long background jobs while the user is waiting to discuss.
3. **Never Throw Away Working Code to Start From Scratch:** Iterate incrementally on the existing working solver and checkpoints (`core/` + `queries/` + `runs/`). Never create a parallel 1,000-line trainer from scratch when asked for finer control or cleaner movement isolation.
4. **Always Ready to Stop & Resume (`--resume`) + `60 FPS` Live Playable (Test Before Sharing):** Every training/discovery run must save an immediate `Round 0` checkpoint within seconds, atomically update `latest.pt` + `checkpoint_resume.pt` every round, print frequent progress, and stay smoothly playable at **`60 FPS` (`< 15 ms` frame time)** in [play_immortal_arena.py](play_immortal_arena.py) / [watch.py](watch.py) (`[`/`Left` prev clip, `]`/`Right` next clip, `1..9,0` jump, `P` pause, `R` restart). **Always test any `watch.py` command end-to-end (no missing imports or missing files) before printing it to the user.**
5. **Save & Print Active Plan File (`docs/ACTIVE_PLAN.md`):** Whenever proposing a plan, save both **what** we will do and **why** each decision exists to [docs/ACTIVE_PLAN.md](docs/ACTIVE_PLAN.md). Update `docs/ACTIVE_PLAN.md` continuously during discussion. When asked to execute the plan (even after many Q&A turns), **first read and print the current `docs/ACTIVE_PLAN.md` to the chat**, and only then begin coding/running.
6. **Git Commit Before Every Code Change & Continuous Notes Updates:** Commit the current working state to local `git` (and push milestone snapshots to GitHub) **before** modifying, refactoring, or cleaning up working code so every prior version remains recoverable. Update `docs/` continuously as lessons/decisions happen without waiting to be reminded.
7. **Justify Every Number & Minimize Moving Parts:** Think from first principles before introducing any constant or mechanism. Change one factor at a time so we always know *why* an experiment succeeded or failed instead of confounding a good idea with arbitrary magic numbers.

---

## 2. Non-Negotiable Modular Boundaries

**We NEVER touch the general-purpose solver when we change the robot body or the world.**

| Layer | Directory | Responsibility | Strict Boundary Rule |
| :--- | :--- | :--- | :--- |
| **1. Hardware & World Config** | `configs/` | Robot `.xml` models (`configs/robots/`), procedural scenes (`configs/envs/`), and optional local biological limits (`configs/biology/<robot>_biology.json`). | **ONLY local physical specs:** link dimensions, masses, joint limits, sensors, actuator force/torque limits, local contact/torque pain thresholds, and local actuator fatigue/recovery constants. **Zero global movement concepts.** |
| **2. Frozen General Engine** | `core/` | Body/world-blind CPU & CUDA MJWarp envs, dimensionless `(L, M, tau_0)` unit scaling, bolted local principal-inertia basis `(e_1, e_2, e_3)`, local torque-degrading biology, `Hang -> F_ext=0` equilibrium solver, GPU Predictive Spline / Dial-MPC planner, empowerment analyzer, and closed-loop `SE(3)` RL distiller. | **100% Body- & World-Blind:** Zero limb names (`"head"`, `"foot"`, `"r_hand"`), zero SI thresholds (`0.48 m`, `58 N`), zero assumptions that `e_3` (`I_min`) points along world `+Z`, and zero assumptions that a body can stand tall or get up (must work unmodified on a **car**, **snake**, **ant**, **elephant**, or **humanoid**). |
| **3. Movement Queries & Selection** | `queries/` | Pluggable movement objectives & archive selectors telling `core/` what to isolate, generate, or polish: Ready stances, `State A -> State B` transitions, pure translation without rotation (`ω = 0`), pure rotation without translation (`v = 0`), combined twists/steering, stop, and single/combined extremes. | Coordinate-choice independent: local bolted axes `(e_1, e_2, e_3)` are an arbitrary labeling basis; "move without rotating" preserves whatever viable posture/attitude `R_0` the body starts from. Report empirical extremes **only after sustainable closed-loop mastery**. |
| **4. Live `60 FPS` Viewers** | `play/` | Interactive & hands-free `60 FPS` simulators (`play/immortal_arena.py`, `play/watch.py`, `play/watch_hang_rl.py`). | Must maintain real-time `60 FPS` (`< 15 ms` GUI frame time; async GPU lookahead or `< 2 ms` pure closed-loop neural policy). |
| **5. Living Project Memory** | `docs/` | [ACTIVE_PLAN.md](docs/ACTIVE_PLAN.md), [CAPABILITY_TAXONOMY_AND_VISION.md](docs/CAPABILITY_TAXONOMY_AND_VISION.md), [PROJECT_OUTLINE.md](docs/PROJECT_OUTLINE.md), [IDEA_TREE.md](docs/IDEA_TREE.md), [LESSONS_LEARNED.md](docs/LESSONS_LEARNED.md), [WORKAROUNDS_AND_MAGIC_NUMBERS.md](docs/WORKAROUNDS_AND_MAGIC_NUMBERS.md), and `docs/reports/`. | Update whenever an architectural decision is agreed, a lesson is learned, a branch completes/splits, or a temporary constant/workaround is introduced or retired. |
| **6. Archive** | `archive/` | Historical one-off scripts (`archive/legacy_experiments/`) and old scratch runs (`archive/legacy_runs/`). | Historical reference only — do not import legacy scripts from active `core/` modules. |

---

## 3. File Retrieval Routing ("Which File Do I Open?")

Before searching blindly or creating any file, route your task using this table:

1. **Understand North-Star vision, capability cheatsheet, active plan, BFS/DFS idea tree, or past failures first:**
   - Read [docs/CAPABILITY_TAXONOMY_AND_VISION.md](docs/CAPABILITY_TAXONOMY_AND_VISION.md), [docs/ACTIVE_PLAN.md](docs/ACTIVE_PLAN.md), [docs/PROJECT_OUTLINE.md](docs/PROJECT_OUTLINE.md), [docs/IDEA_TREE.md](docs/IDEA_TREE.md), [docs/LESSONS_LEARNED.md](docs/LESSONS_LEARNED.md), and [docs/reports/LOCOMOTION_AND_WARP_ISLANDS_SUMMARY.md](docs/reports/LOCOMOTION_AND_WARP_ISLANDS_SUMMARY.md).
2. **Check or log any heuristic / constant:**
   - Read [docs/WORKAROUNDS_AND_MAGIC_NUMBERS.md](docs/WORKAROUNDS_AND_MAGIC_NUMBERS.md).
3. **Add/modify a robot body, world, or local pain/fatigue limits:**
   - Edit/add files **only** under `configs/robots/`, `configs/envs/`, or `configs/biology/`.
4. **Ask the engine to fill out clean basic controls (Ready, pure move, pure turn, steer, stop) or extremes:**
   - Work in `queries/catalog.py` and invoke `core/natural_discovery_engine.py` (via root [discover.py](discover.py)), **resuming** from existing discovered postures/skills (`runs/humanoid_neck/`).
5. **Inspect or improve general solver / closed-loop RL distillation:**
   - Open `core/general_hang_rl_core.py`, `core/hang_mpc_core.py`, `core/axes_and_biology.py`, or `core/natural_discovery_engine.py`.
6. **Run or improve `60 FPS` interactive / playable visualization:**
   - Open `play/immortal_arena.py` (root CLI: [play_immortal_arena.py](play_immortal_arena.py)) or `play/watch.py` (root CLI: [watch.py](watch.py)).

---

## 4. Mandatory Pre-Code & Pre-Run Checklists

### Checklist A — Before Editing Any Algorithm File (`core/` or `queries/`)
- [ ] **"What if the robot is a car?" Test:** Does this change still make physical sense for a 4-wheeled car (`L > height`, `I_min` horizontal, non-holonomic, cannot self-right if flipped), a limbless snake, an ant (`L = 1 cm`), and an elephant (`L = 4 m`)?
- [ ] **Zero Hardware Leaks:** Are there zero body-part names (`"head"`, `"neck"`, `"foot"`, `"hand"`) and zero raw SI thresholds (`m`, `N`, `s`, `rad/s`) in `core/` or `queries/`? (All units must scale via dimensionless `L`, `M`, `tau_0 = sqrt(L/g)`, `v_0 = L/tau_0`, `omega_0 = 1/tau_0`, `F_0 = Mg`.)
- [ ] **Magic-Number Audit:** Is every constant either derived from first principles or explicitly documented as temporary debt in [docs/WORKAROUNDS_AND_MAGIC_NUMBERS.md](docs/WORKAROUNDS_AND_MAGIC_NUMBERS.md)?
- [ ] **Incremental Reuse:** Does this preserve compatibility with existing `runs/` checkpoints and `milestones/` bundles?

### Checklist B — Before & During Any Compute Run
- [ ] **Fast Small Smoke Test & Familiar-Benchmark Regression Gate First:** Run a short (`~1 min`) `< 1e-4` GPU/CPU parity check first. Whenever solver/exploration code changes, **verify it on a familiar gold-standard task** (e.g. `humanoid_neck` `upright_front_high` `>= 4.0 m/s` sprint or `01_highest_point` `>= 1.45 m` jump breakout) and confirm it is **not worse than existing results** *before* scaling up to long runs, multiple tasks, or multiple bodies.
- [ ] **Visual Ground Truth Over Numbers:** Render `MUJOCO_GL=egl` multi-frame filmstrip `.png`s and inspect them directly with `read_file` — always check what the robot is physically doing rather than scalar numbers alone (catches sitting/falling/freezing/exploits immediately).
- [ ] **Honest Empirical Extremes:** Report extreme speeds/heights/angular rates **only** on skills sustainably mastered over multi-second closed-loop rollouts (`xfrc_applied === 0` in `fp64` CPU MuJoCo).
