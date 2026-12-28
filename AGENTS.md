# AGENTS.md — Project Charter, Architecture Guardrails & File Routing

> **Always-On Workspace Rule:** Read and obey these rules on every turn. They exist to prevent repeated failure modes (scratch rewrites, magic numbers, humanoid-specific tunnel vision, and unapproved architectural pivots) across context compactions, model switches, and machines.

---

## 1. Collaboration & Communication Rules

1. **Address Every User Sentence Concisely:** The user writes compact, high-density messages. In every reply, address **every sentence/question** the user typed, briefly and directly. Keep prose tight.
2. **Questions Mean Discuss, Not Rewrite:** When the user asks a question (*"What do you think?"*, *"Why..."*, *"What if..."*, *"What are you doing?"*), **answer directly and wait for alignment**. Do **not** silently modify architecture or launch long background jobs while the user is waiting to discuss.
3. **Never Throw Away Working Code to Start From Scratch:** Iterate incrementally on the existing working solver and checkpoints (`core/` + `queries/` + `runs/`). Never create a parallel 1,000-line trainer from scratch when asked for finer control or cleaner movement isolation.
4. **Always Ready to Stop & Resume (`--resume`) + `60 FPS` Live Playable:** Every training/discovery run must save an immediate `Round 0` checkpoint within seconds, atomically update `latest.pt` + `checkpoint_resume.pt` every round, print frequent progress, and stay smoothly playable at **`60 FPS` (`< 15 ms` frame time)** in [play_immortal_arena.py](play_immortal_arena.py) / [watch.py](watch.py).

---

## 2. Non-Negotiable Modular Boundaries

**We NEVER touch the general-purpose solver when we change the robot body or the world.**

| Layer | Directory | Responsibility | Strict Boundary Rule |
| :--- | :--- | :--- | :--- |
| **1. Hardware & World Config** | `configs/` | Robot `.xml` models (`configs/robots/`), procedural scenes (`configs/envs/`), and optional local biological limits (`configs/biology/<robot>_biology.json`). | **ONLY local physical specs:** link dimensions, masses, joint limits, sensors, actuator force/torque limits, local contact/torque pain thresholds, and local actuator fatigue/recovery constants. **Zero global movement concepts.** |
| **2. Frozen General Engine** | `core/` | Body/world-blind CPU & CUDA MJWarp envs, dimensionless `(L, M, tau_0)` unit scaling, bolted local principal-inertia basis `(e_1, e_2, e_3)`, local torque-degrading biology, `Hang -> F_ext=0` equilibrium solver, GPU Predictive Spline / Dial-MPC planner, empowerment analyzer, and closed-loop `SE(3)` RL distiller. | **100% Body- & World-Blind:** Zero limb names (`"head"`, `"foot"`, `"r_hand"`), zero SI thresholds (`0.48 m`, `58 N`), zero assumptions that `e_3` (`I_min`) points along world `+Z`, and zero assumptions that a body can stand tall or get up (must work unmodified on a **car**, **snake**, **ant**, **elephant**, or **humanoid**). |
| **3. Movement Queries & Selection** | `queries/` | Pluggable movement objectives & archive selectors telling `core/` what to isolate, generate, or polish: Ready stances, `State A -> State B` transitions, pure translation without rotation (`ω = 0`), pure rotation without translation (`v = 0`), combined twists/steering, stop, and single/combined extremes. | Coordinate-choice independent: local bolted axes `(e_1, e_2, e_3)` are an arbitrary labeling basis; "move without rotating" preserves whatever viable posture/attitude `R_0` the body starts from. Report empirical extremes **only after sustainable closed-loop mastery**. |
| **4. Live `60 FPS` Viewers** | `play/` | Interactive & hands-free `60 FPS` simulators (`play/immortal_arena.py`, `play/watch.py`, `play/watch_hang_rl.py`). | Must maintain real-time `60 FPS` (`< 15 ms` GUI frame time; async GPU lookahead or `< 2 ms` pure closed-loop neural policy). |
| **5. Living Project Memory** | `docs/` | [PROJECT_OUTLINE.md](docs/PROJECT_OUTLINE.md), [IDEA_TREE.md](docs/IDEA_TREE.md), [LESSONS_LEARNED.md](docs/LESSONS_LEARNED.md), [WORKAROUNDS_AND_MAGIC_NUMBERS.md](docs/WORKAROUNDS_AND_MAGIC_NUMBERS.md), and `docs/reports/`. | Update whenever an architectural decision is agreed, a lesson is learned, a branch completes/splits, or a temporary constant/workaround is introduced or retired. |
| **6. Archive** | `archive/` | Historical one-off scripts (`archive/legacy_experiments/`) and old scratch runs (`archive/legacy_runs/`). | Historical reference only — do not import legacy scripts from active `core/` modules. |

---

## 3. File Retrieval Routing ("Which File Do I Open?")

Before searching blindly or creating any file, route your task using this table:

1. **Understand goal, active BFS/DFS idea tree, roadmap, or past failures first:**
   - Read [docs/PROJECT_OUTLINE.md](docs/PROJECT_OUTLINE.md), [docs/IDEA_TREE.md](docs/IDEA_TREE.md), [docs/LESSONS_LEARNED.md](docs/LESSONS_LEARNED.md), and [docs/reports/LOCOMOTION_AND_WARP_ISLANDS_SUMMARY.md](docs/reports/LOCOMOTION_AND_WARP_ISLANDS_SUMMARY.md).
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
- [ ] **Fast Small Smoke Test First:** Run a short (`~1 min`) sanity check before multi-round compute; verify GPU/CPU physics & observation parity (`< 1e-4`).
- [ ] **Visual Ground Truth Over Numbers:** Render `MUJOCO_GL=egl` multi-frame filmstrip `.png`s and inspect them directly with `read_file` — never judge movement quality by scalar reward or terminal error alone (catches sitting/falling/freezing immediately).
- [ ] **Honest Empirical Extremes:** Report extreme speeds/heights/angular rates **only** on skills sustainably mastered over multi-second closed-loop rollouts (`xfrc_applied === 0` in `fp64` CPU MuJoCo).
