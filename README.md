# Universal Autonomous Capability Discovery & Closed-Loop Mastery

An open-ended developmental robotics framework in **MuJoCo + MJWarp (CUDA) + PyTorch**: given **any robot body** and **any locally-smooth world**, automatically discover what the body can physically do — from high-empowerment Ready stances and clean isolated fundamental controls (move without rotating, rotate without moving, steering, stopping) to single-axis and combined acrobatic extremes — and distill them into a real-time **`60 FPS` closed-loop neural controller**.

---

## Project Architecture & Organization

**Core Rule ([AGENTS.md](AGENTS.md)):** *We never touch the general-purpose solver when changing the robot body or world.*

| Directory | Purpose |
| :--- | :--- |
| **[AGENTS.md](AGENTS.md)** | **Always-loaded Workspace Charter:** collaboration rules, strict modularity guardrails, file routing table, and pre-code / pre-run checklists. |
| **[configs/](configs/)** | **Hardware & World Configs ONLY:** custom MJCF `.xml` bodies/worlds (`configs/robots/`), local dimensionless pain/fatigue limits (`configs/biology/`), and procedural scenes (`configs/envs/`: `humanoid_neck`, `snake`, `rover`). |
| **[core/](core/)** | **Frozen Body- & World-Blind Engine:** CPU `fp64` (`blind_env.py`) & CUDA Graph `MJWarp` (`universal_gpu_env.py`) wrappers, dimensionless `(L, M, tau_0)` scaling & bolted principal-inertia local basis (`axes_and_biology.py`), multi-geom `Hang -> F_ext=0` equilibrium solver (`general_hang_rl_core.py`), GPU Predictive Spline / Dial-MPC planner (`hang_mpc_core.py`), empowerment analyzer (`standby_empowerment.py`), and resumable Discovery $\leftrightarrow$ Closed-Loop RL distiller (`natural_discovery_engine.py`). |
| **[queries/](queries/)** | **Pluggable Movement Queries (`catalog.py`):** body-blind definitions of what we ask `core/` to select, isolate, or generate (Ready stances, `State A -> State B` transitions, pure translation `ω = 0`, pure rotation `v = 0`, steering, stop, and empirical extremes). |
| **[play/](play/)** | **Real-Time `60 FPS` Viewers:** async hybrid + `0.2 ms` pure closed-loop arena ([play_immortal_arena.py](play_immortal_arena.py)), 3D playable clip/checkpoint viewer ([watch.py](watch.py)), and live hot-reload policy viewer (`play/watch_hang_rl.py`). |
| **[docs/](docs/)** | **Living Project Memory:** [PROJECT_OUTLINE.md](docs/PROJECT_OUTLINE.md), [LESSONS_LEARNED.md](docs/LESSONS_LEARNED.md), [WORKAROUNDS_AND_MAGIC_NUMBERS.md](docs/WORKAROUNDS_AND_MAGIC_NUMBERS.md), and historical deep-dives (`docs/reports/`). |
| **[milestones/](milestones/)** | Frozen, version-controlled `fp64`-verified policies, playable `.npz` showcases, and visual audit sheets. |
| **`runs/`** | Local resumable training runs (`runs/humanoid_neck`, `runs/parkour`, `runs/scorpion`, `runs/snake`, etc.). |
| **[archive/](archive/)** | Historical one-off experiments (`archive/legacy_experiments/`) and archived scratch runs (`archive/legacy_runs/`). |

---

## Quick-Start Commands

```bash
# 1. Watch the 60 FPS Interactive Immortal Arena (hands-free AUTO-DIRECTOR [0] + live keys [1..9, K=Attack, M=Policy/Hybrid, N=Noise])
.venv/bin/python play_immortal_arena.py --checkpoint milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt

# 2. Replay curated fp64-verified playable bundles (Attack Recovery, Combinatorial Tricks, Parkour Stairs, Custom Scorpion)
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/attack_recovery_showcase.npz
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/combinatorial_tricks_playable.npz
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/scorpion_discovered_skills.npz

# 3. Run / Resume Capability Discovery + Closed-Loop RL on ANY body (stoppable anytime, resumes via --resume)
.venv/bin/python discover.py --robot humanoid_neck --rounds 4 --resume --save-dir runs/humanoid_neck
.venv/bin/python discover.py --robot configs/robots/scorpion_quad.xml --rounds 4 --resume --save-dir runs/scorpion
```
