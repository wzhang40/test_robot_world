# Universal Autonomous State-Space Exploration & Capabilities Atlas

An open-ended developmental robotics research testbed in **MuJoCo 4.2 + MJWarp (CUDA) + PyTorch**, studying how an embodied physical agent — given **no external task rewards, no privileged world coordinates, and unlabeled sensor/motor channels** — can map and master everything its body can do in its world.

We decompose this problem into two complementary phases:
- **Phase I (`universal_gpu_env.py` + `spatial_keypoint_ppo.py` / `ams_atlas.py` / `atlas_builder.py` + `compose_trajectories.py`)** — *What can a given body possibly do in a given world under realistic noise?* Uses `1,024–2,048` parallel CUDA `MJWarp` worlds on a laptop RTX 4070 to discover high-reach, upright locomotion, dynamic kicks/rearing, and multi-hop state-space graphs via either **Morphology-Agnostic Random Body-Point Spatial Goal GPU-PPO** ([spatial_keypoint_ppo.py](spatial_keypoint_ppo.py)), a **Kinodynamic `PRM` Static Markovian Error-Ball Graph with Commute `k`-Medoids Hierarchy** (`ams_atlas.py --mode kinodynamic_prm`), or a **5-layer Directed Funnel-HNSW Capabilities Atlas** (`atlas_builder.py`).
- **Phase II (`immortal_shout.py` v6)** — *How can a single immortal blind robot approach that map in one unbroken lifetime (`0` resets)?* Uses wire-permutation-invariant recursive surprise ("shouts"), asymmetric quasimetric reachability, and imagination-trained closed-loop control.

![Morphology-Agnostic Random Body-Point Spatial Goal GPU-PPO on Humanoid (0-Teleport Upright Strides, 3.16m Travel, and 0.96m Airborne High Kicks)](docs/figures/spatial_ppo_humanoid_showcase.png)

![Morphology-Agnostic Random Body-Point Spatial Goal GPU-PPO on Limbless Snake (0.36m Vertical Cobra Rear & 1.75m 3D Locomotion)](docs/figures/spatial_ppo_snake_showcase.png)

![8-Hour Multi-Robot Top-10 Most Important States and Verified Directed Transitions](docs/figures/campaign_8h_top10_all_robots.png)

![Kinodynamic PRM Multi-Body Static-Graph Cycles, Closed-Loop Climb, and Error-Ball Spectrum](docs/figures/kprm_multibody_showcase.png)

![Uniform vs. Soft Adaptive Exploration-Exploitation PRM Percolation Across 3 Morphologies](docs/figures/kprm_adaptive_vs_uniform.png)

![Phase-I Closed-Loop Max-Control Tipping-Point Hubs Across Four Morphologies](docs/figures/phase1_max_control_hubs.png)

![Phase-II Single-Life Four-Morphology & Multi-World Visual Discoveries](docs/figures/v6_campaign_filmstrip.png)

---

## Documentation Index

- **[docs/DESIGN_PHASE1_ATLAS.md](docs/DESIGN_PHASE1_ATLAS.md)** — Architecture, algorithms, and empirical 4-morphology benchmarks for **Phase I (Universal GPU Directed Funnel-HNSW Capabilities Atlas & "Fun" Trajectory Composer)**.
- **[docs/RESEARCH_JOURNEY.md](docs/RESEARCH_JOURNEY.md)** — Complete scientific chronicle across all experimental generations (from PPO+Plan2Explore, METRA, Dreamer-BALD, and 1-step GPU Empowerment to 2M-step MPC, Zero-Reset Wire-Label-Free `immortal_shout.py` v6, and Phase-I GPU Funnel-HNSW Atlases).
- **[COMMANDS.md](COMMANDS.md)** — Ready-to-run Phase-I atlas building, trajectory composition, Phase-II single-life training, and interactive 3D MuJoCo viewer (`watch.py`) commands.

---

## Supported Bodies & Worlds (`BlindRobotEnv`)

Every morphology is wrapped automatically by [blind_env.py](blind_env.py) (`inject_full_body_sensors`), equipping every collision link with full-body tactile skin sensors, a 6-axis vestibular IMU, and normalized joint proprioception (`0` GPS coordinates):

| `--robot` | Morphology & World | `obs_dim` | `act_dim` |
| :--- | :--- | ---: | ---: |
| `humanoid_open` | 16-DOF `~1.15 m` humanoid starting flat on its back on an infinite floor ([humanoid_playpen.py](humanoid_playpen.py)) | `114` | `16` |
| `humanoid` | 16-DOF supine humanoid inside a `3.2 m x 3.2 m` walled room with 4 interactive toys (rolling ball, sliding cube, tipping pillar, hinged spring-lever) | `114` | `16` |
| `snake` | 8-DOF `~1.05 m` limbless 3D articulated snake (alternating lateral yaw & dorsal pitch joints, [snake_playpen.py](snake_playpen.py)) | `56` | `8` |
| `rover` | 3-DOF differential-drive wheeled rover with 1-DOF front pusher blade inside the 4-toy walled room ([playpen.py](playpen.py)) | `42` | `3` |

---

## Portable Setup (Any Linux / Cloud GPU Machine)

```bash
# Install exact locked dependencies (Python 3.12+, MuJoCo 4.2, mujoco-warp 4.2, PyTorch CUDA)
uv sync

# Phase I: Build a 5-layer Directed Funnel-HNSW Capabilities Atlas on GPU (~2-4 min on laptop RTX 4070)
.venv/bin/python atlas_builder.py --robot humanoid_open --num-envs 1024 --waves 80 --save-dir atlas_humanoid_open
.venv/bin/python compose_trajectories.py --atlas atlas_humanoid_open/atlas.pt --mode fun --steps 6 --coarticulate
.venv/bin/python watch.py --checkpoint atlas_humanoid_open/atlas.pt --explore

# Phase II: Run the zero-reset wire-label-free Recursive Event-Quasimetric Explorer (v6) on any body
.venv/bin/python immortal_shout.py --robot humanoid_open --total-steps 200000 --save-dir checkpoints_v6_humanoid_open
.venv/bin/python immortal_shout.py --robot snake --total-steps 60000 --save-dir checkpoints_v6_snake
.venv/bin/python immortal_shout.py --robot rover --permute-channels --total-steps 50000 --save-dir checkpoints_v6_rover_perm

# Watch & interact live in 3D (poke/push bodies with Ctrl + Right-click drag)
.venv/bin/python watch.py --checkpoint checkpoints_v6_humanoid_open/latest.pt --explore
.venv/bin/python watch.py --museum checkpoints_v6_snake/movements
```
