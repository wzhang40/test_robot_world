# Universal Autonomous State-Space Exploration & Capabilities Atlas

An open-ended developmental robotics research testbed in **MuJoCo 4.2 + MJWarp (CUDA) + PyTorch**, studying how an embodied physical agent — given **no external task rewards, no privileged world coordinates, and unlabeled sensor/motor channels** — can map and master everything its body can do in its world.

![Four-Morphology & Multi-World Visual Discoveries](docs/figures/v6_campaign_filmstrip.png)

---

## Documentation Index

- **[docs/RESEARCH_JOURNEY.md](docs/RESEARCH_JOURNEY.md)** — Complete scientific chronicle across all 7 experimental generations (from PPO+Plan2Explore, METRA, Dreamer-BALD, and 1-step GPU Empowerment to 2M-step MPC and Zero-Reset Wire-Label-Free `immortal_shout.py` v6), including failed hypotheses, empirical curves, and the four minimal physical priors breaking No-Free-Lunch.
- **[docs/DESIGN_PHASE1_ATLAS.md](docs/DESIGN_PHASE1_ATLAS.md)** — Architectural blueprint for **Phase I (Universal GPU Directed Funnel-HNSW Capabilities Atlas)** and the separate **High-Virtuosity ("Fun") Trajectory Composer**.
- **[COMMANDS.md](COMMANDS.md)** — Ready-to-run training, evaluation, and interactive 3D MuJoCo viewer (`watch.py`) commands.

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

# Run the zero-reset wire-label-free Recursive Event-Quasimetric Explorer (v6) on any body
.venv/bin/python immortal_shout.py --robot humanoid_open --total-steps 200000 --save-dir checkpoints_v6_humanoid_open
.venv/bin/python immortal_shout.py --robot snake --total-steps 60000 --save-dir checkpoints_v6_snake
.venv/bin/python immortal_shout.py --robot rover --permute-channels --total-steps 50000 --save-dir checkpoints_v6_rover_perm

# Watch & interact live in 3D (poke/push bodies with Ctrl + Right-click drag)
.venv/bin/python watch.py --checkpoint checkpoints_v6_humanoid_open/latest.pt --explore
.venv/bin/python watch.py --museum checkpoints_v6_snake/movements
```
