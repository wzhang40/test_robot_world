# Common Commands — Rover & Humanoid Playpen

All commands assume you are in `/home/ag/Desktop/test_robot_world` and use the project's Python 3.12 venv (`.venv/bin/python`).

---

## 0. Phase I: Universal GPU Directed Funnel-HNSW Capabilities Atlas & "Fun" Trajectory Composer *(Fast Laptop GPU Ground-Truth Map)*

Decouples **"what can this body possibly do in this world under noise?"** (Program 1: [atlas_builder.py](atlas_builder.py) on `1,024` parallel CUDA `MJWarp` worlds via [universal_gpu_env.py](universal_gpu_env.py)) from **"compose & execute shortest transits, max-control hubs, or high-virtuosity ('fun') routines continuously from birth with zero state-teleporting"** (Program 2: [compose_trajectories.py](compose_trajectories.py) + [watch.py](watch.py)).

```bash
# 00000. Hardware-Matched Zero-Timeout Bank (`15 x 2,048` = 30,720 Persistent Worlds) + HER/GCSL + Transition Map (`v8`: Shuffled Round-Robin Hardware Cycle, 4-Part Pooled PPO, Zero Timeout, Unsolvable Puppet-String Edge Reuse, Live Dijkstra Map Tour!)
.venv/bin/python fixed_cube_her_ppo.py --robot humanoid_neck --total-steps 240000000 --num-envs 2048 --save-dir checkpoints_fixed_cube_neck_v8
#        Watch almost-live (closed-loop Dijkstra Transition-Map tour + 3D Solved/Unsolved Half-Cube Cloud + Auto-Hot-Reload!):
.venv/bin/python watch.py --checkpoint checkpoints_fixed_cube_neck_v8/latest.pt --explore
#        Route closed-loop to a specific Top-Level Transition-Map Concept C0..C9 (or tour best-solved targets per body part):
.venv/bin/python watch.py --checkpoint checkpoints_fixed_cube_neck_v8/latest.pt --concept 0
.venv/bin/python watch.py --checkpoint checkpoints_fixed_cube_neck_v8/latest.pt
#        Replay automatically archived 3D simulator highlights (zero-discontinuity 60-camera bank, auto-reloads live!):
.venv/bin/python watch.py --playable checkpoints_fixed_cube_neck_v8/highlights.npz
.venv/bin/python watch.py --playable checkpoints_fixed_cube_neck_v8/highlights.npz --chronological
#        Resume seamlessly from live checkpoint (preserves all 30,720 persistent worlds, Transition Map, & highlights.npz):
.venv/bin/python fixed_cube_her_ppo.py --robot humanoid_neck --total-steps 320000000 --num-envs 2048 --resume checkpoints_fixed_cube_neck_v8/latest.pt --save-dir checkpoints_fixed_cube_neck_v8

# 0000. Closed-Loop Reactive "Dragonfly Judge" + Affordance-Posture Graph GPU-PPO (`v6`: 1D Log-Space Judge Bisection over Perches & 2nd-Order Curved Darts, Option B 85% Continuous + 12% Skew-Fit/Gap-Bridge + 3% Floor-Cleared SO(3) Cat-Drop, 4 Non-Adaptive Rulers, Live 3D Highlights!)
.venv/bin/python spatial_keypoint_ppo.py --robot humanoid_neck --total-steps 240000000 --num-envs 2048 --save-dir checkpoints_spatial_ppo_neck_v6
#       Watch almost-live (auto-reloads Robot, Dragonfly Judge, & Affordance Graph whenever `latest.pt` updates!):
.venv/bin/python watch.py --checkpoint checkpoints_spatial_ppo_neck_v6/latest.pt --explore
#       Replay automatically archived 3D simulator highlights (or evaluation showcase bundle):
.venv/bin/python watch.py --playable checkpoints_spatial_ppo_neck_v6/highlights.npz
.venv/bin/python watch.py --playable checkpoints_spatial_ppo_neck_v6/highlights.npz --chronological
.venv/bin/python watch.py --playable checkpoints_spatial_ppo_neck_v6/playable_trajectories.npz
#       Resume seamlessly from live checkpoint (preserves all worlds, Dragonfly Judge, Affordance Graph, & highlights.npz):
.venv/bin/python spatial_keypoint_ppo.py --robot humanoid_neck --total-steps 320000000 --num-envs 2048 --resume checkpoints_spatial_ppo_neck_v6/latest.pt --save-dir checkpoints_spatial_ppo_neck_v6

# 000. Frozen `v5` Milestone — Weak-Neck + Universal Normal-Pain Bipedal Standing Tutor-Solver (`v5-weak-neck-bipedal-stand`)
.venv/bin/python watch.py --checkpoint milestones/v5_weak_neck_bipedal_stand/policy_v5.pt --explore --goal-seconds 30
.venv/bin/python watch.py --playable milestones/v5_weak_neck_bipedal_stand/highlights_v5.npz
.venv/bin/python watch.py --playable checkpoints_spatial_ppo_neck_v5/highlights.npz --chronological

# 00. Rigid-Neck Immortal Continuous-Point Tutor-Solver GPU-PPO (`v4`: All 15 Geoms, 0 Resets, PID + Kick-Quench, Adaptive Clock)
.venv/bin/python spatial_keypoint_ppo.py --robot humanoid_open --total-steps 220000000 --num-envs 2048 --save-dir checkpoints_spatial_ppo_humanoid_v4
#     Resume seamlessly from live immortal checkpoint:
.venv/bin/python spatial_keypoint_ppo.py --robot humanoid_open --total-steps 300000000 --num-envs 2048 --resume checkpoints_spatial_ppo_humanoid_v4/latest.pt --save-dir checkpoints_spatial_ppo_humanoid_v4
#     Watch live with dual Robot+Tutor auto-reload, exact continuous skin/core pin, & Kick-Quench boredom beam:
.venv/bin/python watch.py --checkpoint checkpoints_spatial_ppo_humanoid_v4/latest.pt --explore --goal-seconds 30
.venv/bin/python watch.py --playable checkpoints_spatial_ppo_humanoid_v4/playable_trajectories.npz

# 00b. Earlier Fast Random Body-Point Spatial Goal GPU-PPO Baselines (`v1` / `v3`)
.venv/bin/python watch.py --checkpoint checkpoints_spatial_ppo_humanoid/latest.pt
.venv/bin/python watch.py --checkpoint checkpoints_spatial_ppo_snake/latest.pt
.venv/bin/python watch.py --playable checkpoints_spatial_ppo_humanoid/playable_trajectories.npz
.venv/bin/python watch.py --playable checkpoints_spatial_ppo_snake/playable_trajectories.npz

# 0A. 8-Hour Deep Multi-Robot State-Space Exploration Campaign & Playable Top-10 Hierarchy Visualizer
.venv/bin/python run_8h_campaign.py --total-hours 7.50 --out-html atlas_8h_campaign/atlas_explorer.html --status-file atlas_8h_campaign/status.json
.venv/bin/python visualize_hierarchy_and_playable.py --atlas-dirs atlas_8h_snake atlas_8h_rover atlas_8h_humanoid_open atlas_8h_humanoid_toys --out-html atlas_8h_campaign/atlas_explorer.html

#     Play & interact live in 3D MuJoCo with the 8-hour Contraction Atlases (poke/push with Ctrl+Right-drag; auto re-routes!):
.venv/bin/python watch.py --checkpoint atlas_8h_humanoid_open/contraction_atlas.pt --explore      # Tour Top-10 states & cycles closed-loop
.venv/bin/python watch.py --checkpoint atlas_8h_humanoid_open/contraction_atlas.pt --concept 3    # Route to & actively hold Top Concept C3 (0.47m)
.venv/bin/python watch.py --checkpoint atlas_8h_humanoid_toys/contraction_atlas.pt --concept 7    # Route to 4-toy room interactive Concept C7
.venv/bin/python watch.py --checkpoint atlas_8h_snake/contraction_atlas.pt --explore              # Live closed-loop 958-ball Snake tour
.venv/bin/python watch.py --playable atlas_8h_humanoid_open/playable_trajectories.npz             # Replay all 18 Top-10 state/transition/cycle/trick clips in 3D

# 0B. Fast (~1.5-5 min) Soft Adaptive Exploration-Exploitation Kinodynamic PRM + Commute k-Medoids Hierarchy
.venv/bin/python ams_atlas.py --robot snake         --mode kinodynamic_prm --rounds 8  --knn-pairs 64 --save-dir atlas_adapt_snake
.venv/bin/python ams_atlas.py --robot rover         --mode kinodynamic_prm --rounds 8  --knn-pairs 64 --save-dir atlas_adapt_rover
.venv/bin/python ams_atlas.py --robot humanoid_open --mode kinodynamic_prm --rounds 18 --knn-pairs 64 --save-dir atlas_adapt_humanoid_open_v3

#     Alternative exploration modes in ams_atlas.py (pure forward AMS vs. global Falling-Cat hybrid):
.venv/bin/python ams_atlas.py --robot humanoid_open --mode ams           --rounds 10 --save-dir atlas_ams_pure_v2
.venv/bin/python ams_atlas.py --robot humanoid_open --mode global_hybrid --rounds 7  --save-dir atlas_global_hybrid_v4

# 1. Build a noise-verified 5-layer Directed Funnel-HNSW Atlas (~2-4 min on RTX 4070 Laptop GPU!)
.venv/bin/python atlas_builder.py --robot humanoid_open --num-envs 1024 --waves 80 --save-dir atlas_humanoid_open
.venv/bin/python atlas_builder.py --robot humanoid      --num-envs 1024 --waves 65 --save-dir atlas_humanoid_toys
.venv/bin/python atlas_builder.py --robot snake         --num-envs 1024 --waves 65 --save-dir atlas_snake
.venv/bin/python atlas_builder.py --robot rover         --num-envs 1024 --waves 65 --save-dir atlas_rover

# 2. Compose & closed-loop verify High-Virtuosity ("Fun") choreography, Max-Control hubs, or HNSW Transits (<150 ms query!)
.venv/bin/python compose_trajectories.py --atlas atlas_humanoid_open/atlas.pt --mode fun --steps 6 --coarticulate --render-filmstrip /tmp/fun_humanoid.png
.venv/bin/python compose_trajectories.py --atlas atlas_snake/atlas.pt         --mode fun --steps 6 --coarticulate
.venv/bin/python compose_trajectories.py --atlas atlas_humanoid_toys/atlas.pt --mode max-control --coarticulate
.venv/bin/python compose_trajectories.py --atlas atlas_humanoid_open/atlas.pt --mode transit --goal 145 --coarticulate

# 3. Watch & interact live in 3D MuJoCo Viewer (poke/push with Ctrl+Right-drag; auto re-localizes & re-routes on HNSW!)
.venv/bin/python watch.py --checkpoint atlas_humanoid_open/atlas.pt            # Route to & actively hold Max-Control Hub
.venv/bin/python watch.py --checkpoint atlas_humanoid_open/atlas.pt --explore  # Continuous closed-loop High-Virtuosity ("Fun") routines
.venv/bin/python watch.py --checkpoint atlas_snake/atlas.pt --explore
.venv/bin/python watch.py --checkpoint atlas_humanoid_toys/atlas.pt --skill 37 # Route to & hold specific Funnel Node #37
```

---

## 1. Phase II: Single-Life Autonomous Training

### A. Immortal Universal Event-Quasimetric Recursive Explorer (`immortal_shout.py` v6) *(Recommended)*
One single immortal blind robot (`0` resets across its entire existence, **zero sensor/motor wire labels** — invariant even under `--permute-channels` shuffled wires!) with factorized cross-channel slot predictors, **adaptive-depth recursive shout hierarchy** (`Level 0 -> Level 1 -> Level 2 -> ...` with per-level multi-minute `EventRingBuffer`s), **event-latched top-down subgoal commitment**, **Quasimetric Frontier Expansion** $D_{\text{cov}}(\hat{z}) = \min_{c \in \mathcal{C}} d_{\text{quasi}}(c, \hat{z})$, **autonomous `InfoValueCritic`**, **precursor-indexed episodic flashbacks**, **100% imagination-trained closed-loop goal policy**, and **VM-style hibernation snapshots** (`mjSTATE_FULLPHYSICS` + all memories so `--resume` has zero perceived reset).

```bash
# Run from birth on any morphology & world (humanoid_open, humanoid, snake, rover)
.venv/bin/python immortal_shout.py --robot humanoid_open --total-steps 200000 --save-dir checkpoints_v6_humanoid_open
.venv/bin/python immortal_shout.py --robot humanoid --total-steps 100000 --save-dir checkpoints_v6_humanoid_toys
.venv/bin/python immortal_shout.py --robot snake --total-steps 60000 --save-dir checkpoints_v6_snake
.venv/bin/python immortal_shout.py --robot rover --permute-channels --total-steps 50000 --save-dir checkpoints_v6_rover_perm

# Resume an unbroken immortal timeline seamlessly (+200k steps, zero perceived reset!)
.venv/bin/python immortal_shout.py --robot humanoid_open --total-steps 200000 --resume checkpoints_v6_humanoid_open/latest.pt --save-dir checkpoints_v6_humanoid_open

# Wake a live interactive viewer clone mid-motion (poke/flip with Ctrl+Right-drag!) or replay Museum clips
.venv/bin/python watch.py --checkpoint checkpoints_v6_humanoid_open/latest.pt --explore
.venv/bin/python watch.py --checkpoint checkpoints_v6_snake/latest.pt --explore
.venv/bin/python watch.py --checkpoint checkpoints_v6_humanoid_toys/latest.pt --explore
.venv/bin/python watch.py --checkpoint checkpoints_v6_rover_perm/latest.pt --explore
.venv/bin/python watch.py --museum checkpoints_v6_humanoid_open/movements
.venv/bin/python watch.py --museum checkpoints_v6_snake/movements
```

### B. Episodic Open-Ended Blind Explorer (`open_ended_mpc.py`)
Blind robot (vestibular IMU + 19 full-body tactile skin sensors + proprioception, zero GPS) using `symlog` + `bfloat16` compiled GPU-MPC, scale-free sparse-to-dense causal probing, competence-gated snippet-anchored **All-Pairs Dynamic Skill Graph** (Floyd-Warshall shortest paths + 1-hop shortcut probing + speed/smoothness/energy refinement), and permanent **Movement Museum**.

```bash
# Multi-hour unattended run: continue expanding from the 160k checkpoint (+600k steps, ~3.5 hours)
.venv/bin/python open_ended_mpc.py --robot humanoid_open --total-steps 600000 --resume checkpoints_open_ended_v2/latest.pt --save-dir checkpoints_open_ended_v2

# Multi-hour Stage C run from scratch: destructive-pain safety veto + noisy sensors (600k steps, ~3.5 hours)
.venv/bin/python open_ended_mpc.py --robot humanoid_open --total-steps 600000 --sensor-noise 0.03 --pain-limit 6.0 --save-dir checkpoints_stage_c_v2

# Quick Stage A run (80k real steps)
.venv/bin/python open_ended_mpc.py --robot humanoid_open --total-steps 80000 --sensor-noise 0.0 --pain-limit off --save-dir checkpoints_open_ended_v2

# Replay every interesting movement ever discovered in the Movement Museum
.venv/bin/python watch.py --museum checkpoints_open_ended_v2/movements

# Watch live & interact (cycles discovered skills via multi-hop shortest paths; or --skill 12, or --explore!)
.venv/bin/python watch.py --checkpoint checkpoints_open_ended_v2/latest.pt
.venv/bin/python watch.py --checkpoint checkpoints_open_ended_v2/latest.pt --skill 12
.venv/bin/python watch.py --checkpoint checkpoints_open_ended_v2/latest.pt --explore
```

### B. GPU MJWarp DP Option-Value + BALD + Frontier Archive *(Brute-force parallel physics)*
```bash
# Train 2M steps across 1,024 parallel CUDA humanoids (~1 min!)
.venv/bin/python empowerment_dp.py --total-steps 2000000 --num-envs 1024 --save-dir checkpoints_dp_gpu

# Resume / accumulate more GPU steps
.venv/bin/python empowerment_dp.py --total-steps 5000000 --num-envs 1024 --resume checkpoints_dp_gpu/latest.pt --save-dir checkpoints_dp_gpu

# Watch live or replay highlights from GPU DP-Empowerment
.venv/bin/python watch.py --checkpoint checkpoints_dp_gpu/latest.pt
.venv/bin/python watch.py --highlights checkpoints_dp_gpu/highlights.npz
```

### B. SAC + METRA (Continuous Unsupervised Skill Discovery)
```bash
# Train supine open-floor humanoid (8 canonical skills, resumable)
.venv/bin/python metra.py --robot humanoid_open --total-steps 400000 --skill-dim 4 --num-envs 16 --save-dir checkpoints_metra_v2

# Resume / accumulate more training from an existing checkpoint
.venv/bin/python metra.py --robot humanoid_open --total-steps 500000 --skill-dim 4 --num-envs 16 --resume checkpoints_metra_v2/latest.pt --save-dir checkpoints_metra_v2
```

### B. Dreamer-BALD (Discrete Latent World Model + 50/50 Hypothesis Splitting + Imagination)
```bash
# Train with K=8 world-model hypotheses, 16x16 discrete latents, and 12 archived skills
.venv/bin/python dreamer_bald.py --robot humanoid_open --total-steps 100000 --ensemble-size 8 --num-skills 12 --save-dir checkpoints_bald_skills
```

### C. PPO + Plan2Explore (or RND)
```bash
# Supine open-floor humanoid with Plan2Explore ensemble disagreement
.venv/bin/python train.py --robot humanoid_open --curiosity plan2explore --total-steps 500000 --num-envs 16 --save-dir checkpoints_open

# Humanoid in 4-toy playpen
.venv/bin/python train.py --robot humanoid --curiosity plan2explore --total-steps 500000 --num-envs 16 --save-dir checkpoints_humanoid

# Wheeled rover in 4-toy playpen (Plan2Explore or RND)
.venv/bin/python train.py --robot rover --curiosity plan2explore --total-steps 400000 --num-envs 16 --save-dir checkpoints
.venv/bin/python train.py --robot rover --curiosity rnd --total-steps 400000 --num-envs 16 --save-dir checkpoints_rnd
```

---

## 2. Watching & Replaying in 3D MuJoCo Viewer

### Watch Live Policy (Auto-detects robot & algorithm from checkpoint)
```bash
# METRA: automatically cycles through all canonical skills (1 per episode)
.venv/bin/python watch.py --checkpoint checkpoints_metra_v2/latest.pt

# Run one specific skill (0..7 for skill-dim 4, or 0..11 for 12 skills)
.venv/bin/python watch.py --checkpoint checkpoints_metra_v2/latest.pt --skill 2

# Dreamer-BALD: watch explorer policy, or cycle through archived skills
.venv/bin/python watch.py --checkpoint checkpoints_bald_skills/latest.pt --stochastic
.venv/bin/python watch.py --checkpoint checkpoints_bald_skills/latest.pt --cycle-skills

# PPO+Plan2Explore: deterministic or stochastic exploration
.venv/bin/python watch.py --checkpoint checkpoints_open/latest.pt --stochastic

# Untrained random baseline (good for comparing against trained runs)
.venv/bin/python watch.py --robot humanoid_open --random

# Long continuous ("lifelong") episode without frequent resets
.venv/bin/python watch.py --checkpoint checkpoints_metra_v2/latest.pt --max-steps 20000
```

### Replay Historical Training Highlights
```bash
# Best-first replay of top recorded episodes from training
.venv/bin/python watch.py --highlights checkpoints_metra_v2/highlights.npz

# Chronological order at 1.5x playback speed
.venv/bin/python watch.py --highlights checkpoints_metra_v2/highlights.npz --chronological --speed 1.5
```

### Interactive Viewer Controls (Live Mode Only)
* **Double-click** any body (robot torso/limb or toy) to select it.
* **`Ctrl` + Right-click drag**: push/pull the selected body with a live 3D force.
* **`Ctrl` + Left-click drag**: twist/rotate the selected body.
* **`Space`**: pause/resume physics; **`Backspace`**: reset viewer camera.

---

## 3. Robot Options (`--robot`)
| Flag | Description |
| :--- | :--- |
| `humanoid_neck` | 18-DOF weak-necked humanoid (`3.2 Nm` 2-DOF neck + Universal Newtonian Normal Pain on axial contact & joint-stop ligaments) on an infinite empty floor. |
| `humanoid_open` | 16-DOF rigid-neck humanoid starting flat on its back on an infinite empty floor (pure proprioception + 6 touch sensors). |
| `humanoid` | 16-DOF humanoid inside the 3.2m × 3.2m walled playpen with 4 interactive toys (ball, cube, pillar, spring lever). |
| `rover` | Differential-drive wheeled rover with 1-DOF front pusher blade & fragile top dome in the 4-toy playpen. |
| `snake` | 8-DOF 3D limbless articulated snake (`~1.05m`, 9 segments, alternating lateral yaw & dorsal pitch) on an infinite floor. |

---

## 4. Useful Outputs Saved Per Run
* `<save_dir>/latest.pt` — latest model weights & normalization stats.
* `<save_dir>/step_XXXXk.pt` — periodic milestone checkpoints for comparing progress over time.
* `<save_dir>/highlights.npz` — compressed `qpos` trajectories of the highest-scoring episodes.
* `<save_dir>/training_curves.png` — pain, curiosity/METRA progress, and motor milestone plots.
