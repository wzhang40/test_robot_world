# Research Idea Tree & Experiment Backlog (BFS / DFS Map)

> **Purpose:** Persistent tree of all active, queued, and parked ideas across conversations and context compactions so delayed branches are never forgotten. Updated whenever a branch completes, splits, or is reprioritized.

---

## Tree Overview (`[DONE]` / `[NEXT]` / `[QUEUED]` / `[PARKED]`)

```
ROOT: Given any body & world, discover and master sustainable capabilities (60 FPS closed-loop)
 ├── Branch 1 [BFS Baselines]: Fast Heuristic & Pretrained Locomotion Yardsticks (Pain/Fatigue/Noise = OFF)
 │    ├── 1.1 [DONE] 5 zero-training pretrained baselines (`option1..5.npz`)
 │    ├── 1.2 [DONE] Ready-stance 8-dir × 3-step (`{L/8, L/4, L/2}`) 3D CoM stop-and-go grid (24 runs, up to 0.54 m/s upright)
 │    ├── 1.3 [DONE] Quick 4-Heuristic Continuous Upright Shootout in MJPC (`runs/humanoid_neck/heuristic_shootout/`):
 │    │        (a) `H1` Halfway-advancing Ready-CoM (`ds = L/4` boosted `0°` upright walk `+67%`: `0.25 -> 0.43 m/s`, `8.52 m/20s`, `minZ=0.47m`; caught & fixed inside-rollout 50% goalpost-jump cliff paradox!)
 │    │        (b) `H2` Moving Ready-CoM `c*(t) = c_0 + v* t` (exact `0.43 m/s` = `8.58 m/20s` upright walk at `1/8 v0`, `minZ=0.52m`; trips into `0.76-0.84 m/s` crawl at `>= 1/4 v0` once fixed-clock target outruns upright stride)
 │    │        (c) `H3` `r_posture(z_ready, R_ready) * r_disp(v*)` (`0.35 - 0.72 m/s`, `+6.96 - +14.39 m/20s` at `meanZ = 0.50-0.55 m`)
 │    │        (d) `H4` Orientation-free `High * Fast` (`0.38 -> 0.76 -> 1.00 -> 1.10 m/s`, up to **`+22.02 m / 20s`** at `meanZ = 0.52-0.56 m` via continuous upright running strides + handspring/cartwheel vaults!)
 │    └── 1.4 [NEXT / QUEUED] Train `< 0.2 ms` GPU-PPO policy on best upright heuristic alongside Branch 2.1 Hard Tube
 │
 ├── Branch 2 [Main DFS Goal]: Heuristic-Free Moving Hard Tube (Never Released)
 │    ├── 2.1 [DONE] Fixed `R = 3.0 L` Phase-1 Feasibility (`Pain/Fatigue/Noise = OFF`, 7 dyadic speeds `{1/32..2} v_0`):
 │    │        - `MJPC (argmax)`: `8/14` (`0.11..0.86 m/s` = `1/32..1/4 v_0`) `100%` 0-wall self-propelled (`+28.15 m/30s`, `CoT=0.89`)
 │    │        - `GPU-PPO` (`300` updates, `157M` steps): **`5/7` speeds (`0.11..1.71 m/s` = `1/32..1/2 v_0`) `100%` 0-wall (`+52.34 m/30s`, `CoT_min=0.605` at `0.86 m/s`)** — 2× faster than `MJPC`, via low floor-scooting/crawling; `1.0–2.0 v_0` hit launch-clearance bottleneck (`0.78 m < 0.5 v^2 / a`)
 │    ├── 2.1b [DONE] Two-Zone Velocity-Scaled `R(v) = R_center + w_sig(v)` Hard Tube + Center-Gated Smooth Speed Ratchet:
 │    │        - Central Zero-Signal Arena `R_center = 2.0 L` (`0` gradient, full exploration freedom)
 │    │        - First-principles braking/spin-up Warning Annulus `w_sig(v)/L = 0.50 + s_f * ((1/(2*mu))*(v/v_0)^2 + 0.35*(v/v_0))` (`> 0.5 v^2/a + v*t_prep`)
 │    │        - Update 540 (`283M` steps): **`100%` 0-wall self-propelled speed jumped to `2.63 m/s` (`3/4 v_0 = 2.57 m/s`, `+103.91 m / 40.0 s`, `73-80%` inside cyan Central Arena, `CoT = 0.74-0.83`)**, `v_ratchet` frontier `2.58-2.87 m/s` — achieved entirely via streamlined ground barrel-rolling (exposing unimodal PPO's mode collapse onto passive-wall-seeded rolling!)
 │    ├── 2.1c [DONE] First-Principles 10D `SE(3) x (h/h*)` Kinematic Islands + Open-Front Alcubierre Warp Bubble + `MJPC <-> Grouped PPO`:
 │    │        - `K = 6` orthogonal `10D SE(3) x (h/h*(q_seed))` islands (`runs/humanoid_neck/warp_islands_10d/`, Update 400, `206.4M` steps):
 │    │          * `Island 0 (ATT_UPRIGHT_EXT_FWD)`: **Unlocked genuine alternating bipedal sprinting at `4.25 m/s` (`1.24 v_0 = 15.3 km/h`, `+106.6 m / 26 s` in Warp Bubble; `3.99 m/s`, `+116.9 m / 30 s` on pure `fp64` CPU free open floor `xfrc_applied === 0`, `z_mean = 0.55 m`, `z_min = 0.51 m`, `CoT = 1.01`)** — **62% faster than `2.63 m/s` barrel-rolling**, zero limb names or height hacks!
 │    │          * `Island 1 (ATT_VENTRAL_FWD)`: **`1.57 m/s` (`100%` 0-wall; `1.54 m/s`, `+45.8 m / 30 s` free floor `fp64`, `z = 0.23 m`, `CoT = 1.29`)** prone crawl/gallop
 │    │          * `Island 2 (ATT_DORSAL_FWD)`: **`1.82 m/s` (`100%` 0-wall; `1.80 m/s`, `+53.4 m / 30 s` free floor `fp64`, `z = 0.25 m`, `CoT = 1.05`)** supine crab-scoot
 │    │          * `Island 3 (SPIN_E1_IMAX)`: **`2.69 m/s` (`100%` 0-wall; `2.65 m/s`, `+78.8 m / 30 s` free floor `fp64`, `z = 0.22 m`, `CoT = 0.89`)** `e_1` (`I_max`) roll/tumble
 │    │          * *(Plus preserved 9D `runs/humanoid_neck/warp_islands/`: `1.30 m/s` upright-torso seated crouch-gallop & `1.37 m/s` `e_3` log-roll)*
 │    ├── 2.1d [NEXT — Pending User Alignment] Immortal Stumble-Recovery + `CoT` Effort Polish:
 │    │        - Remove hard `out_of_niche` reset (`0` speed credit while fallen, full floor-to-standing recovery; unblocks `SPIN_E2_IMID` somersault landing & `SPIN_E3_IMIN` wobble recovery)
 │    │        - Include small dimensionless torque/power `CoT` term alongside `du_sq` (eliminates `du_sq == 0` stiffly held right arm and rewards natural reciprocal arm counter-swing)
 │    ├── 2.1e [QUEUED] Physical Speed Ceiling & "Weird Faster Gaits" Unconstrained Champion Tournament:
 │    │        - Seed a posture-free (`niche_gate === 1.0`) Open-Front Warp Bubble from *all* discovered gaits + broader `MJPC`/trajectory optimization so bipedal sprinting (`4.25 m/s`), 4-limb cheetah/handspring bounding, and diving vaults compete freely toward the actuator power/joint-velocity ceiling
 │    ├── 2.2 [PARKED] Phase-2 Efficiency (`CoT(v)`), Local Pain/Armor, Local Torque-Degrading Fatigue & Noise
 │    └── 2.3 [PARKED] Phase-3 True Physical Height-Bounded Hard Tubes (`highest_z <= H_max`, `highest_z >= H_min`)
 │             — revisit ONLY after unconstrained sustainable locomotion is mastered
 │
 ├── Branch 3 [Algorithmic Depth]: Search <-> RL Synergy & Non-ML Graph Mastery
 │    ├── 3.1 [PARKED — Use if 2.1 Plain PPO Hits Local Minimum] AlphaGo / Expert Iteration:
 │    │        Roll out `pi_theta(a_h | s_h)` closed-loop over `h = 0..H-1` + leaf value `+gamma^H V_phi(s_H)`,
 │    │        then refine `(pi_theta, V_phi)` on winning search rollouts
 │    ├── 3.2 [PARKED] Full-Posture `State A <-> State B` RL (`Any Zero-Force State <-> Ready` & `Nearby <-> Nearby`)
 │    │        conditioned on full target state `(CoM*, R*, q*)` instead of single geom `(g, p*)`
 │    └── 3.3 [PARKED] Pure Non-ML Dense-Hang Transition Atlas (no-release stiff pin `||F_pin|| -> 0`, graph APSP Ready selection,
 │             and phase-space `(q, qvel)` dynamic nodes)
 │
 ├── Branch 4 [Control Completeness & Extremes]: `7x7` Isolated Controls, `60 / 192` Discrete Taxonomy, Pass-Through Gates & Tricks
 │    ├── 4.1 [PARKED] Pure translation (`omega = 0`), pure 3-axis rotation (`v = 0`), `6x6` move+spin mixes, rapid stop to Ready
 │    ├── 4.1b [QUEUED] Discrete Chiral `60 -> 96 -> 192` Kinematic Taxonomy Atlas (Prune First, Master Populated Cells):
 │    │        - Relative to Global `(Front, Right, Up)` with asymmetric body cube: `24` zero-spin attitudes (`6 x 4`) + `3 x 12 = 36` single-axis global spins (`6` axis-faces x `{CW, CCW}`) = **`60` clean rigid modes** (`96` with `{High-I extended, Low-I tucked}` on `36` spins; `192` with `{High, Low}` CoM elevation)
 │    │        - Run fast `Hang-and-Stand` + `MJPC` physical feasibility screen first to prune empty/impossible cells (e.g. friction-opposing backspin ground roll or inverted car cells), plus auto-bucket all discovered trajectories into their `1-of-192` taxonomic cell
 │    ├── 4.2 [PARKED] Pass-Through Target Gates (`A -> pass M non-stop -> B`) for sharp turns, agility & directional striking
 │    └── 4.3 [PARKED] Empirical single-axis & combined extremes (reported strictly after sustainable closed-loop mastery)
 │
 └── Branch 5 [Generality Proof]: Unmodified Transfer Across Morphologies & Worlds
      └── 5.1 [PARKED] `rover` (4-wheeled car), `snake`, `scorpion_quad`, `triped_alien`, ant/elephant scale, slopes, 3D stairs, `0-g`
```
