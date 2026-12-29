# Research Idea Tree & Experiment Backlog (BFS / DFS Map)

> **Purpose:** Persistent tree of all active, queued, and parked ideas across conversations and context compactions so delayed branches are never forgotten. Updated whenever a branch completes, splits, or is reprioritized. See [CAPABILITY_TAXONOMY_AND_VISION.md](CAPABILITY_TAXONOMY_AND_VISION.md) for the **3-Stage North-Star Vision** (`Constrained Feasibility Specialists -> Unified Smooth-Transition Controller -> Generalization & Invention of Unseen Skills`) and the master `5`-Family Physical Capability Checklist.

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
 │    ├── 2.1d [DONE] Pure-XML Cold-Start Specialists & Cleaned Minimal Tube-Free Pure `r = (max(0, v)/v_0) * gate` Solver (`queries/minimal_se3_modes.py`):
 │    │        - `K = 1` Warp-Bubble control (`M_per = 1,344, mbs = 1,024`) reproduced `3.72 m/s` (`+110.01 m / 30 s`) `fp64` CPU free-floor running in `26 min` from raw XML `qpos0`.
 │    │        - Initial tube-free shaped+BC solver (`(0.25 + 0.85 v/v_0) * gate`, `-25` fall cliff, periodic `v >= 0.03 v_0` teacher BC) mastered `33/36` humanoid modes (`Wave 1: 17/18`, `Wave 2: 16/18`, including `2.15 m/s` cartwheels, `2.03 m/s` front handsprings, `1.27 m/s` handstand sprint, `0.67 m/s` breakdance headspin) + `6` other bodies/gravities/scales, **but** plateaued at `1.76 m/s` on upright `front_high` sprinting.
 │    │        - **First-Principles Cleanup (`r = (max(0, v_par)/v_0) * gate`, `r_fall = 0`, `0` teacher BC, `0` additive shaping):** Eliminated all magic reward weights and `251` lines of teacher-BC/shaping code; pure on-policy PPO pushed `front_high` from `1.76 m/s` -> `2.66 m/s` (Upd 400) -> `3.81 m/s` (Upd 800) -> **`4.22 m/s` peak / `4.20 m/s` asymptote (`+122.8 m / 30.0 s`, `1.23 v_0`, `meanZ = 0.533 m`, `CoT = 1.05–1.11`, symmetric contra-lateral arm drive)** on `fp64` CPU free open floor **launched from dead-stop rest**, beating both cold-start (`3.72 m/s`) and warm-started (`3.99 m/s`) Warp-Bubble records!
 │    ├── 2.1g [NEXT — QUEUED, DO NOT RUN UNTIL REQUESTED] Re-Benchmark Other Modes & Bodies With Cleaned Pure `max(0, v) * gate` + Pure PPO:
 │    │        1. **Re-run `configs/queries/humanoid_priority_18.json` (`18` priority modes)** with cleaned pure `max(0, v) * gate` (`0` teacher BC, `0` `-25` fall cliff, `600–800+` updates) to measure speed/quality gains over the shaped+BC Wave-1 baseline (`1.76–2.15 m/s`) and check whether pure PPO cold-starts fragile balances (`handstand`, `headspin`) and `360°` spins cleanly without an Update-0 lookahead teacher.
 │    │        2. **Re-run `configs/queries/humanoid_wave2_18.json` (`18` modes) & complete `configs/queries/humanoid_wave3_18.json` -> full `192`-mode taxonomy (`configs/queries/modes_192_full_taxonomy.json`).**
 │    │        3. **Re-run cross-body, low-gravity & mass-scale suites (`scorpion_quad`, `triped_alien`, `snake`, `rover_open`, `humanoid_lunar_lowg`, `humanoid_titan_4m`, `humanoid_mini_24cm`)** under cleaned pure `max(0, v) * gate` to update their empirical top speeds.
 │    │        4. **Optional Speed-Limit Ablations on `front_high` (`Branch 2.1e`):** Test (a) posture-free `r = max(0, v)` (`gate === 1.0`) to find the body's global fastest gait, (b) decaying `log_std` / entropy bonus below `std = 0.64` for `4+ m/s` footfall precision, and (c) removing solver `action_smoothing = 0.55` (`~2.4 Hz` low-pass filter).
 │    ├── 2.1f [QUEUED] MoE Common Setup/Recovery & Transition Router + Standalone User Policy Exporter:
 │    │        - Train `1` Common Transition/Recovery Policy `pi_router(a | s, target_mode_k)` to bring any fallen or active state into Specialist `k`'s entry basin (`niche_gate_k >= 0.75`), then hand off to Specialist `k` (gives both stumble recovery & `Move A -> Move B` switching across `32..192+` specialists without `192x` duplicate recovery training)
 │    │        - Export standalone user-facing policy bundle/API (`action = policy.act(sensor_obs, mode_k, v_target)` with virtual free-floor `dx_b = 0, m_tilde = 1`) so users control their own robot directly without planner dependencies
 │    ├── 2.1e [QUEUED] Physical Speed Ceiling & "Weird Faster Gaits" Unconstrained Champion Tournament:
 │    │        - Seed a posture-free (`niche_gate === 1.0`) Open-Front Warp Bubble from *all* discovered gaits + broader `MJPC`/trajectory optimization so bipedal sprinting (`4.25 m/s`), 4-limb cheetah/handspring bounding, and diving vaults compete freely toward the actuator power/joint-velocity ceiling
 │    ├── 2.2 [PARKED] Phase-2 Efficiency (`CoT(v)`), Local Pain/Armor, Local Torque-Degrading Fatigue & Noise
 │    └── 2.3 [PARKED] Phase-3 True Physical Height-Bounded Hard Tubes (`highest_z <= H_max`, `highest_z >= H_min`)
 │             — revisit ONLY after unconstrained sustainable locomotion is mastered
 │
 ├── Branch 3 [Algorithmic Depth & Zero-Prior Exploration]: Search <-> RL Synergy, Scale-Free Craziness & Non-ML Graph Mastery
 │    ├── 3.1 [PARKED] AlphaGo / Expert Iteration (`pi_theta` closed-loop rollout + leaf `V_phi`, refine on winners)
 │    ├── 3.2 [PARKED] Full-Posture `State A <-> State B` RL conditioned on `(CoM*, R*, q*)`
 │    ├── 3.3 [PARKED] Pure Non-ML Dense-Hang Transition Atlas (no-release stiff pin `||F_pin|| -> 0`, APSP Ready selection)
 │    └── 3.4 [DONE] Modular Zero-Prior Scale-Free Exploration Suite (`queries/exploration_strategies.py` + `queries/ppo_solver.py` + `queries/run_modular.py`):
 │             - Decoupled `TaskPlugin` (`task_physics_jumps.py`, `task_locomotion.py`) x `ExplorationController` (`white`, `pink_adaptive`, `rnd_pink`, `levy_quench`, `layer_craziness`, `domino_diverse`).
 │             - **Acid Test A (`DONE`, `runs/humanoid_neck/exp_compare_jump01/`, `N = 1,344` worlds, `250` updates on `01_highest_point` tiptoe trap):** `white` froze at `1.180 m` until `Upd 920` (`1.388 m` at `Upd 1000`), whereas `pink_adaptive` (**`1.456 m`**), `domino_diverse` (**`1.449 m`** across `K = 4` distinct jump styles), `rnd_pink` (**`1.444 m`**), and `layer_craziness` (**`1.434 m`**) all broke `1.180 m` at **Update `30` (`30x` faster!)**; input-only `levy_quench` (`1.152 m`) proved input latent kicks require `1/f` motor pink noise or hidden-layer projection (`a_out` small-init diagnostic).
 │             - **Acid Test B (`DONE`, `runs/humanoid_neck/exp_unconstrained_loco/`, `500` updates on zero-prior `max v` with `gate === 1.0`):** `domino_diverse` (`K = 6`, repelled `b04 = 1.159 m/s` peak / `1.056 m/s` final seated crab-scoot, `b01 = 0.759 m/s` crab-bridge walk, `b03 = 0.554 m/s` prone crawl vs. greedy `b00 = 0.00–0.435 m/s`) outperformed `layer_craziness` (`K = 4`, `0.725 m/s` peak / `0.298 m/s` final) and exposed why pure action/layer craziness without equilibrium resets stays at `z ~ 0.18 m`: gravity drops an untrained standing body in `0.4 s` (`10 / 500` ticks), putting `98%` of state visitation on the floor unless branches anchor around self-discovered `Hang-and-Stand` (`F_ext === 0`) equilibria `(R_0, h_0)`.
 │
 ├── Branch 4 [Control Completeness & Extremes]: `7x7` Isolated Controls, `60 / 192` Discrete Taxonomy, Pure-Physics Jumps & Tricks
 │    ├── 4.1 [PARKED] Pure translation (`omega = 0`), pure 3-axis rotation (`v = 0`), `6x6` move+spin mixes, rapid stop to Ready
 │    ├── 4.1b [QUEUED] Discrete Chiral `60 -> 96 -> 192` Kinematic Taxonomy Atlas (Prune First, Master Populated Cells)
 │    ├── 4.2 [PARKED] Pass-Through Target Gates (`A -> pass M non-stop -> B`) for sharp turns, agility & directional striking
 │    └── 4.3 [DONE (`6`-Jump Pure-Physics Baseline, `1000` Updates)] Body-Blind `250 Hz` Substep Pure-Physics Jump Discovery (`queries/minimal_physics_jumps.py`, `runs/humanoid_neck/minimal_physics_jumps_6/`):
 │             - `fp64` CPU (`xfrc_applied === 0`, `0` tie-breakers): `01_highest_point = 1.388 m` (`1.456 m` in `250` upd with `pink_adaptive`), `02_highest_com = 1.045 m` (`1.059 m` peak, `+0.46 m` CoM rise via plyometric hop-squat-launch reaching `z_max = 1.692 m`!), `03_highest_lowest_point = 0.915 m` (`91.5 cm` horizontal mid-air tuck clearance), `04_longest_airborne_time = 0.672 s` (`0.676 s` peak), `05_farthest_airborne_com = 1.680 m` (`1.704 m` peak), `06_farthest_contact_gap = 1.811 m` (`1.51 L` true sandpit chasm with leg-tuck landing).
 │
 └── Branch 5 [Generality Proof]: Unmodified Transfer Across Morphologies, Gravities & `4,630x` Mass Scales
      └── 5.1 [DONE (Shaped+BC Baseline) -> QUEUED FOR PURE `max(0, v) * gate` RE-RUN IN `2.1g`] Unmodified `queries/minimal_se3_modes.py` mastered `33/36` humanoid modes (`Wave 1: 17/18`, `Wave 2: 16/18`), `scorpion_quad` (`4/6`, `2.35 m/s` tail-rotor tornado, `2.19 m/s` tail-somersaults, `1.41 m/s` inverted carapace gallop), `triped_alien` (`6/6` = `100%`, `11.79 rad/s` gyroscope dome spin, `1.01 m/s` inverted spire-down gallop), `snake` (`6/6` = `100%`, `1.25 m/s` S-wave, `0.81 m/s` sidewinding, `0.42 m/s` hoop somersaults), `rover_open` (`3/6`, honestly rejecting upside-down roof-driving & car somersaults), `humanoid_lunar_lowg` (`5/6` + `+25.84 m` aerial Gainer backflips, `2.72 m/s` lunar cartwheels), and `humanoid_titan_4m` (`4.0 m, 759 kg`, `4/6`, `3.14 m/s` front handsprings, `2.63 m/s` sprint); all queued in `Branch 2.1g` to be re-benchmarked under the cleaned pure `max(0, v) * gate` solver (`0` teacher BC, `0` `-25` fall cliff).
```
