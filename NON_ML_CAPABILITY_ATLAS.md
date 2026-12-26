# Non-ML Body-World Capability Atlas

A pure **physics + classical control + graph/spectral/information-theory** pipeline answering:

> *"Given an arbitrary body and world, find what the body can do in the world — with zero ML, zero DL, zero RL, and zero body-specific heuristics (no 'upright', 'head', or 'feet' priors)."*

All new code lives in three standalone files with zero edits to tracked repository files:
- [`non_ml_atlas_core.py`](file:///home/b/Desktop/project/test_robot_world/non_ml_atlas_core.py) — dimensional scaling, parameter registry, invariant descriptor `psi`, pain/fatigue/noise-gust physics, GPU `BatchedDialMPC`, Tarjan SCC, viability kernel, Floyd-Warshall APSP, exact Blahut-Arimoto empowerment, normalized-Laplacian spectral abstraction, and cycle extraction.
- [`discover_body_atlas.py`](file:///home/b/Desktop/project/test_robot_world/discover_body_atlas.py) — 4-stage checkpointed discovery pipeline (`smoke`, `medium`, `full` presets; live `highlights.npz`).
- [`render_non_ml_atlas.py`](file:///home/b/Desktop/project/test_robot_world/render_non_ml_atlas.py) — plots, MuJoCo offscreen filmstrips, H.264 MP4s, `watch.py --playable` NPZ bundles, and self-contained `atlas_explorer.html`.

---

## 1. Open-Source Ecosystem Survey (What Already Exists)

Before building this standalone pipeline, we surveyed existing robotics/planning libraries to avoid reinventing solved components and to see what gap remains:

| Library | Core Strength | What It Requires / Misses for Our Goal |
| :--- | :--- | :--- |
| **`google-deepmind/mujoco_mpc` (MJPC)** | Real-time CPU predictive sampling, iLQG, gradient shooting for MuJoCo | Task-specific hand-authored cost & mode specs; CPU-only single-task UI |
| **`LeCAR-Lab/dial-mpc`** | Diffusion-style annealed spline MPC (`Dial-MPC`) for legged control | Single-task tracking cost; assumes known gait/reference trajectory |
| **`vincekurtz/hydrax`** | GPU JAX/MJX sampling MPC (MPPI, Predictive Sampling, Dial-MPC) | Single-objective controller; no atlas discovery, graph, or noise hierarchy |
| **`loco-3d/crocoddyl`** | Pinocchio-based FDDP multi-contact optimal control | Requires known contact schedule / mode sequence and analytical derivatives |
| **`Drake` (GCS / IRIS)** | Convex-region graph planning & trajectory optimization | Works well for collision-free kinematics; hard for hybrid free-contact dynamics |
| **`OMPL`** | Geometric / kinodynamic sampling-based planners (RRT, PRM, EST) | Assumes steerability / low-dimensional state; struggles with underactuated dynamic contact |
| **`pyribs`** | Quality-Diversity archives (MAP-Elites, CMA-ME) | Requires user-specified behavioral descriptors and typically RL/ES evaluations |
| **`Genesis`** | Multi-physics GPU simulator (rigid, soft, fluid) | Simulation substrate; does not provide capability atlas discovery |

**Gap filled here:** Integrating zero-prior batched `MJWarp` Dial-MPC steering + unsupervised contact/altitude/Voronoi hub discovery + exact Blahut-Arimoto empowerment + spectral recursive abstraction + **Noise-Robustness Filtration Hierarchy** into one body-, world-, and task-agnostic pipeline.

---

## 2. Architecture & Mathematical Formulation

### 2.1 First-Principles Dimensional Scaling (`BodyPhysicalScale`)
Every body is introspected automatically from its MuJoCo model (`mass_kg`, `gravity`, `L_span`, `z_floor`, `nq`, `nv`, `act_dim`, `n_links`, `n_geoms`, `n_touch`):
- **Body weight:** $W_0 = M_{\text{body}} \cdot g$
- **Natural pendulum timescale:** $\tau_0 = \sqrt{L_{\text{span}} / g}$
- **Natural ballistic velocity:** $v_0 = \sqrt{g \cdot L_{\text{span}}}$
- **Derived horizons & tolerances:** `H_mpc = clip(round(3.3 * tau_0 / dt), 24, 36)`, `pos_tol = 0.042 * L_span`, `v_calm = 0.10 * v_0`, `hold_ticks = max(25, round(3.0 * tau_0 / dt))`, `tau_fat = 6.0 * tau_0`.

### 2.2 Translation- & Yaw-Invariant Posture Descriptor $\psi$
Computed identically on GPU and CPU (`2.545e-07` parity on `humanoid_neck`, `1.066e-07` on `snake`):
$$\psi = \big[\;\hat{g}_{\text{ego}} \in \mathbb{R}^3,\;\; \text{yaw\_aligned}(\mathbf{p}_k - \mathbf{p}_{\text{root}})/L_{\text{span}} \in \mathbb{R}^{3K},\;\; \tilde{\mathbf{q}}_{\text{jnt}} \in \mathbb{R}^A,\;\; 0.30\,\tilde{\mathbf{v}} \in \mathbb{R}^{6+A},\;\; 0.35\,\mathbf{c}_{\text{bin}} \in \mathbb{R}^{n_{\text{touch}}}\;\big]$$
Geometric posture subset $\psi_{\text{geom}}$ covers the first $g_{\text{end}} = 3 + 3K + A$ dimensions (excluding transient velocities and binary contact flicker during equilibrium verification).

### 2.3 Four-Stage Zero-ML Discovery Pipeline (`v2`)
1. **Stage 1 — Curiosity Hub Discovery + Stabilization + FPS:**
   - Auto-calibrates `voronoi_rad = 0.38 * median_pairwise_psi_dist(random_probe)` and `r_funnel = 0.85 * voronoi_rad`.
   - Settles Birth #0 (`Hub #0`) for 25 zero-action ticks so resting contacts are real (never a mid-air spawn).
   - Runs **4-way body-agnostic curiosity beams** (`37.5%` unpinned altitude, `25%` 3D puppet reach, `18.75%` Voronoi posture novelty, `18.75%` contact-mode Hamming novelty) from frontier-selected sources (`25%` Birth #0, `50%` highest frontier score `2.2*(CoM_z/L) + 0.45*min_d - 0.40*visits`, `25%` uniform random).
   - Warm-starts closed-loop stabilization (`U_stab = U_mean.clone()`, `replan_every = 2`) targeting zero-velocity geometric posture + CoM altitude.
   - Runs all `n_waves` into a pool, then performs deterministic **Farthest-Point Sampling (FPS)** in `[\psi_{\text{geom}}, 3.0 \cdot \text{CoM}_z / L_{\text{span}}]` seeded with `[#0, argmax(CoM_z)]`.
2. **Stage 2 — Directed Transition Graph (Zero-Teleport CPU Verified):**
   - For each hub, attempts `k-NN` (in potential-augmented posture space) plus `curiosity_edges` long jumps (always including at least one top-4 highest-`CoM_z` hub), with `Dial-MPC` steering under z-scored MPPI softmax (`temp_z = 0.25`) and sanity guards rejecting NaNs, tunneling (`min_body_z < z_floor - 0.015`), and solver explosions (`root_spd > 10 * v_0`).
3. **Stage 3 — 8 Guinness / Olympic / Red-Bull Extremes + Storm Shield Comparison:**
   - `high_jump_airborne`, `high_reach_peak`, `sprint_distance`, `acrobatic_flip_trick`, `breakdance_yaw_spin`, `inverted_handstand` (body-agnostic elevated alternative equilibrium far from highest-`CoM_z` hub), `limbo_low_crawl`, and `storm_pain_shield` (planned inside a dedicated `sigma = 0.55` storm batch) vs. `naive_stand_in_storm` baseline.
4. **Stage 4 — Noise-Robustness Filtration, Information Theory, Abstraction & 0-TP Journeys:**
   - **4A Hub Survival:** Warm-shifted closed-loop GPU MPPI (`S_h = 64` full / `32` medium, `replan_every = 2`, persistent `U_mean_m`) across `sigma in [0.00, 0.05, 0.15, 0.30, 0.55]` (motor tremor `0.45 * sigma` + impulsive gusts at `p_gust = 0.20`, linear `0.55 * sigma * v_0`, angular `0.85 * sigma / tau_0`). Evaluates tail 12-tick geometric & CoM stability without penalizing single transient spikes.
   - **4B Edge Survival:** Evaluates **all** verified Stage 2 edges (no cap!) across every `sigma > 0` via open-loop action replay under noise/gusts (a conservative lower bound on closed-loop edge robustness).
   - **4C Structural Analysis:** Iterative Tarjan SCC, viability kernel pruning, 3-metric Floyd-Warshall APSP (`time_s`, `energy_fatigue`, `risk_pain`), **exact Blahut-Arimoto Shannon channel capacity $\mathcal{E}_\sigma(u)$ in bits** (with explicit collapse `FAIL_SINK`), normalized-Laplacian spectral recursive coarsening (`Micro-Hubs -> Metastable Basins -> Macro-Capabilities`), and elementary gait/trick cycle extraction.
   - **4D Composed Journeys:** 6 continuous 0-teleport multi-hop CPU journeys from Birth #0 (`fastest_apsp`, `safest_apsp`, `roundtrip`, `gait_cycle x2`, `trick_cycle + recovery`, and `Calm -> Storm(0.55) Escape`).

---

## 3. Complete Parameter & Magic-Number Audit Registry

Exported from [`atlas_non_ml/humanoid_neck/parameter_registry.json`](file:///home/b/Desktop/project/test_robot_world/atlas_non_ml/humanoid_neck/parameter_registry.json) (values shown for `humanoid_neck`):

| Symbol | Value | Unit | Category | Formula / Origin | Meaning | Cleanup Note |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `tau_0` | `0.3493` | s | `first_principles` | `sqrt(L_span / g)` | Natural inverted-pendulum timescale | Exact dimensional analysis; zero magic constants. |
| `v_0` | `3.4268` | m/s | `first_principles` | `sqrt(g * L_span)` | Natural ballistic velocity scale | Exact dimensional analysis; zero magic constants. |
| `W_0` | `201.105` | N | `first_principles` | `M_body * g` | Body weight normalizing contact forces & pain | Exact physics from MuJoCo model masses. |
| `H_mpc` | `29` | ticks | `semi_principled` | `clip(round(3.3 * tau_0 / dt), 24, 36)` | Dial-MPC planning horizon (`~1.16 s`) | `3.3*tau_0` covers fall+recovery; `[24,36]` compute caps. |
| `K_knots` | `7` | knots | `heuristic_magic_number` | `7` | Linear spline knots over `H_mpc` | Later derive from actuator bandwidth / Nyquist rate. |
| `pos_tol` | `0.0503` | m | `semi_principled` | `0.042 * L_span` | Spatial target hold tolerance (`~5 cm`) | `0.042` matches earlier `5 cm` benchmark. |
| `v_calm` | `0.3427` | m/s | `semi_principled` | `0.10 * v_0` | Calm hold velocity threshold | Dimensionless fraction `0.10` of ballistic speed. |
| `hold_ticks` | `26` | ticks | `semi_principled` | `max(25, round(3.0 * tau_0 / dt))` | Settle/hold duration (`~1.04 s`) | `3` pendulum fall times. |
| `tau_fat` | `2.0959` | s | `heuristic_magic_number` | `6.0 * tau_0` | Fatigue leaky-integrator time constant | Replace with thermal/muscle model if available. |
| `psi_vel_weight` | `0.30` | dimless | `heuristic_magic_number` | `0.30` | Velocity weight in descriptor `psi` | Prioritizes static posture over transient speed; sweep TBD. |
| `psi_contact_weight` | `0.35` | dimless | `heuristic_magic_number` | `0.35` | Binary contact-mode weight in `psi` | Separates contact topologies. |
| `contact_thresh_ratio` | `0.05` | F / W_0 | `heuristic_magic_number` | `touch > 0.05 * W_0` | Active physical contact threshold | Rejects grazing noise; link to sensor noise floor later. |
| `voronoi_rad` | `1.3504` | psi_dist | `auto_calibrated` | `0.38 * median_pairwise_psi_dist(probe)` | Min hub separation | `0.38` sets atlas resolution; scale-free across bodies. |
| `r_funnel` | `1.1478` | psi_dist | `auto_calibrated` | `0.85 * voronoi_rad` | Capture basin radius for edge success | Slightly tighter than `voronoi_rad`. |
| `mpc_cost_temp` | `0.25` | z_score | `semi_principled` | `softmax(-z_scored_cost / 0.25)` | MPPI softmax temperature | Z-scoring removes task scale sensitivity. |
| `noise_levels` | `[0.0, 0.05, 0.15, 0.3, 0.55]` | sigma | `heuristic_magic_number` | explicit sweep | 5-level noise/gust hierarchy | Deterministic (`0`) to severe storm (`0.55`). |
| `motor_noise_scale` | `0.45` | act/sigma | `heuristic_magic_number` | `0.45 * sigma` | Action tremor amplitude per `sigma` | At `0.55`, tremor std `~0.25` full range. |
| `p_gust` | `0.20` | prob/tick | `heuristic_magic_number` | `0.20 (sigma > 0)` | Impulsive push/shake probability | `~5` impulses/s at `25 Hz`. |
| `gust_lin_scale` | `0.55` | v_0/sigma | `semi_principled` | `0.55 * sigma * v_0` | Linear horizontal gust velocity scale | Normalized by ballistic `v_0`. |
| `gust_ang_scale` | `0.85` | (1/tau_0)/sigma | `semi_principled` | `0.85 * sigma / tau_0` | Angular gust velocity scale | Normalized by `1 / tau_0`. |
| `hub_survive_thresh` | `0.70` | prob | `heuristic_magic_number` | `survive_rate >= 0.70` | Hub survival membership threshold | Defines filtration level membership. |
| `edge_survive_thresh` | `0.60` | prob | `heuristic_magic_number` | `p_succ >= 0.60` | Deterministic viable graph edge cutoff | Full continuous `p_succ` still enters Blahut-Arimoto. |
| `curiosity_mix_4way` | `[0.375, 0.25, 0.1875, 0.1875]` | frac | `heuristic_magic_number` | `alt / puppet / voronoi / contact` | Stage 1 v2 4-way beam allocation | Unpinned altitude unlocks vertical equilibria. |
| `fps_potential_weight` | `3.0` | psi/(z/L) | `semi_principled` | `[psi_geom, 3.0 * com_z / L_span]` | Gravitational potential weight in FPS | Balances posture diversity vs height diversity. |
| `glitch_root_spd_mult` | `10.0` | v_0 | `semi_principled` | `root_spd > 10.0 * v_0` | Explosion sanity guard | `~34 m/s` on `humanoid_neck`. |
| `glitch_min_z_margin` | `-0.015` | m | `heuristic_magic_number` | `min_body_z < z_floor - 0.015` | Tunneling guard | Allows mild MuJoCo soft-contact deflection. |

---

## 4. What We Learned & Iterated (`v1` vs `v2`)

Auditing `v1` (`atlas_non_ml/humanoid_neck_v1_floor60/`) exposed three concrete flaws that we fixed in `v2`:

| Metric / Finding | `humanoid_neck` `v1` (Floor-Saturated) | `humanoid_neck` `v2` (Unpinned Altitude + Full-Edge) |
| :--- | :--- | :--- |
| **Stage 1 Pool / Hubs** | Stopped early Wave 7 (`60` hubs, `max_com_z = 0.222 m`, `max_geom_z = 0.604 m`) | All `12` waves → `pool = 137` (`137/137` stable, `65` contacts) → FPS `56` hubs (**`max_com_z = 0.317 m`**, **`max_geom_z = 0.853 m`**) |
| **Stage 4B Edge Stress-Test** | Capped at `64/688` edges → artificial `sigma=0.05` cliff (`SCC 60→3`, `Emp 3.91→2.00`) | **All `461/461` edges tested** → smooth monotonic curve (`SCC 55→55→55→53→15`, `Emp 3.58→3.58→3.49→3.24→2.13`) |
| **Stage 4A Stabilization** | 1-shot 16-spline argmin every 5 ticks (`0/60` hubs at `sigma=0.55`, `mean_com_z=0.0`) | Warm-shifted 64-spline MPPI every 2 ticks (`12/56` hubs at `sigma=0.55`, monotonic `wCoM 0.135→0.124 m`) |
| **`inverted_handstand` Peak** | `CoM = 0.343 m`, `peakG = 0.708 m` | **`CoM = 0.410 m`, `peakG = 0.936 m`** |
| **`limbo_low_crawl` Pain / Ceiling** | `peakG = 0.567 m`, `pain = 0.44` | **`peakG = 0.495 m`, `pain = 0.14`** |
| **Storm Shield vs Naive Stand (`0.55`)** | `0.44` vs `0.79` pain (`44%` reduction) | **`0.44` vs `0.89` pain (`51%` reduction)** |

**Honest limitation remaining:** Pure blind exploration (with zero upright/head-height heuristic) discovered a calm vertical one-leg-up headstand/shoulder-bridge (`Hub #1`, `CoM = 0.317 m`, `peakG = 0.853 m`, reached from Birth #0 in `2.9 s` at **`0.00` pain**) and pressed up into a `0.410 m` handstand, **but still did not spontaneously discover the `0.63–0.68 m` bipedal stand** proven feasible by our earlier `mjpc_dial_mpc_test.py` (`3.28 s` stand) and `mjpc_reach_any.py` (`5.28 s` stand) runs. That shows the exact boundary between *unbiased whole-body equilibrium discovery* and *sustained high-CoM bipedal balancing* (which requires either longer vertical shooting horizons or a higher-altitude frontier objective).

---

## 5. Empirical Results — `humanoid_neck` `v2` (Full Preset)

- **Wall time:** `9,293.1 s` (`2h 35m 08s`) | **GPU/CPU 1-step parity:** `2.545e-07` | **Scale:** `M = 20.50 kg`, `L = 1.197 m`, `tau_0 = 0.349 s`, `v_0 = 3.427 m/s`, `H_mpc = 29`, `voronoi_rad = 1.350`, `r_funnel = 1.148`.
- **Stage 1:** `137` stabilized pool hubs (`65` contact modes) → FPS `56` hubs (`56/56` hold-stable, `31` contact modes, `maxCoM = 0.317 m`, `maxG = 0.853 m`).
- **Stage 2:** `461 / 616` verified directed edges (`74.8%` success rate), `SCCs = [55, 1]`, `viability_kernel = 56/56`, `cycles = 8,521`, spectral abstraction `56 → 10 Basins → 4 Macros`, top empowerment hub `#48` (`3.585` bits).

### 5.1 Noise-Robustness Filtration Hierarchy (`humanoid_neck` `v2`)

| `sigma` | Surviving Hubs (`>=0.70`) | Surviving Edges (`>=0.60`) | Viability Kernel | Largest SCC | Mean Emp (bits) | Max Emp (bits) | Survival-Weighted `CoM_z` | Mean Hub Pain |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0.00` | `56 / 56` | `461 / 461` | `56` | `55` | `3.187` | `3.585` | `0.1352 m` | `0.0006` |
| `0.05` | `56 / 56` | `459 / 461` | `56` | `55` | `3.178` | `3.585` | `0.1352 m` | `0.0008` |
| `0.15` | `56 / 56` | `440 / 461` | `56` | `55` | `3.069` | `3.492` | `0.1351 m` | `0.0465` |
| `0.30` | `46 / 56` | `373 / 461` | `56` | `53` | `2.721` | `3.245` | `0.1304 m` | `0.2185` |
| `0.55` | `12 / 56` | `132 / 461` | `49` | `15` | `1.507` | `2.133` | `0.1239 m` | `0.5476` |

### 5.2 Extremes & Storm Protection (`humanoid_neck` `v2`, `T = 200` ticks = `8.0 s`)

| Extreme | Src Hub | Peak `CoM_z` | Airborne Ticks | Peak Geom `Z` | Max Disp | Cum Flip | Cum Yaw | Mean Pain | `min_body_z` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `high_jump_airborne` | `#01` | `0.354 m` | `16` (`0.64 s`) | `0.842 m` | `0.40 m` | `393°` | `397°` | `0.03` | `+0.0377 m` |
| `high_reach_peak` | `#01` | `0.329 m` | `0` | **`0.970 m`** | `0.21 m` | `239°` | `141°` | **`0.00`** | `+0.0418 m` |
| `sprint_distance` | `#01` | `0.314 m` | `7` | `0.843 m` | **`6.04 m`** | `634°` | `1,134°` | `0.46` | `+0.0306 m` |
| `acrobatic_flip_trick` | `#00` | `0.204 m` | **`39` (`1.56 s`)** | `0.645 m` | `0.38 m` | **`1,032°`** | `534°` | `0.08` | `+0.0310 m` |
| `breakdance_yaw_spin` | `#02` | `0.201 m` | `3` | `0.444 m` | `0.44 m` | `464°` | **`2,487°`** | `0.36` | `+0.0352 m` |
| `inverted_handstand` | `#01` | **`0.410 m`** | `0` | `0.936 m` | `0.22 m` | `455°` | `239°` | `0.16` | `+0.0401 m` |
| `limbo_low_crawl` | `#02` | `0.252 m` | `1` | `0.495 m` | `3.51 m` | `534°` | `623°` | `0.14` | `+0.0297 m` |
| **`storm_pain_shield`** (`σ=0.55`) | `#00` | `0.320 m` | `36` | `0.617 m` | `3.07 m` | `670°` | `811°` | **`0.44`** | `+0.0314 m` |
| `naive_stand_in_storm` (`σ=0.55`) | `#01` | `0.404 m` | `69` | `0.832 m` | `4.88 m` | `701°` | `661°` | `0.89` | `+0.0319 m` |

### 5.3 Continuous 0-Teleport Multi-Hop CPU Journeys (`humanoid_neck` `v2`)

| Journey | Path | Duration | Mean Pain | Max Pain |
| :--- | :--- | :--- | :--- | :--- |
| `#0 fastest_apsp` | `[0, 39, 1]` | `73` ticks (`2.9 s`) | **`0.00`** | **`0.00`** |
| `#1 safest_apsp` | `[0, 39, 1]` | `73` ticks (`2.9 s`) | **`0.00`** | **`0.00`** |
| `#2 roundtrip` | `[0, 39, 0]` | `71` ticks (`2.8 s`) | `0.13` | `4.04` |
| `#3 gait_cycle x2` | `[0, 34, 31, 0, 34, 31, 0]` | `169` ticks (`6.8 s`) | `0.37` | `15.00` |
| `#4 trick_cycle + recovery` | `[0, 45, 2, 9, 55, 20, 22, 2]` | `301` ticks (`12.0 s`) | `0.09` | `15.00` |
| `#5 storm_escape` (`0 → 0.55`) | `[0, 39, 1, 54, 2, 7]` | `182` ticks (`7.3 s`) | `0.36` | `15.00` |

---

## 6. Cross-Morphology Validation — `snake` `v2` (Medium Preset)

Identical code, zero morphology-specific edits (`--robot snake --action-smoothing 0.35 --preset medium`).

- **Wall time:** `1,325.5 s` (`22m 06s`) | **GPU/CPU 1-step parity:** `1.066e-07` | **Scale:** `M = 4.03 kg`, `L = 0.912 m`, `tau_0 = 0.305 s`, `v_0 = 2.991 m/s`, `H_mpc = 25`, `voronoi_rad = 1.084`, `r_funnel = 0.921`.
- **Graph:** `pool = 90` (`49` contacts) → FPS `32` hubs (`32/32` stable, `26` contacts, `maxCoM = 0.223 m`, `maxG = 0.509 m`); **`307 / 320` verified edges (`95.9%`)**; **`1` giant SCC (`32/32`)**; viability `32/32`; `cycles = 13,459`; spectral `32 → 6 Basins → 3 Macros`.
- **Physics sanity:** Every extreme run stayed strictly above the floor (`min_body_z` from `+0.0128 m` to `+0.0265 m`, zero tunneling).

### 6.1 Noise-Robustness Filtration Hierarchy (`snake` `v2`)

| `sigma` | Surviving Hubs (`>=0.70`) | Surviving Edges (`>=0.60`) | Viability Kernel | Largest SCC | Mean Emp (bits) | Max Emp (bits) | Survival-Weighted `CoM_z` | Mean Hub Pain |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0.00` | `27 / 32` | `307 / 307` | `32` | `32` | `3.403` | `3.459` | `0.0625 m` | `0.0053` |
| `0.05` | `26 / 32` | `245 / 307` | `32` | `30` | `3.165` | `3.459` | `0.0618 m` | `0.0183` |
| `0.15` | `25 / 32` | `220 / 307` | `32` | `27` | `2.830` | `3.170` | `0.0602 m` | `0.0840` |
| `0.30` | `22 / 32` | `179 / 307` | `32` | `26` | `2.280` | `2.849` | `0.0597 m` | `0.2899` |
| `0.55` | `11 / 32` | `51 / 307` | `28` | `15` | `1.379` | `1.907` | `0.0593 m` | `0.5814` |

### 6.2 Extremes Highlights (`snake` `v2`)
- **Cobra tail-balance (`high_reach_peak`):** **`peakG = 0.921 m`** (`1.01 * L_span`), `peakCoM = 0.530 m`, `pain = 0.17`.
- **`inverted_handstand`:** **`peakG = 0.921 m`**, `peakCoM = 0.470 m`, `pain = 0.42`.
- **`sprint_distance`:** `6.05 m` (`pain = 0.73`).
- **`limbo_low_crawl`:** **`6.06 m`**, **`peakG = 0.257 m` (`<= 0.30 * L`)**, `pain = 0.32`.
- **`breakdance_yaw_spin`:** **`3,348°`**, `pain = 0.87`.
- **Storm comparison:** `storm_pain_shield` (`0.71`) vs `naive_stand_in_storm` (`0.72`) are nearly tied on the light `4 kg` snake because impulsive gusts toss it regardless of posture (contrast with the `20.5 kg` humanoid where tucking cut pain by `51%`).

---

## 7. Interactive Outputs & Replay Commands

### Generated Artifacts
- **`humanoid_neck` `v2`:** [atlas_explorer.html](file:///home/b/Desktop/project/test_robot_world/atlas_non_ml/humanoid_neck/atlas_explorer.html), [state_transition_graph.png](file:///home/b/Desktop/project/test_robot_world/atlas_non_ml/humanoid_neck/state_transition_graph.png), [noise_hierarchy_and_empowerment.png](file:///home/b/Desktop/project/test_robot_world/atlas_non_ml/humanoid_neck/noise_hierarchy_and_empowerment.png), [recursive_abstraction_map.png](file:///home/b/Desktop/project/test_robot_world/atlas_non_ml/humanoid_neck/recursive_abstraction_map.png), [extremes_and_tricks_filmstrip.png](file:///home/b/Desktop/project/test_robot_world/atlas_non_ml/humanoid_neck/extremes_and_tricks_filmstrip.png), [composed_journeys_filmstrip.png](file:///home/b/Desktop/project/test_robot_world/atlas_non_ml/humanoid_neck/composed_journeys_filmstrip.png), plus H.264 MP4s in `atlas_non_ml/humanoid_neck/videos/`.
- **`snake` `v2`:** [atlas_explorer.html](file:///home/b/Desktop/project/test_robot_world/atlas_non_ml/snake/atlas_explorer.html), [state_transition_graph.png](file:///home/b/Desktop/project/test_robot_world/atlas_non_ml/snake/state_transition_graph.png), [noise_hierarchy_and_empowerment.png](file:///home/b/Desktop/project/test_robot_world/atlas_non_ml/snake/noise_hierarchy_and_empowerment.png), [recursive_abstraction_map.png](file:///home/b/Desktop/project/test_robot_world/atlas_non_ml/snake/recursive_abstraction_map.png), [extremes_and_tricks_filmstrip.png](file:///home/b/Desktop/project/test_robot_world/atlas_non_ml/snake/extremes_and_tricks_filmstrip.png), [composed_journeys_filmstrip.png](file:///home/b/Desktop/project/test_robot_world/atlas_non_ml/snake/composed_journeys_filmstrip.png).
- **`humanoid_neck` `v1` baseline archive:** [atlas_non_ml/humanoid_neck_v1_floor60](file:///home/b/Desktop/project/test_robot_world/atlas_non_ml/humanoid_neck_v1_floor60).

### 3D MuJoCo Replay (`watch.py`)
```bash
# Play humanoid_neck v2 extremes & storm shield comparison
.venv/bin/python watch.py --playable atlas_non_ml/humanoid_neck/highlights_extremes_and_tricks.npz --chronological

# Play humanoid_neck v2 continuous 0-teleport multi-hop journeys
.venv/bin/python watch.py --playable atlas_non_ml/humanoid_neck/highlights_composed_journeys.npz --chronological

# Browse humanoid_neck v2 hubs sorted by storm survival (sigma = 0.55)
.venv/bin/python watch.py --playable atlas_non_ml/humanoid_neck/highlights_hubs_by_noise.npz --chronological

# Play snake v2 extremes & composed journeys
.venv/bin/python watch.py --playable atlas_non_ml/snake/highlights_extremes_and_tricks.npz --chronological
.venv/bin/python watch.py --playable atlas_non_ml/snake/highlights_composed_journeys.npz --chronological
```

### Reproduce from Scratch
```bash
# Full humanoid_neck v2 atlas + render
.venv/bin/python discover_body_atlas.py --robot humanoid_neck --preset full --save-dir atlas_non_ml/humanoid_neck --resume
.venv/bin/python render_non_ml_atlas.py --save-dir atlas_non_ml/humanoid_neck

# Cross-morphology snake v2 atlas + render
.venv/bin/python discover_body_atlas.py --robot snake --action-smoothing 0.35 --preset medium --save-dir atlas_non_ml/snake --resume
.venv/bin/python render_non_ml_atlas.py --save-dir atlas_non_ml/snake
```
