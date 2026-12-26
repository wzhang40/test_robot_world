# Natural Capability Discovery & Closed-Loop SE(3) Control

## 1. Problem Statement & Core Design Philosophy

Given an **arbitrary robot body** (arbitrary kinematic tree, actuator layout, and mass distribution) and an **arbitrary 3D world** (flat ground, obstacles, caves, `0-g`, or non-uniform gravity $g(x, t)$), our goal is twofold:

1. **Automatically discover what the body can physically do in the world** — spanning quiet multi-contact and narrow-support balances (two-foot standing, one-foot martial-arts stances, inverted headstands/handstands on a weak neck), dynamic transitions (supine-to-tall-stand, supine-to-headstand), airborne jumps/leaps with controlled landings, fast locomotion (upright running/striding and ground tumbling/rolling), and intrinsic multi-axis acrobatic spins/flips with controlled stillness arrest.
2. **Distill and generalize these capabilities into a single fast (`~0.2 ms`) closed-loop neural controller** (`SE3MultiGeomActorCritic`) that maps intrinsic `SE(3)` body-frame proprioception + an arbitrary `(body_geom, 3D target)` goal directly to motor commands, without privilege to any body part (`r_hand`, `"head"`, `"feet"`), resting supine pose, or global `+z` axis.

### Non-Negotiable Invariants
- **Strict Unassisted Physics (`xfrc_applied === 0`) & Substep First-Law Work-Energy Conservation:** Every archived skill, every evaluation clip, and every RL step is re-verified substep-by-substep (`250 Hz`, $\delta t = 4\text{ ms}$) in `fp64` CPU MuJoCo (`BlindRobotEnv`) with `max(|data.xfrc_applied|) == 0.0`, **First-Law Thermodynamic Work-Energy Conservation** ($\Delta(E_{\text{pot}} + E_{\text{kin}}) - W_{\text{act}}^{\text{bound}} \le 0.015\,E_{\text{scale}}$ per substep, $\le 0.06\,E_{\text{scale}}$ cumulative), all-contact (world **and** self-collision) penetration `<= 2.5 cm` (typical observed penetration on top jumps/stands is `0.18–0.39 cm`), and whole-body CoM acceleration `<= 6.2 G`. Across all `108` archived `humanoid_neck` skills (`114,480` substeps), `100%` satisfy substep energy conservation with maximum non-actuator residual `0.60 J` (`95th percentile = 0.20 J`, `< 0.17%` of $E_{\text{scale}}$).
- **100% Body- & Coordinate-Axis-Agnostic Formulation:**
  - All $G$ physical collision geoms on the robot are treated symmetrically (`G = 15` on `humanoid_neck`, `G = 9` on `snake`).
  - No `"upright"` vector, `"head"`, `"foot"`, or `+z` axis is ever hardcoded. At startup, `infer_coord_free_workspace_frame` reads initial 3D world contact normals to infer a local surface normal $\hat{n}_0$ and tangent basis $(\hat{t}_1, \hat{t}_2)$ (falling back automatically to an isotropic 3D frame in `0-g`). Intrinsic spin/flip axes $(\hat{e}_1, \hat{e}_2, \hat{e}_3)$ are simply the bolted root body's own local frame axes.
- **Immediate Live Visibility & Resumable Anytime (`--resume`):**
  - Zero upfront 15-minute blocking precomputation. [natural_discovery_engine.py](file:///home/b/Desktop/project/test_robot_world/natural_discovery_engine.py) writes `latest.pt`, `checkpoint_resume.pt`, and `visual_round_00.png` within `2 seconds` of launch, and atomically updates all checkpoints, playable `.npz` bundles, `DISCOVERY_REPORT.json`, and offscreen multi-frame visual audit sheets (`visual_round_XX.png`) at the end of every ~5–8 minute interleaved round.
- **Visual Ground-Truth Auditing (`MUJOCO_GL=egl`):**
  - Scalar rewards and minimum-distance numbers can hide L-sit local optima, frozen policies, or contact glitches. Every round automatically renders multi-frame RGB filmstrips across every skill category plus live closed-loop policy trials so behavior is inspected visually.

---

## 2. Quick-Start Commands (Watch Live, Replay Skills, Stop & Resume)

### A. Watch the Closed-Loop Neural Policy Live (`xfrc_applied === 0`)
Spawns uniformly at random across discovered balanced postures (`Hang-and-Stand` & steady `UnassistedRise` holds) and commands uniformly sampled `(body_geom, 3D target)` goals, hot-reloading `latest.pt` automatically whenever training saves a new round:
```bash
# Humanoid with weak neck (15 geoms, 18 actuators)
.venv/bin/python watch_hang_rl.py --checkpoint checkpoints_natural_discovery/latest.pt

# Snake (9 geoms, 8 actuators — exact same unmodified viewer & network architecture)
.venv/bin/python watch_hang_rl.py --checkpoint checkpoints_natural_discovery_snake/latest.pt
```

### B. Watch Curated `fp64`-CPU-Verified Unassisted (`F_ext = 0`) Extreme Moves
```bash
# Humanoid discovered capabilities (2-foot & 1-foot stands, hands-free headstands, 67.7 cm jump-to-headstand, 6.52 m upright stride, 1185 deg spins)
.venv/bin/python watch.py --playable checkpoints_natural_discovery/discovered_skills_playable.npz

# Closed-loop neural policy evaluation clips (fp64 CPU, F_ext = 0)
.venv/bin/python watch.py --playable checkpoints_natural_discovery/live_policy_playable.npz

# Earlier 299-clip & 30-clip zero-force perturbation bank showcase
.venv/bin/python watch.py --playable zero_force_bank_1L/training_set_showcase_playable.npz
```

### C. Stop Anytime (`Ctrl+C`) and Resume With Zero Lost Progress
```bash
# Resume humanoid_neck discovery + closed-loop RL for N more rounds
.venv/bin/python natural_discovery_engine.py \
  --robot humanoid_neck \
  --rounds 4 \
  --ppo-updates-per-round 70 \
  --resume \
  --save-dir checkpoints_natural_discovery

# Run or resume on any other robot morphology (e.g. snake, rover) unmodified
.venv/bin/python natural_discovery_engine.py \
  --robot snake \
  --rounds 4 \
  --ppo-updates-per-round 45 \
  --resume \
  --save-dir checkpoints_natural_discovery_snake
```

---

## 3. Architecture: How Discovery and Closed-Loop RL Reinforce Each Other

Each round of [natural_discovery_engine.py](file:///home/b/Desktop/project/test_robot_world/natural_discovery_engine.py) executes three interleaved phases on GPU (`UniversalMjWarpEnv`, `N = 8,192` parallel MuJoCo Warp worlds) + authoritative `fp64` CPU verification:

### Phase 1: Multi-Geom `Hang-and-Stand → F_ext === 0` Balance Wave (`16 jobs × S = 512 splines`)
- Supports **per-world arbitrary `(hang_mj_gid, hang_mj_bid, target_xyz)`** at `250 Hz` inside a captured Warp CUDA Graph (`MultiGeomVirtualHangerGpuStepper` in [general_hang_rl_core.py](file:///home/b/Desktop/project/test_robot_world/general_hang_rl_core.py), verified to `6.13e-7` GPU/CPU `qpos` parity).
- Half of the 16 parallel probes test all 6 orthogonal `SO(3)` cube-face root orientations (`make_cube_face_hang_seed`) across diverse geoms and elevations; the other half continue from existing elevated postures (`make_continuation_hang_seed`).
- A virtual 3D spring-damper assists for `anneal_ticks = 62` (`2.48 s`) with cosine-annealed force cap $F_{\text{cap}}(t) \to 0$, followed by `zero_ticks = 56` (`2.24 s`) of **strict `xfrc_applied === 0`**.
- **Acceptance filter (`fp64` CPU):** Must hold `dist <= pos_tol`, `v_part <= 0.25 m/s`, and 3D whole-body RMS geom speed $v_{\text{body}} = \sqrt{\frac{1}{G}\sum_{g=1}^G \|v_g\|^2} \le 0.22\text{ m/s}$ continuously for `>= 40` zero-force ticks (`1.60 s`) with non-increasing tail drift (`<= +4.5 mm`).

### Phase 2: Unassisted (`F_ext === 0` from `t = 0`) Dynamic Extreme & Transition Wave (`16 probes × S = 512 splines`)
Runs 100% unassisted GPU Dial-MPC (`fast_plan_step_unassisted`, `xfrc_applied === 0` at every substep) across 5 intrinsic, coordinate-free capability modes:
1. **`MODE_RISE` (`EXTREME_STAND_OR_INVERT`):** Maximizes whole-body + arbitrary-part elevation along $\hat{n}_0$ (`3.2 * com_elev + 1.8 * part_elev` + calm terminal bonus) with unconstrained tangential foot/hand placement. Naturally discovers supine-to-two-foot standing, one-foot standing with overhead arm reach (`1.33 m`), and hands-free vertical headstands (`con = 1`).
2. **`MODE_JUMP` (`AIRBORNE_LEAP`):** Maximizes true zero-contact flight (`touch_sum == 0` and minimum whole-body surface clearance `> 1.5 cm`) + CoM apex during the first `70%` of the horizon, then switches to calm elevated landing (`3.2 * com_elev - 0.55 * v_body`) in the final `30%`.
3. **`MODE_SPRINT` (`FAST_LOCOMOTION` / `UprightStride`):** Maximizes 3D CoM velocity along tangential directions $\pm\hat{t}_1, \pm\hat{t}_2$, testing both ground starts (discovering fast parkour tumbling/rolling) and elevated starts with coordinate-free CoM-elevation retention (discovering `6.52 m` / `1.54 m/s` upright running strides).
4. **`MODE_SPIN` (`ACROBATIC_SPIN_OR_FLIP`):** Maximizes angular velocity around each bolted root-frame axis $e_k \in \{0, 1, 2\}$ for the first `65%` of ticks, then commands strict whole-body stillness arrest (`-1.2 * v_body - 0.4 * ||w||`) in the final `35%`.
5. **`MODE_POINT` (`POINT_TRANSITION`):** Seeds `25%` of candidate splines around the **learned closed-loop neural policy's deterministic rollout** (`Policy → Discovery` acceleration) to solve point-to-point holds across postures.

### Phase 3: Pure Closed-Loop GPU-PPO With Backward-Chaining Waypoints & Adaptive Goal Radius
- **Bolted-Root-Frame `SE(3)` Observation (`SE3MultiGeomActorCritic`):** Uses only root-local 3D positions & velocities of all $G$ geoms, root-local angular velocity, joint positions/velocities, touch sensors, previous smoothed action, 1-hot active geom selector, and root-local 3D target vector $\Delta p_{\text{local}} = R_{\text{root}}^\top (p^* - p_g)$ (`obs_dim = 187` on `humanoid_neck`, `113` on `snake`; `9.89e-6` GPU/CPU parity). Zero global coordinates or world axes enter the actor or critic!
- **Inverse-Density Posture + Waypoint Resets (`Discovery → Policy`):**
  - Resets sample from `posture_bank` weighted by coordinate-free inverse crowd density $w_i \propto 1/\rho_i$ in $SO(3)_{\text{root}} \times \mathbb{R}^{3G}$ so rare bipedal stands and inverted headstands are never drowned out by redundant ground poses.
  - Every verified `EXTREME_STAND_OR_INVERT` and `POINT_TRANSITION` trajectory automatically contributes its steady end-state **plus two mid-trajectory backward-chaining states (`35%` and `68%`)** pointed at the skill's final elevated target `(g_goal, p_goal)`. Pure PPO thus learns backward along physical trajectories (`crouch → stand`, `kip → crouch → stand`, `supine → kip`) with **zero Behavioral Cloning (BC) freezing loss**.
- **Adaptive-to-Full Goal Radius (`r_goal: 0.26 L → NAIVE_FULL`):**
  - `28%` of resets (and mid-rise waypoints) command active local balance / chaining targets (`1.5–8.0 cm` 3D offsets around `(g_i, p_i*)` so narrow bipedal and headstand postures master active ankle/hip/neck stabilization); `72%` command arbitrary multi-geom transitions (`65%` continuous 3D free-space + `35%` reachable bank equilibria within `r_goal`, enforcing `>= 1.65 * pos_tol` movement so stiffening/freezing never solves a transition).
  - Whenever online solve EMA `>= 27%` or calm-hold occupancy `>= 24%` (with `>= N/8` completed trials/update), `r_goal` expands smoothly (`× 1.08`) until reaching **`NAIVE_FULL`** (unrestricted full workspace).

---

## 4. Key Lessons Learned & Visual-Audit Breakthroughs

| Experiment / Round | What Visual Inspection & Diagnostics Showed | Root Cause & Fix Applied |
| :--- | :--- | :--- |
| **Exp 1 (`run_general_hang_exp.py`)** | `86.1%` Stage-1 hold survival, but `0%` target-reaching movement for `21.6M` steps; mixed-unit `qvel_rms` (`m/s` + `rad/s`) rejected calm holds. | Stage-1 same-target (`err ≈ 0`) pretraining + `0.22` BC loss taught the actor to stiffen joints around `a_hold` and ignore target inputs. **Fix:** Removed Stage 1 and BC loss; replaced `qvel_rms` with unit-consistent 3D RMS geom speed $v_{\text{body}} \le 0.22\text{ m/s}$. |
| **Exp 2 (`run_naive_from_hang_exp.py`)** | `4×` tighter accuracy (`0.7–2.3 cm` median error, `60%` 10-hop chains), but `50/51` `S=64` Hang holds were ground poses (`bodyZ <= 0.28 m`). | `2`-seed `S=64` Hang from supine mostly settled on the floor, and fixed `16`-tick goal switching encouraged touch-and-go. **Fix:** Upgraded to `6`-cube-face `SO(3)` + elevated-continuation `S=512` Hang waves and randomized `[26, 44]`-tick required hold durations. |
| **Natural Discovery Rounds 1–2** | [visual_all_categories_r2.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/visual_all_categories_r2.png) & [visual_leap_apex_audit.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/visual_leap_apex_audit.png) verified `67.7 cm` squat-jump front-dive into headstand (`603 N` push-off, `0.39 cm` pen), but `UnassistedRise[l_hand]` stopped in a seated L-sit (`CoM = 0.18 m`) and PPO had `mean_r = -0.713`. | (1) `r_rise` weighted `part_elev` `3.2×` over `com_elev`; (2) unstepped `obs_norm` probe clamped `>5%` of `obs_std` to `0.01` (`100×` input blowup) + high `demo_ret` (`+530`) turned advantage-gated BC into unconditional BC. **Fix:** Boosted `com_elev` (`3.2 * com_elev + 1.8 * part_elev`), stepped `obs_norm` across full 3D targets (`obs_std >= 0.08`), dropped BC during PPO, and restored `r_goal` curriculum. |
| **Natural Discovery Rounds 3–4** | [visual_round_03.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/visual_round_03.png) & [visual_round_04.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/visual_round_04.png) discovered **1-leg standing balance (`z = 0.64 m`)**, **supine → tall stand (`1.22 m`)**, **2-foot symmetric stance (`z = 0.52 m`)**, and **hands-free headstand (`con = 1`)**; PPO hit `mean_r = +6.66`, `Surv3s = 35/55`, `EvalHold = 4/18`, yet `elev Surv3s = 0/12`. | On updates 1–2 (`env_gtick < 105`), `u_exp == 0` made `u_holds / (u_holds + 0) = 100%`, jumping `r_goal` prematurely to `0.82 L`; `240`-tick episodes spent `99%` of steps on the floor after early topples. **Fix:** Guarded `solve_ema` with `tot_ev >= N // 8`, shortened `life_max` to `125` ticks, added `28%` local active-balance offsets (`1.5–8 cm`), and seeded `35%/68%` rise waypoints. |
| **Natural Discovery Rounds 5–7 (`humanoid_neck`)** | [visual_round_05.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/visual_round_05.png), [visual_closed_loop_elevated_r6.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/visual_closed_loop_elevated_r6.png), [visual_round_07.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/visual_round_07.png): **`108` verified `F_ext = 0` skills**, supine → `1.33 m` overhead stand (`1.11 L`), `6.52 m` (`1.54 m/s`) upright stride, **`r_goal = NAIVE_FULL` (`1,058` holds/update, `33.4%` online solve EMA)**, **`Surv3s = 53/70 (75.7%, elev = 5/19)`**, **`medErr = 10.37 cm`**. | Single closed-loop `SE(3)` neural policy (`0.2 ms`, zero MPC) now actively holds **both** tall upright two-foot standing (`head = 1.03 m, CoM = 0.60 m`) **and** inverted headstands (`r_shin = 0.86 m`) continuously through `3.00 s` on `fp64` CPU, and rolls onto hands/knees to push off the floor toward high targets! |

---

## 5. Progression Table on `humanoid_neck` (`L = 1.197 m`, `G = 15`, `act_dim = 18`)

| Round | RL Steps | Verified `F_ext=0` Skills | Stationary Postures (`elev >= 0.35m`) | `r_goal` | Online Holds / Upd | `3.0 s` Closed-Loop Survival (`elev >= 0.35m`) | `fp64` CPU Full-Cube Median Error | Notable New `fp64`-Verified `F_ext=0` Discovery |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | `13.8M` | `19` | `35 (5)` | Full (unnorm) | `0–2` | — | — | `67.7 cm` squat-jump front-dive into headstand (`603 N`, `0.39 cm` pen); `6.19 m` parkour roll |
| **2** | `27.5M` | `34` | `42 (6)` | Full (unnorm) | `1–8` | — | — | `1185°` floor windmill → `0.08 m/s` arrest; supine → `0.86 m` `TransitionHold[r_shin]` |
| **3** | `49.2M` | `50` | `48 (10)` | `0.26 L` | `2` | `28/48 (0/10)` | `40.57 cm` | **1-leg standing martial-arts balance (`bodyZ = 0.64 m`)**; supine → `1.22 m` stand (`CoM = 0.68 m`) |
| **4** | `70.8M` | `66` | `55 (12)` | `0.82 L` | `43` | `35/55 (0/12)` | `40.07 cm` | **Symmetric 2-foot stance (`con = 2, z = 0.52 m`)**; jump → **hands-free headstand (`con = 1, z = 0.50 m`)** |
| **5** | `98.3M` | `83` | `63 (16)` | `0.40 L` | `624` | `43/63 (2/16)` | `34.11 cm` | **Tall bipedal boxer stance (`head = 1.03 m, bodyZ = 0.65 m`)**; supine → **`1.33 m` (`1.11 L`)** stand |
| **6** | `125.8M` | `95` | `66 (18)` | `1.00 L` | `766–943` | `49/66 (4/18)` | `17.59 cm` | `UprightStride = 5.57 m (1.31 m/s)`; **closed-loop NN holds 2-foot stand & headstands for `3.0 s`** |
| **7** | `159.3M` | **`108`** | **`70 (19)`** | **`NAIVE_FULL`** | **`1,058`** | **`53/70 (5/19)`** | **`10.37 cm`** | **`UprightStride = 6.52 m (1.54 m/s)`**; supine → hands-free headstand (`con = 1, top = 1.02 m`) |

---

## 6. Parameter & Magic-Number Audit (First Principles vs. Pragmatic Choices)

Per project guidelines, every parameter and temporary numeric constant used in [general_hang_rl_core.py](file:///home/b/Desktop/project/test_robot_world/general_hang_rl_core.py) and [natural_discovery_engine.py](file:///home/b/Desktop/project/test_robot_world/natural_discovery_engine.py) is documented below alongside its physical scaling law or cleanup path:

1. **Body & Time Scales (100% First-Principles Introspection via `measure_body_scale`):**
   - Characteristic body span $L$: bounding-diameter span measured automatically from `MjModel` geometry (`1.197 m` on `humanoid_neck`, `0.912 m` on `snake`).
   - Position hold tolerance `pos_tol`: `0.05 * L` (`5.98 cm` on `humanoid_neck`, `4.56 cm` on `snake`) — dimensionless `5%` of body length.
   - Control step $\Delta t = \text{timestep} \times \text{frame\_skip} = 0.004 \times 10 = 0.04\text{ s}$ (`25 Hz` policy rate over `250 Hz` physics).
   - Virtual hanger stiffness & critical damping: $k_p = 21.0 \cdot \max(W, 20\text{ N}) / L$ (limits static gravity sag to $\sim L/21 \approx 4.8\% L$ at $1\times$ body weight $W = mg$), $k_d = 2.2 \sqrt{k_p \cdot m_{\text{link}}}$ (near-critically damped across morphologies).
2. **Calm-Hold Velocity Thresholds (`V_CALM_STRICT = 0.25 m/s`, `V_BODY_CALM_STRICT = 0.22 m/s`):**
   - Replaced earlier non-physical mixed-unit `||qvel||/sqrt(nv)` (`[m/s]` + `[rad/s]`) with pure 3D Cartesian geom velocities (`[m/s]`).
   - *First-principles cleanup path:* Express dimensionless Froude/body-scale speed $v_{\text{calm}} = 0.20 \sqrt{g_{\text{eff}} L}$ (or $0.18 L / \tau_{\text{act}}$ in `0-g`, which yields `0.20 * sqrt(9.81 * 1.2) = 0.68 m/s` dynamic or `~0.22 m/s` quasi-static).
3. **GPU Batch & Dial-MPC Budget (`N = 8,192`, `S = 512`, `M = 16`, `H = 24..28`, `K = 7`):**
   - Hardware-throughput choice (`M * S = 8,192` worlds saturating one RTX 5060 Ti). Horizon $H \Delta t \approx 1.04\text{–}1.12\text{ s}$ covers $\sim 4\times$ the gravitational inverted-pendulum time constant $\tau = \sqrt{L/g} \approx 0.35\text{ s}$, which is the minimum physical lookahead needed to plan a kip-up or countermovement jump without terminal value heuristics.
4. **First-Principles Substep Thermodynamic Guard & Physical Sanity (`verify_physical_trajectory_cpu`):**
   - Characteristic body energy scale: $E_{\text{scale}} = \max\bigl(M_{\text{tot}} g L,\; \sum_a \tau_{\max, a},\; 25\text{ J}\bigr)$ (`~460 J` on `humanoid_neck`, `~80 J` on `snake`).
   - At every `250 Hz` substep ($\delta t = 0.004\text{ s}$), `mjENBL_ENERGY` evaluates total mechanical energy $E = E_{\text{pot}} + E_{\text{kin}}$ and verifies $\Delta E - W_{\text{act}}^{\text{bound}} \le 0.015\,E_{\text{scale}}$ (`cum <= 0.06 E_scale`) alongside all-contact (world + self-collision) penetration `contact.dist >= -0.025 m`, `|qpos| <= 20`, `|qvel| <= 38`, `|qacc| <= 3200`, and tick CoM acceleration `<= 6.2 G` (`<= 6.0 G` in GPU Dial-MPC `bad_h`).
   - Empirically eliminates `100%` of discrete-time self-collision contact-pop launches on tightly coupled chains like `snake`, while `108/108` genuine `humanoid_neck` dynamic skills pass with `max_excess_E = 0.60 J` (`< 0.17% E_scale`).
5. **Adaptive Curriculum & Reset Mix (`init r_goal = 0.26 L`, expand `× 1.08` at `solve_ema >= 0.27` or `calm_occ_ema >= 0.24`; `28%` local active-balance perturbations, `35%/68%` rise waypoints, `life_max = 125` ticks):**
   - Pragmatic curriculum ratios preventing `99%` floor-frame collapse before narrow `con = 1..2` equilibria stabilize, while guaranteeing expansion to `NAIVE_FULL` once closed-loop competence reaches `~25%`.

---

## 7. Cross-Morphology Generality Verification (`snake`)

To verify that [natural_discovery_engine.py](file:///home/b/Desktop/project/test_robot_world/natural_discovery_engine.py), [general_hang_rl_core.py](file:///home/b/Desktop/project/test_robot_world/general_hang_rl_core.py), and [watch_hang_rl.py](file:///home/b/Desktop/project/test_robot_world/watch_hang_rl.py) require **zero morphology-specific tuning**, we ran the **exact same unmodified script** on `--robot snake` for 2 rounds (`9m 22s` total wall-clock time on RTX 5060 Ti):

- **Automatic Morphology & Parity Introspection:**
  - Detected `G = 9` physical capsule geoms (`snake_head` through `snake_8`), `L = 0.912 m`, `obs_dim = 113`, `act_dim = 8`.
  - Multi-geom virtual hanger GPU/CPU parity: `3.76e-6`; `SE(3)` multi-geom observation GPU/CPU parity: `3.36e-5`.
- **Thermodynamic Physicality Check on `snake`:**
  - Checking `snake` solver logs immediately revealed that without a substep work-energy check, self-colliding serial links could pop apart between 10-substep checks (`3.90 m` phantom launch). With the `250 Hz` First-Law Work-Energy Conservation + all-contact penetration guard active, **`0` non-physical moves were accepted** (`max_airborne_clear_cm = 26.0 cm`, `max_locomotion_travel_m = 1.58 m`).
- **Morphology-Specific Extreme Moves Discovered Automatically (`xfrc_applied === 0` in `fp64` CPU MuJoCo):**
  1. **Vertical Head-Tip Pencil Balance ([visual_round_01.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery_snake/visual_round_01.png), Row 2):** `UnassistedRise[snake_8]` folds from flat horizontal (`z = 0.04 m`) into a V-spring and whips up onto **only its orange head tip (`con = 1`, `top = 0.88 m` out of `0.912 m` body length, `CoM = 0.48 m`)**, balancing vertically from `t = 1.68 s` through `t = 4.24 s`.
  2. **Vertical Tail-Tip Cobra Stand ([visual_round_02.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery_snake/visual_round_02.png), Row 2):** `UnassistedRise[snake_1]` whips up onto **only its tail tip (`con = 1`)** with its orange head pointing straight at the sky at **`top = 0.89 m` (`97.6%` of `L`, `CoM = 0.56 m`)** and holds upright through `t = 4.24 s`.
  3. **S-Curve Cobra Hood `Hang-and-Stand` ([visual_round_02.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery_snake/visual_round_02.png), Row 1):** `Hang&Stand[snake_5]` (`partElev = 0.37 m`, `bodyElev = 0.30 m`, `2.24 s F_ext = 0`).
  4. **Multi-Axis Corkscrew & Whip Spins:** `1640°` longitudinal barrel roll (`axis = 0`, `tailSpd = 0.06–0.09 m/s`) and `1585°` vertical-to-horizontal helicoidal whip spin (`axis = 2`, `tailSpd = 0.05 m/s` clean stillness arrest).
- **Closed-Loop RL (`SE3MultiGeomActorCritic`) on `snake` After Just 2 Rounds (`35.4M` steps, `9.4 min`):**
  - Online `mean_r` climbed from `-0.336` → **`+3.120`** (`120` verified calm holds/update).
  - `fp64` CPU full-cube closed-loop target median error plunged **`6.3×`** from `74.69 cm` (Round 0) → **`11.77 cm`** (Round 2), with live trials holding vertical balance past `1.1 s` (`minErr = 2.4 cm`) and curling from flat ground into V-arches to reach hovering 3D targets (`minErr = 2.3 cm` in [visual_round_02.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery_snake/visual_round_02.png), Rows 5–7).

---

## 8. File Map of Deliverables

- [natural_discovery_engine.py](file:///home/b/Desktop/project/test_robot_world/natural_discovery_engine.py) — Unified resumable capability discovery (`Hang-and-Stand` + unassisted `Dial-MPC` extremes with substep thermodynamic work-energy verification), backward-chaining GPU-PPO, and `EGL` visual audit renderer.
- [general_hang_rl_core.py](file:///home/b/Desktop/project/test_robot_world/general_hang_rl_core.py) — `MultiGeomVirtualHangerGpuStepper` (`@wp.kernel`), coordinate-axis-free workspace inference, bolted-frame `SE(3)` multi-geom observations, and `SE3MultiGeomActorCritic`.
- [watch_hang_rl.py](file:///home/b/Desktop/project/test_robot_world/watch_hang_rl.py) — Live interactive closed-loop 3D MuJoCo viewer (uniform random posture spawns + uniform random `(body_geom, 3D target)` sampling + live checkpoint hot-reload).
- [render_category_audit.py](file:///home/b/Desktop/project/test_robot_world/render_category_audit.py) — Standalone visual audit filmstrip generator across all discovered capability categories.
- `checkpoints_natural_discovery/` — `humanoid_neck` Round 7 (`159.3M` steps, `108` verified `F_ext = 0` skills, `NAIVE_FULL`):
  - [latest.pt](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/latest.pt), [checkpoint_resume.pt](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/checkpoint_resume.pt), [discovered_skills_playable.npz](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/discovered_skills_playable.npz), [live_policy_playable.npz](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/live_policy_playable.npz), [DISCOVERY_REPORT.json](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/DISCOVERY_REPORT.json)
  - Visual audits: [visual_all_categories_r6.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/visual_all_categories_r6.png), [visual_leap_apex_audit.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/visual_leap_apex_audit.png), [visual_closed_loop_elevated_r6.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/visual_closed_loop_elevated_r6.png), [visual_round_07.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/visual_round_07.png)
- `checkpoints_natural_discovery_snake/` — `snake` Round 2 (`35.4M` steps, `9` verified `F_ext = 0` skills, zero modifications):
  - [latest.pt](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery_snake/latest.pt), [checkpoint_resume.pt](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery_snake/checkpoint_resume.pt), [discovered_skills_playable.npz](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery_snake/discovered_skills_playable.npz), [live_policy_playable.npz](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery_snake/live_policy_playable.npz), [DISCOVERY_REPORT.json](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery_snake/DISCOVERY_REPORT.json)
  - Visual audits: [visual_round_01.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery_snake/visual_round_01.png), [visual_round_02.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery_snake/visual_round_02.png)
