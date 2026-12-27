# Natural Capability Discovery & Closed-Loop SE(3) Control

## 1. Problem Statement & Core Design Philosophy

Given an **arbitrary robot body** (any MuJoCo `.xml` kinematic tree, actuator layout, and mass distribution via `--robot path/to/body.xml`) and an **arbitrary locally-smooth 3D world** (locally flat tangent ground with locally uniform gravity $g$, obstacles, caves, or `0-g` — analogous to local tangent frames in smooth spacetime over length/time scales $\sim L, \sqrt{L/g}$), our goal is twofold:

1. **Automatically discover what the body can physically do in the world** — spanning quiet multi-contact and narrow-support balances (two-foot standing, one-foot martial-arts stances, inverted headstands/handstands on a weak neck, scorpion front-claw handstands, snake tip balances), dynamic transitions, airborne jumps/leaps, fast locomotion, combinatorial multi-axis extremes (`High + Spin` breakdance pirouettes, `Air + Flip` cartwheels/flips, `Fast + Spin` vaults, `Fast + High` bounding runs), dynamic object interactions (3D chasing, ballistic projectile catching, high-speed striking), and **natural Stand-By / Empowerment postures** across calm, noisy, painful, and fatiguing regimes.
2. **Distill and generalize these capabilities into a single fast (`~0.2 ms`) closed-loop neural controller** (`SE3MultiGeomActorCritic`) — playable indefinitely in an **Immortal Live Arena** (`0` resets/teleports, `xfrc_applied === 0`) — mapping intrinsic `SE(3)` body-frame proprioception + an arbitrary `(body_geom, 3D target)` goal directly to motor commands, without privilege to any body part (`r_hand`, `"head"`, `"feet"`), resting supine pose, or global `+z` axis.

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

## 2. Quick-Start Commands (Immortal Arena, Live Policy, Extreme Tricks, Arbitrary `.xml` Bodies)

### A. Immortal Live Playable Arena (`0` Resets/Teleports, `xfrc_applied === 0`)
Spawns an **immortal robot** on `fp64` CPU MuJoCo that continuously performs Stand-By balancing, random 3D reaching, 3D orbit chasing, incoming ballistic projectile catching, martial-arts pad striking, jumps, spins, sprints, and self-righting recovery indefinitely — hands-free via `AUTO-DIRECTOR` (`[0]`) or interactively via keyboard keys `[1..9]`, `[M]` (`HYBRID` neural-seeded GPU lookahead vs. pure `0.2 ms` `POLICY`), and `[N]` (live disturbance noise toggle):
```bash
# Live interactive 3D Immortal Arena (hands-free AUTO-DIRECTOR by default + keyboard [0..9, K=Attack, M, N])
.venv/bin/python play_immortal_arena.py --checkpoint milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt

# Replay the recorded 25-second continuous zero-reset Immortal Arena showcase (4 mm ballistic catch + airborne headspring recovery to 0.65 m 2-foot stand!)
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/immortal_arena_showcase.npz

# Replay the 4-wave escalating Newtonian Tackle / Attack-Recovery showcase (1.6 -> 2.4 -> 3.2 -> 3.8 m/s impacts, slammed to z=0.12m -> 4/4 full upright 2-foot recoveries!)
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/attack_recovery_showcase.npz
```

### B. Watch the Pure Closed-Loop Neural Policy Live (`0.2 ms`, `xfrc_applied === 0`)
Spawns uniformly at random across discovered balanced postures (`Hang-and-Stand` & steady `UnassistedRise` holds) and commands uniformly sampled `(body_geom, 3D target)` goals, hot-reloading `latest.pt` automatically whenever training saves a new round:
```bash
# Humanoid with weak neck (Round 8 pain+fatigue+noise hardened policy: 1.96 cm fp64 median error!)
.venv/bin/python watch_hang_rl.py --checkpoint checkpoints_natural_discovery/latest.pt

# Custom user MJCF body (4-legged scorpion + 3-segment stinger tail, 12 geoms, 12 actuators)
.venv/bin/python watch_hang_rl.py --checkpoint checkpoints_natural_discovery_scorpion/latest.pt

# Snake (9 geoms, 8 actuators — exact same unmodified viewer & network architecture)
.venv/bin/python watch_hang_rl.py --checkpoint checkpoints_natural_discovery_snake/latest.pt
```

### C. Watch Curated `fp64`-CPU-Verified Unassisted (`F_ext = 0`) Extreme & Combinatorial Moves
```bash
# 1) Combinatorial multi-axis tricks (1283 deg breakdance headspin -> vertical headstand, 777 deg flips, 5.32 m FastSpinVault, HighBoundingRun)
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/combinatorial_tricks_playable.npz

# 2) Natural Stand-By / Empowerment posture hierarchy (Calm 2-foot Ready -> Noisy 3-point Sprinter Crouch -> Storm 4/5-point Braced)
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/standby_empowerment_playable.npz

# 3) All 358 Round-16 humanoid_neck discovered capabilities (14/14 categories) & closed-loop evaluation clips (41/75 = 54.7% elev 3.0s balance)
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/humanoid_r16_discovered_skills.npz
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/humanoid_r16_live_policy.npz

# 4) Custom arbitrary MJCF body (custom_robots/scorpion_quad.xml: 1.19 m front-claw vertical handstands!)
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/scorpion_discovered_skills.npz
```

### D. Run on ANY Arbitrary `.xml` Robot Body, Stop Anytime (`Ctrl+C`), and Resume (`--resume`)
```bash
# Resume humanoid_neck discovery + closed-loop RL (with optional biological pain, fatigue & motor noise)
.venv/bin/python natural_discovery_engine.py \
  --robot humanoid_neck \
  --rounds 4 \
  --ppo-updates-per-round 70 \
  --pain-weight 0.30 --fatigue-weight 0.20 --motor-noise 0.06 \
  --resume \
  --save-dir checkpoints_natural_discovery

# Discover what ANY arbitrary user MuJoCo .xml body can do out-of-the-box!
.venv/bin/python natural_discovery_engine.py \
  --robot custom_robots/scorpion_quad.xml \
  --rounds 4 \
  --ppo-updates-per-round 45 \
  --resume \
  --save-dir checkpoints_natural_discovery_scorpion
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
| **Round 8: Pain + Fatigue + Motor Noise (`humanoid_neck`)** | [visual_round_08.png](file:///home/b/Desktop/project/test_robot_world/checkpoints_natural_discovery/visual_round_08.png): **`142` verified `F_ext = 0` skills**, online holds/update **`1,156–1,355`**, **`elev >= 0.28 L` `3.0 s` standing/headstand survival DOUBLED (`5/19 → 10/27`, `Surv3s = 60/80`)**, **`fp64` CPU full-cube `medErr` dropped `5.3×` (`10.37 cm → 1.96 cm`, `EvalHold = 7/18`)**, and controlled `0.08`-noise `fp64` benchmark improved survival **`94.3% → 97.1%`** while lowering biological pain **`-15.2%`**. | Adding biological impact/joint-limit pain (`0.30`), squared-torque fatigue (`0.20`), and Gaussian motor noise (`0.06`) at `NAIVE_FULL` **helped dramatically**: fatigue damped high-frequency torque chattering near `pos_tol`, motor noise forced active ankle/hip/neck feedback margins, and pain penalized violent joint-stop slamming! |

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
| **7** | `159.3M` | `108` | `70 (19)` | `NAIVE_FULL` | `1,058` | `53/70 (5/19)` | `10.37 cm` | **`UprightStride = 6.52 m (1.54 m/s)`**; supine → hands-free headstand (`con = 1, top = 1.02 m`) |
| **8 (Pain+Fatigue+Noise)** | `186.8M` | `142` | `80 (27)` | `NAIVE_FULL` | `1,156–1,355` | `60/80 (10/27)` | **`1.96 cm`** | **`5.3×` sharper closed-loop accuracy, `2×` elevated `3.0 s` balance, `-15.2%` pain, NN climbs into `0.96 m` headstand** |
| **9 (Unified 14-Cat + P/F/N)** | `214.3M` | `174` | `91 (34)` | `NAIVE_FULL` | `1,005–1,102` | `68/91 (15/34)` | `3.02 cm` (`EvalHold 8/18`) | `1908°` (`5.30` rev) headspin, `941°–978°` upright standing pirouettes, `2.65 m/s` (`4 mm`) kick, `7 mm` standing ballistic trap |
| **10 (Unified 14-Cat + P/F/N)** | `241.8M` | `202` | `101 (40)` | `NAIVE_FULL` | `1,072–1,250` | `73/101 (18/40)` | `3.82 cm` (`44.7%` EMA) | `4.93 m/s` (`17.7 km/h`) flying kick landing upright on 2 feet (`endCoM 0.65 m`), `72.4 cm` jump (`apexCoM 0.95 m`), `1031°–1212°` tall standing pirouettes |
| **11 (Unified 14-Cat + P/F/N)** | `269.4M` | `236` | `114 (49)` | `NAIVE_FULL` | `997–1,340` | `80/114 (21/49)` | `2.78 cm` (`EvalHold 8/18`) | `77.8 cm` front-flip handspring landing upright on 2 feet (`endCoM 0.63 m`), `1258°` upright standing pirouette, `1.35 m` (`112.8% L`) overhead stand |
| **12 (Unified 14-Cat + P/F/N)** | `296.9M` | `260` | `121 (53)` | `NAIVE_FULL` | `1,147–1,627` | `85/121 (24/53)` | **`1.37 cm` (`EvalHold 13/18 = 72.2%`)** | `72.2%` full-cube closed-loop calm-hold solve rate (`1.37 cm` medErr, `47.5%` EMA), `1239°` spin (`0.13 m/s` arrest), `1102°` upright pirouette, `1.0 cm` catch |
| **13 (All 14/14 Cats + P/F/N)** | `324.4M` | `286` | `130 (59)` | `NAIVE_FULL` | `1,217–1,682` | `92/130 (29/59 = 49.2%)` | `1.77 cm` (`49.9%` EMA, `EvalHold 10/18`) | All `14/14` categories populated (`con = 1` `ExoticFreeze`), `1306°` (`3.63` rev) upright standing pirouette (`endCoM 0.64 m`), `5.44 m` / `1122°` `FastSpinVault`, `torso -> 0.83 m` standing walk-and-hold |
| **14 (300+ Skills + P/F/N)** | `351.9M` | `312` | `140 (64)` | `NAIVE_FULL` | `1,214–1,691` | `99/140 (30/64)` | `2.84 cm` (`mean_r +7.30`, `calm 26.2%`) | Surpassed `300` verified `F_ext = 0` skills (`312` total, `0` solver warnings), `30` standing/headstand postures held `3.0 s` (`6×` R7), `1447°` `HighPirouette`, `5.16 m` `UprightStride` |
| **15 (100+ 3s Holds + P/F/N)** | `379.5M` | `341` | `151 (73)` | `NAIVE_FULL` | `1,192–1,805` | `106/151 (35/73)` | `2.38 cm` (`EvalHold 10/18`, `mean_r +7.48`) | `106` postures (`35` standing/headstands = `7×` R7) held `3.0 s` by single `0.2 ms` NN (`calm 27.0%`), `63.1 cm` jump → `0.63 m` upright stand, `5.63 m` `UprightStride` |
| **16 (400M+ & >54% Elev Surv)** | **`407.0M`** | **`358`** | **`155 (75)`** | **`NAIVE_FULL`** | **`1,288–1,853`** | **`113/155 (41/75 = 54.7%)`** | **`3.95 cm` (`calm 28.1%`, `mean_r +7.61`)** | **Over `54.7%` (`41/75`, `8.2×` R7) of all standing & inverted postures held `3.0 s` by single `0.2 ms` NN; `806°` `46.4 cm` flip → `0.46 m` upright landing; `55.8 cm` jump → `0.64 m` 2-foot stand** |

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

## 7. Combinatorial Multi-Axis Tricks, Dynamic Interaction, Immortal Arena & Stand-By Empowerment

### A. Combinatorial Extreme & Dynamic Interaction Moves ([discover_combinatorial_and_empowerment.py](file:///home/b/Desktop/project/test_robot_world/discover_combinatorial_and_empowerment.py), Integrated into [natural_discovery_engine.py](file:///home/b/Desktop/project/test_robot_world/natural_discovery_engine.py))
Combining extreme axes simultaneously (`High + Spin`, `Upright + Spin`, `Air + Flip`, `Fast + Spin`, `Fast + High + Air`, `MartialStrike`, `BallisticCatch`, and root-local `SE(3)` self-scaling `ExoticFreeze`) on GPU Dial-MPC + `250 Hz` `fp64` thermodynamic CPU verification automatically discovered on `humanoid_neck`:
- **`StandingPirouette` (`Tall Upright + Normal-Axis Spin`):** **`941°–978°` (`2.72` full upright rotations)** pivoting on one foot at `meanElev = 0.54–0.57 m` and arresting tall on two feet at **`endCoM = 0.61–0.62 m` (`tailSpd = 0.16 m/s`)**!
- **`HighPirouette` (`High + Normal-Axis Spin`):** **`1283°–1908°` (`5.30` full rotations) vertical breakdance headspin** arresting cleanly in a hands-free headstand (`con = 1, endCoM = 0.47–0.53 m`)!
- **`MartialStrike` (`Explosive Distal Impact + Upright Recovery`):** **`2.65 m/s` capoeira handstand high-kick** whipping `r_foot` through the overhead 3D target pad within **`0.4 cm` (`4 mm`)** and holding balanced (`endCoM = 0.49 m`)!
- **`BallisticCatch` (`Mid-Air Parabolic Intercept + Standing Hold`):** Standing upright on two feet (`endCoM = 0.52–0.61 m`) intercepting incoming ballistic projectiles within **`0.7 cm` (`7 mm`)** and holding steady (`holdErr = 3.5–4.3 cm`)!
- **`FlipOrCartwheel` (`Air + Tangent-Axis Flip`):** **`746°–777°` flips/cartwheels** with `30.8–53.5 cm` zero-contact airborne flight clearance and `endCoM = 0.44–0.45 m` elevated landings.
- **`FastSpinVault` (`Fast + Spin`) & `HighBoundingRun` (`Fast + High + Air`):** `5.32 m` / `903°–1054°` vaulting spins and `4.80 m` (`1.20 m/s`) airborne bounding runs (`29–36` air ticks).

### B. Immortal Live Playable Arena & Dynamic Object Skills ([play_immortal_arena.py](file:///home/b/Desktop/project/test_robot_world/play_immortal_arena.py))
- Operates an **immortal robot (`0` resets/teleports, `xfrc_applied === 0` forever on `fp64` CPU)** using body-agnostic distal-extremity selection (`geoms farthest from root_body`).
- In `HYBRID` mode, the closed-loop `SE(3)` neural policy rolls out inside `25%` of an `S = 256, H = 24` GPU lookahead every 2 ticks (`>2×` real-time on RTX 5060 Ti); pressing `[M]` switches live to pure `0.2 ms` `POLICY` reflex.
- Verified in a continuous 25-second zero-reset showcase ([visual_immortal_arena.png](file:///home/b/Desktop/project/test_robot_world/milestones/natural_capability_discovery_v2/visual_immortal_arena.png)): stands in 2-foot `STANDBY_READY` (`2.7 cm`) $\to$ `CHASE_ORBIT` $\to$ intercepts incoming ballistic projectile in mid-air at **`0.4 cm` (`4 mm`)** with `l_hand` (`CATCH_BALLISTIC`) $\to$ kicks high `STRIKE_PAD` (`5.2 cm`) $\to$ recovers from the ground via an **airborne headspring (`airClear = 13.5 cm`) straight back onto two feet (`bodyElev = 0.65 m`)** and stands upright for `3.36 s` before `LIVE_SPIN_TRICK` and `LIVE_SPRINT`!
- **External Tackle / Knockdown Attack Recovery (`[K]` Key & `--attack-demo`, [visual_attack_recovery.png](file:///home/b/Desktop/project/test_robot_world/milestones/natural_capability_discovery_v2/visual_attack_recovery.png)):**
  - Delivers instantaneous Newtonian momentum impulses ($\Delta v \in \{1.6, 2.4, 3.2, 3.8\}\text{ m/s}$, up to `13.7 km/h` + random 3D angular spin, keeping `xfrc_applied === 0` at every substep) from random `360°` directions while standing in `0.65 m` two-foot Stand-By.
  - Visual inspection uncovered two coordinate-free physical requirements for reliable knockdown recovery: (1) **`SE(2)` Ground-Plane Translational Invariance** of Stand-By (`tgt_sb = anch_CoM + h_sb * n0`, allowing the robot to step or roll `1+ m` laterally with the impact momentum and stand up over its new support footprint rather than crawling sideways back to pre-impact `(x_0, y_0)`), and (2) **Gated Posture Damping + Simulated-Annealing Unstuck Exploration** (zeroing `q_standby` joint-matching and body-speed penalties while `com_elev < 0.80 * h_com_sb`, and expanding spline exploration to `(0.88, 0.24)` whenever `com_elev < 0.84 * h_com_sb` and `v_body < 0.32 m/s` so low kneeling/side-plank equilibria never trap recovery).
  - Result: **`4/4` continuous zero-reset upright recoveries** across `1.6 m/s` (`minCoM = 0.30 m → endCoM = 0.49 m`), `2.4 m/s` (`0.20 m → 0.61 m, err = 3.3 cm`), `3.2 m/s` (`0.21 m` shoulder/head cartwheel roll `→ 0.61 m` two-foot stand), and `3.8 m/s` (`13.7 km/h` violent face-down knockdown to `minCoM = 0.12 m →` sprinter lunge `→ 0.59 m` two-foot stand, `err = 4.9 cm`)!

### C. Natural Discovery of Stand-By / Empowerment Postures ([analyze_intrinsic_standby_empowerment.py](file:///home/b/Desktop/project/test_robot_world/analyze_intrinsic_standby_empowerment.py))
To discover optimal **Stand-By ("Ready") postures** across environmental noise, pain, and fatigue without human labels, we evaluate the Klyubin–Polani–Nehaniv **Gaussian SNR Channel Capacity** over 3D CoM + distal-limb displacement:
$$I(A; S_{t+H} \mid s_0) = \frac{1}{2}\log_2\det\!\left(I + \Sigma_{\text{signal}}(s_0)\,\Sigma_{\text{noise}}(s_0)^{-1}\right)$$
separating `112` voluntary action splines ($\Sigma_{\text{signal}}$) from `112` coherent `AR(1)` ($\rho = 0.88$) wind/ground-shake disturbance realizations ($\Sigma_{\text{noise}}$), combined with **any-limb 64-point 3D reaction dome coverage**, **4-way lateral dodge burst**, **resting biological pain**, and **torque fatigue**:
1. **Calm Precision (`noise ≈ 0`, zero gusts):** Naturally selects **Symmetric Two-Foot Athletic Standing (`con = 2, bodyElev = 0.51 m, 3DDome = 35.9%, Burst = 0.37 L, SNR_Emp = 6.18–6.88 bits, Pain = 0.01`)** — maximum 3D spherical reach and omnidirectional burst agility.
2. **Biological Athletic (`0.12 W` coherent gusts + `0.08` motor noise + pain + fatigue):** Naturally drops into a **Three-Point Crouched Sprinter / Lineman Stance (`con = 3, bodyElev = 0.23 m, Stab = 100%, SNR_Emp = 2.38 bits, Pain = 0.05`)** — widening the support polygon while keeping the head clear of impact and limbs coiled.
3. **Violent Storm / Malfunction (`0.52 W` gusts + `0.35` motor malfunction + high impact pain):** Naturally braces in **Low Wide Four/Five-Contact Ground Postures (`con = 4..5, bodyElev = 0.14–0.17 m, Stab = 96–97%`)** — preventing catastrophic falls and head-impact pain when control authority is degraded.

*(Diagnostic Lesson Learned: Evaluating Stand-By postures purely through an intermediate single-geom RL policy or injecting white noise during voluntary reach rollouts artificially favored ground poses or inflated storm dome coverage; separating voluntary $\Sigma_{\text{signal}}$ from coherent `AR(1)` $\Sigma_{\text{noise}}$ immediately recovered the physical `con = 2 → con = 3 → con = 4..5` athletic hierarchy!)*

---

## 8. Arbitrary User `.xml` Morphology Generality (`snake` & `custom_robots/scorpion_quad.xml`)

`BlindRobotEnv` ([blind_env.py](file:///home/b/Desktop/project/test_robot_world/blind_env.py)) accepts **any arbitrary MuJoCo `.xml` path** (`--robot path/to/any_body.xml`), auto-naming unnamed geoms/joints/actuators, auto-detecting `root_name`, auto-deriving gear-based `max_forces`, and auto-inserting a ground plane only when `worldbody` has no static geometry and $\|g\| > 0$.

### A. `snake` (`G = 9` serial capsules, `act_dim = 8`, `L = 0.912 m`, Rounds 1–5 + Zero-Reset Immortal Arena)
- Zero non-physical moves accepted under the `250 Hz` substep work-energy guard (`34` verified `F_ext = 0` skills across 8 categories, `88.5M` steps).
- Automatically discovered **single-contact vertical head-tip pencil balance (`con = 1, top = 0.88 m`)**, **vertical tail-tip cobra stand (`con = 1, top = 0.89 m = 97.6% L`)**, **`3.85 m/s` vertical viper whip `MartialStrike` (`1.8 cm` error, recovering to `con = 1` stand)**, **`1847°` (`5.13` rev) vertical cobra-stand `StandingPirouette`**, **4 vertical cobra-stand `BallisticCatch` holds (`2.6–3.4 cm` intercept error)**, and **`1925°` sidewinding `FastSpinVault` (`1.98 m`)**.
- **Thermodynamically Guarded Zero-Reset Snake Immortal Arena ([visual_snake_immortal_arena.png](file:///home/b/Desktop/project/test_robot_world/milestones/natural_capability_discovery_v2/visual_snake_immortal_arena.png)):** `step_immortal_cpu_thermodynamic_safe` enforces `250 Hz` First-Law Work-Energy Conservation & self-collision penetration rollback live on `fp64` CPU (`0` `QACC`/linesearch warnings): vertical cobra orbit tracking (`0.50 m`) $\to$ `2.4 cm` ballistic catch $\to$ upward strike $\to$ S-spring jump $\to$ `> 2.7 s` laser-straight vertical tail-tip balance!

### B. Custom 4-Legged Scorpion + 3-Segment Tail ([custom_robots/scorpion_quad.xml](file:///home/b/Desktop/project/test_robot_world/custom_robots/scorpion_quad.xml), `G = 12`, `act_dim = 12`, `L = 1.161 m`, Rounds 1–5 to `NAIVE_FULL`)
- Zero solver warnings across `96.3M` steps, `1.23e-6 / 4.11e-6` GPU/CPU parity, `36` verified `F_ext = 0` skills across 9 categories.
- **Emergent Weapon & Acrobatic Discovery (Zero Body-Specific Code):**
  - **`MartialStrike[tail_seg2]` & `MartialStrike[stinger_tip]`:** Balances vertically on **one front claw (`con = 1, endCoM = 0.58 m`)** while whipping its articulated stinger tail through 3D targets at **`2.52–3.29 m/s` (`0.9–1.2 cm` error)** ([visual_scorpion_round_05.png](file:///home/b/Desktop/project/test_robot_world/milestones/natural_capability_discovery_v2/visual_scorpion_round_05.png))!
  - **`StandingPirouette = 1742°–1838°` (`5.11` rev, `endCoM = 0.59 m, tailSpd = 0.11 m/s`)**, **`HighPirouette = 2088°` (`5.80` rev)**, **`BallisticCatch` (`2.4–3.3 cm` mid-air catches with `stinger_tip` & hind legs)**, and **`ExoticFreeze` (`con = 2, tailSpd = 0.10 m/s`)**.
  - **Scorpion Immortal Zero-Reset Arena ([visual_scorpion_immortal_arena.png](file:///home/b/Desktop/project/test_robot_world/milestones/natural_capability_discovery_v2/visual_scorpion_immortal_arena.png)):** `1.0 cm` (`10 mm`) mid-air ballistic tail catch, `2.02 m/s` hind-leg `STRIKE_PAD` kick, `61.8 cm` zero-contact leap, and `0.68 m` front-claw vertical handstand (`0` resets, `F_ext = 0`).
  - **Closed-Loop `SE(3)` RL at `NAIVE_FULL`:** Reached `r_goal = NAIVE_FULL` (`1,340` holds/update, `solve_ema = 47.6%–52.5%`), holding **`16/25` postures (`elev = 4/12`) for `3.0 s`** and standing up from flat resting pose (`z = 0.14 m → 0.34 m`) to reach overhead `0.81–1.07 m` targets (`minErr = 0.8–2.3 cm`)!

### C. Non-Biological $C_3$ Radially Symmetric Alien Triped ([custom_robots/triped_alien.xml](file:///home/b/Desktop/project/test_robot_world/custom_robots/triped_alien.xml), `G = 8`, `act_dim = 9`, `L = 0.796 m`, Rounds 1–4 to `NAIVE_FULL`)
- Three 3-DOF radial legs at `0°, 120°, 240°` + central dome + gold top sensor spire (no front, back, left, or right); `6.02e-7 / 1.61e-6` GPU/CPU parity, zero solver warnings.
- Discovered **1-leg vertical V-antenna balance reaching `top = 0.89 m` (`111.8% L`, `CoM = 0.53 m`)**, **2-leg periscope `ExoticFreeze` (`con = 2, tailSpd = 0.07 m/s`)**, **`2.14 m/s` (`6 mm` error) free-leg `MartialStrike` snapping back to a 2-leg stand**, **`1.8 cm` mid-air `BallisticCatch`**, **`2071°` (`0.00 m/s` arrest) spin**, and reached **`r_goal = NAIVE_FULL` (`1,758` holds/update, `56.7%` solve EMA)** in 4 rounds (`70.8M` steps)!
- **Zero-Reset Immortal Arena ([visual_triped_immortal_arena.png](file:///home/b/Desktop/project/test_robot_world/milestones/natural_capability_discovery_v2/visual_triped_immortal_arena.png)):** `1.0 cm` tripod Stand-By $\to$ `14.5 cm` `core_spire` 3D orbit chase $\to$ `1.1 cm` mid-air `legB_foot` catch $\to$ `3.06 m/s` strike $\to$ `74.2 cm` pogo-leap landing balanced on 1 leg (`z = 0.55 m`)!

### D. 4-Morphology Emergent Stand-By Empowerment Comparison (Zero Morphology Priors)
  - **Biped (`humanoid_neck`):** `2-foot upright ready (0.51 m, 6.88 bits)` $\to$ `3-point sprinter crouch (0.23 m)` $\to$ `4–5 contact low brace (0.14 m)`.
  - **Quadruped-Scorpion (`scorpion_quad.xml`):** `3-leg reared threat-arch with raised claws & stinger (0.27–0.31 m, 7.32 bits)` $\to$ `4-contact coiled crouch (0.29 m)` $\to$ `6-contact flat spider brace (0.11 m, Stab = 100%)`.
  - **$C_3$ Radial Triped (`triped_alien.xml`):** `Tall equilateral 3-leg tripod (0.31 m, 64.1% 3DDome, 9.88 bits, Fatigue = 0.01)` across both Calm (`100%` stab) and Moderate Gusts (`97%` stab) $\to$ `4-contact lowered-dome spider brace (0.14 m, Stab = 100%)` in Violent Storms.
  - **Limbless Snake (`snake`):** `2-contact S-coiled cobra strike arch (0.14–0.16 m, 5.71 bits)` $\to$ `low U-cradle / 5-contact flat belly contact (0.04–0.13 m)` in storms.

### E. World Generality Verification (Lunar `1/6 g`, `15°` Mountain Slope, Deep-Space `0-g`, & 3D Stepped Parkour Obstacles)
- **Lunar `1/6 g` Gravity ([custom_robots/humanoid_lunar_lowg.xml](file:///home/b/Desktop/project/test_robot_world/custom_robots/humanoid_lunar_lowg.xml), `g = 1.62 m/s^2`):**
  - Replaced `9.81` in `_body_weight_n` with first-principles `||model.opt.gravity||` (with actuator-force fallback in `0-g`).
  - Automatically discovered **`2.36 s` continuous zero-contact Lunar flight (`147.7 cm` floor clearance, `apexCoM = 1.82–1.86 m`)** obeying projectile scaling $h, t_{\text{air}} \propto 1/g$, **`7.99 m` (`1.89 m/s`) Apollo kangaroo-bounding strides** (`89–94` air ticks), **`1982°` (`5.51` rev) slow-motion aerial spin vaults**, **`9 mm` mid-air Lunar ballistic catches**, and zero-reset Lunar Immortal Arena ([visual_lunar_immortal_arena.png](file:///home/b/Desktop/project/test_robot_world/milestones/natural_capability_discovery_v2/visual_lunar_immortal_arena.png)).
- **`15°` Inclined Mountain Slope ([custom_robots/humanoid_slope15.xml](file:///home/b/Desktop/project/test_robot_world/custom_robots/humanoid_slope15.xml), $\hat{n}_0 = (\sin 15^\circ, 0, \cos 15^\circ) \ne +z$):**
  - `infer_coord_free_workspace_frame` inferred the exact tilted normal `(0.2588, 0, 0.9659)` (`8.44e-8` `qpos` parity) and solved downhill holds at **negative global `z = -0.12 m`** (`+0.43 m` above the slope plane).
  - Discovered **`1075°` upright standing slope pirouettes (`endCoM = 0.56 m`)**, **`7.52 m` (`1.88 m/s`) downhill bounding runs**, wide **two-foot downhill-skier `BallisticCatch` (`1.8 cm` error, `endCoM = 0.52 m`)**, uphill Stand-By stance (`bodyElev = 0.52 m, 6.72 bits`), and **uphill climbing recovery + `1.3 cm` hand ballistic catch** in the zero-reset Mountain-Slope Immortal Arena ([visual_slope15_immortal_arena.png](file:///home/b/Desktop/project/test_robot_world/milestones/natural_capability_discovery_v2/visual_slope15_immortal_arena.png)).
- **Deep-Space `0-g` Weightlessness ([custom_robots/humanoid_zero_g.xml](file:///home/b/Desktop/project/test_robot_world/custom_robots/humanoid_zero_g.xml), `g = 0.00 m/s^2`, zero collision surfaces):**
  - Exact Newtonian linear-momentum conservation (`0` `FAST_LOCOMOTION` skills accepted since $\mathbf{F}_{\text{ext}} \equiv \mathbf{0} \implies \mathbf{v}_{\text{CoM}} \equiv \mathbf{0}$, CoM pinned at `z = 1.76 m`).
  - Automatically discovered **Falling-Cat / Astronaut Non-Holonomic Zero-Angular-Momentum $SO(3)$ Self-Rotation** (`402°` around `axis = 2` and `284°` around `axis = 0` via cyclic limb tucking/sweeping with $\mathbf{L}_{\text{total}} \equiv \mathbf{0}$, arresting cleanly into `0.07 m/s` `ExoticFreeze` poses), plus **`3.1 cm` straight-line `0-g` projectile catching** and counter-recoil striking in the zero-reset `0-g` Immortal Arena ([visual_zerog_immortal_arena.png](file:///home/b/Desktop/project/test_robot_world/milestones/natural_capability_discovery_v2/visual_zerog_immortal_arena.png)).
- **3D Stepped Parkour / Bouldering Pedestal World ([custom_robots/humanoid_parkour_steps.xml](file:///home/b/Desktop/project/test_robot_world/custom_robots/humanoid_parkour_steps.xml), `+0.22 m → +0.46 m` stone staircase & `+0.28 m` vault block, Rounds 1–8 to `NAIVE_FULL`, `228` skills across `14/14` categories):**
  - **Emergent Terrain / Tool Use With Zero Block Rewards ([visual_parkour_round_04.png](file:///home/b/Desktop/project/test_robot_world/milestones/natural_capability_discovery_v2/visual_parkour_round_04.png) & [visual_parkour_round_08.png](file:///home/b/Desktop/project/test_robot_world/milestones/natural_capability_discovery_v2/visual_parkour_round_08.png)):** From flat supine on the `z = 0` floor, `UnassistedRise[head]` automatically climbed up the 2-step stone staircase into **calm two-foot bipedal standing atop the pedestal at `head = 1.27 m, CoM = 0.85 m`** (`+24 cm` higher than the physical flat-ground ceiling) AND climbed into a **two-contact inverted headstand/handstand directly on top of the stone staircase (`top = 1.33 m, CoM = 0.72 m`)**; `Hang&Stand[pelvis]` discovered a **vertical handstand atop the `+0.28 m` vault block (`z = 0.74 m`)**; `StandingPirouette` spun **`671°–1005°`** across/atop the stone steps (`endCoM = 0.55–0.75 m`); `BallisticCatch[l_foot]` performed an **inverted staircase shoulder-stand foot-juggling catch (`2.1 cm` intercept, `3.5 cm` hold)**; `HighBoundingRun` vaulted obstacles into upright running landings (`42` air ticks, `endCoM = 0.54 m`); `Hang&Stand[head]` discovered **effortless upright bench/bleacher sitting** (`0.96 m`); and `MartialStrike[r_foot]` delivered a `2.43 m/s` (`4 mm` error) staircase kick.
  - **Emergent Windbreak Shelter Hierarchy ([visual_parkour_standby_hierarchy.png](file:///home/b/Desktop/project/test_robot_world/milestones/natural_capability_discovery_v2/visual_parkour_standby_hierarchy.png)):** Empowerment selected an upright seated staircase perch / stepped standing reach (`0.55–0.66 m, 5.71–5.76 bits, Pain = 0.00–0.01`) in Calm Precision, a crouched back-against-riser guard (`0.39 m, Stab = 100%`) in Moderate Gusts, and **huddling low behind the vertical `+0.28 m` stone wall / trench (`0.17–0.28 m, Stab = 94%`) as a physical windbreak** in Violent Storms!
  - **Reached `r_goal = NAIVE_FULL` With Two General Terrain Principles:** (1) Vectorized coordinate-free `<worldbody>` solid-obstacle goal pushout (`project_points_outside_world_obstacles_gpu`, accelerating closed-loop RL holds/update from `6 → 1,125`, `solve_ema = 41.3%`, reaching **`r_goal = NAIVE_FULL`** by Round 8 at `169.1M` steps with `Surv3s = 50/115` and `elev = 30/84` held `3.0 s` by a single `0.2 ms` NN), and (2) intrinsic postural height $h_{\text{intrinsic}} = \operatorname{mean}_g(\mathbf{p}_g \cdot \hat{n}_0) - \min_g(\mathbf{p}_g \cdot \hat{n}_0)$ in `select_standby_posture` ([visual_parkour_immortal_arena.png](file:///home/b/Desktop/project/test_robot_world/milestones/natural_capability_discovery_v2/visual_parkour_immortal_arena.png)).

---

## 9. Plain-English Overview (Self-Contained High-School Physics Explanation)

Imagine dropping a brand-new robot with an unfamiliar body onto a smooth floor under gravity $g$. Nobody tells the algorithm which part is a "foot", a "hand", or a "head", or even which direction is "up". How does it figure out everything the body can do and learn a fast reflex brain?

1. **Measuring the body & floor automatically:** The program measures the robot's body span $L$ (in meters), total weight $W = Mg$ (in Newtons), and the push direction $\hat{n}_0$ of whatever surface it touches first. Every tolerance scales with $L$ (for example, holding within $0.05\,L$, or $5\%$ of body length).
2. **Imagining 512 futures in parallel ("GPU Lookahead / Dial-MPC"):** Just like a gymnast mentally testing movements, the graphics card simulates $512$ slightly different smooth motor-command curves ("splines") forward for about $1\text{ second}$ ($4\times$ the pendulum fall time $\sqrt{L/g}$), averages the best-scoring curves, takes a tiny real step ($0.08\text{ s}$), and repeats:
   - **Hang-and-Stand:** Gently supports a random body part at a 3D point with a virtual spring, gradually turns the spring force down to **strictly zero ($F_{\text{ext}} = 0$)**, and keeps any pose where the robot stays balanced on its own.
   - **Extreme Probes ($F_{\text{ext}} = 0$ from the start):** Tests pushing the center of mass as **high** as possible, jumping into **zero-contact flight**, sprinting **fast**, spinning rapidly around the body's own axes and **freezing still**, or combining them (like a `1283°` headspin into a vertical headstand!).
3. **Checking strict high-school physics (Conservation of Energy):** Tiny simulation time-steps can occasionally glitch if two body parts overlap and pop apart like a compressed spring. At every $0.004\text{ s}$ substep, we check the **First Law of Thermodynamics**: gain in potential energy ($Mgh$) plus kinetic energy ($\frac{1}{2}mv^2$) can never exceed the mechanical work ($\sum \tau \Delta\theta$) the motors could physically supply!
4. **Training a fast `0.2 ms` Reflex Brain ("Closed-Loop RL"):** Lookahead planning discovers great moves, while a neural network (`SE3MultiGeomActorCritic`) practices thousands of random `(body_part, 3D target)` tasks directly from its own body-frame sensors (closed-loop, on-policy PPO). Starting some trials `35%` and `68%` along discovered stand-up trajectories teaches the brain backward (`stand → crouch-to-stand → floor-to-stand`). Adding realistic **pain** (joint-limit/impact overload), **fatigue** (motor effort squared), and slight **motor noise** stops jittery movements and sharpens target accuracy from `10.4 cm` down to **`1.96 cm`**!

---

## 10. File Map of Deliverables

- [natural_discovery_engine.py](file:///home/b/Desktop/project/test_robot_world/natural_discovery_engine.py) — Unified resumable capability discovery (`Hang-and-Stand` + unassisted `Dial-MPC` extremes + `250 Hz` thermodynamic energy guard), backward-chaining GPU-PPO (with optional `--pain-weight`, `--fatigue-weight`, `--motor-noise`), and `EGL` visual audit renderer.
- [general_hang_rl_core.py](file:///home/b/Desktop/project/test_robot_world/general_hang_rl_core.py) — `MultiGeomVirtualHangerGpuStepper` (`@wp.kernel`), coordinate-axis-free workspace inference, bolted-frame `SE(3)` multi-geom observations, and `SE3MultiGeomActorCritic`.
- [play_immortal_arena.py](file:///home/b/Desktop/project/test_robot_world/play_immortal_arena.py) — Immortal zero-reset live 3D simulator (`AUTO-DIRECTOR` + keyboard triggers `[0..9, M, N]`, `HYBRID` GPU lookahead + pure `POLICY` reflex, 3D chasing, ballistic catching, striking, tricks, and self-righting).
- [discover_combinatorial_and_empowerment.py](file:///home/b/Desktop/project/test_robot_world/discover_combinatorial_and_empowerment.py) — Multi-axis combinatorial trick discovery (`HighPirouette`, `FlipOrCartwheel`, `FastSpinVault`, `HighBoundingRun`, `MartialStrike`, `BallisticCatch`, `ExoticFreeze`).
- [analyze_intrinsic_standby_empowerment.py](file:///home/b/Desktop/project/test_robot_world/analyze_intrinsic_standby_empowerment.py) — Information-theoretic SNR channel capacity & natural Stand-By posture hierarchy across `(Calm, Biological Athletic, Violent Storm)` regimes.
- [blind_env.py](file:///home/b/Desktop/project/test_robot_world/blind_env.py) & [custom_robots/scorpion_quad.xml](file:///home/b/Desktop/project/test_robot_world/custom_robots/scorpion_quad.xml) — Arbitrary `.xml` MJCF body loader and custom 12-geom quadruped-scorpion verification morphology.
- [watch_hang_rl.py](file:///home/b/Desktop/project/test_robot_world/watch_hang_rl.py) & [render_category_audit.py](file:///home/b/Desktop/project/test_robot_world/render_category_audit.py) — Live interactive closed-loop policy viewer and category filmstrip renderer.
- `milestones/natural_capability_discovery_v1/` & `milestones/natural_capability_discovery_v2/` — Compact versioned policies, playable `.npz` showcases, JSON reports, and visual audit sheets (`< 2.6 MB` per file).
