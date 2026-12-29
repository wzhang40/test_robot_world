# Active Execution Plan (`docs/ACTIVE_PLAN.md`)

> **Status:** `APPROVED — Executing Step-by-Step on Both Unitree H1 & MicroDuck`
> **Aligned User Decisions:**
> 1. **MicroDuck Model:** Use Pollen Robotics' official full-collision MJCF + `.stl` meshes from `pollen-robotics/microduck_rl` (`robot_allcollisions.xml`) with `<position inheritrange="1.0"/>` and exact `kp = 0.55`, `±0.96 N·m` XL330 limits, stripping non-blind sensors.
> 2. **Execution Order:** Finish **both** `unitree_h1` and `microduck` on each step (`Step 0 -> Step 1 -> Step 2 -> Step 3 -> Step 4 -> Step 5 -> Step 6 [H1 first, then MicroDuck] -> Step 7 -> Step 8`), sharing verified playable `.npz` files + `watch.py` commands as each step completes and skipping cleanly if any sub-task hits a physical infeasibility block.
> 3. **Hardware Noise & Physical Limits (Datasheet-Derived in `configs/biology/`):**
>    - **Unitree H1 (`47 kg`, industrial PMSM `14–15 bit` encoders + MEMS IMU):** `motor_noise = 0.02` (`2%` torque ripple/variability), `sensor_noise = 0.015` (IMU/encoder noise + slow drift), full XML torque/joint limits + structural overload `pain`.
>    - **Pollen MicroDuck (`0.65 kg`, Dynamixel XL330 `12-bit` spur-gear servos on `2S` LiPo + lightweight frame IMU):** `motor_noise = 0.03` (`3%` voltage-sag/backlash actuation variability), `sensor_noise = 0.02` (vibration/IMU noise + drift), full XML `±0.96 N·m` / `kp = 0.55` / frictionloss / armature limits + structural overload `pain`.

---

## 0. Goal & Why Each Decision Exists

Test true zero-prior body-generality on two real-world robot designs spanning a **`~70x` mass ratio** and completely different actuation physics — **without touching `core/` morphology rules and without using vision or privileged external sensors**:

1. **Unitree H1 (`google-deepmind/mujoco_menagerie/unitree_h1`):** `~47 kg`, `~1.80 m` tall full-scale humanoid, `19` direct-torque `<motor>` joints (`±18` to `±300 N·m`; `1`-DoF pitch ankles, `4`-DoF arms, no head/wrists), `100%` primitive collision geoms.
2. **Pollen Robotics MicroDuck (`pollen-robotics/microduck_rl`):** `~0.65 kg`, `~0.22 m` tall mini biped duck, `14` XL330 `<position>` servos (`5` per leg + `4`-DoF neck/head counterweight, **zero arms**).

---

## Step 0 — Hardware Config Onboarding & `< 1e-4` GPU/CPU Parity Gate (`configs/` Only)
- Vendor `configs/robots/unitree_h1.xml` (`+ assets/unitree_h1/*.stl`) and `configs/robots/microduck.xml` (`+ assets/microduck/*.stl`), plus `configs/biology/{unitree_h1,microduck}_biology.json`.
- Strip non-blind sensors (`framequat`, `velocimeter`, `subtreeangmom`); use only `BlindRobotEnv` 3-axis accelerometer + 3-axis gyro + full-body tactile skin + joint proprioception.
- Ensure `BlindRobotEnv` tactile skin AABB wraps `mjGEOM_MESH` collision hulls accurately, run `< 1e-4` GPU (`MJWarp`) vs `fp64` CPU parity checks, and visually inspect initial renders.

## Step 1 — Multi-Geom Hang-and-Hold (`F_ext -> 0`) Across Body Parts & Nearby 3D Space
- Run `core/general_hang_rl_core.py` Stage-1 Multi-Geom Static-Hang Discovery across all physical collision geoms and nearby 3D workspace targets (probing both upright and inverted basins), verifying `>= 2.0 s` (`50` ticks) zero-force holds (`xfrc_applied === 0`) on `fp64` CPU.
- Export & test `watch.py` playable `.npz` for **both** `unitree_h1` and `microduck`.

## Step 2 — Ready Position Selection From Hang-and-Hold (`Empowerment-Ranked`)
- Run `core/standby_empowerment.py` over Step 1's zero-force posture banks under `BIOLOGICAL_ATHLETIC` noise/pain to rank and select $s_{\text{ready}}^+$ (`ready_pose.pt` + playable `.npz`) for **both** `unitree_h1` and `microduck` (falling back to calm ground/hang pose if needed).

## Step 3 — Closed-Loop Recovery to Ready Position From Any Position
- Train `ModularActorCritic` PPO + `1/f` `pink_adaptive` exploration (`queries/task_recovery.py`) from diverse floor drops (`40%`), Step-1 hang states (`40%`), and perturbed Ready (`20%`) under hardware limits & noise for **both** `unitree_h1` and `microduck`.
- Export & test `fp64` CPU multi-drop recovery playable `.npz` for both bodies.

## Step 4 — Fastest Forward Locomotion From Ready (With All Physics, Hardware Limits & Noise)
- Start from $s_{\text{ready}}^+$, maximize forward speed facing front (`r = (max(0, v_fwd)/v_0) * gate - w_pain * pain`) with hardware torque/joint limits, `motor_noise`, and `sensor_noise` active in both GPU training and `30 s` `fp64` CPU evaluation for **both** `unitree_h1` and `microduck`.
- Export & test playable `.npz` + visual filmstrip for both bodies.

## Step 5 — Highest Lowest-Point Jump (`03_highest_lowest_point`) From Ready
- Run Objective `#3` (`03_highest_lowest_point` = whole-body floor clearance $\max_t \min_g z_{\text{bottom},g}(t)$) from $s_{\text{ready}}^+$ with `pink_adaptive` and hardware limits/noise on **both** `unitree_h1` and `microduck`.
- Export & test `250 Hz`-substep `fp64` CPU playable `.npz` + visual filmstrip for both bodies.

## Step 6 — Right-Axis & Up-Axis Spins (Unitree H1 First, Then MicroDuck)
- Run right-axis pitch spin and up-axis yaw spin from $s_{\text{ready}}^+$ under hardware limits & noise on **`unitree_h1` first**, then **`microduck`**, exporting & testing playable `.npz` bundles.

## Step 7 — Upside-Down Counterparts of Steps 1–6
- Run inverted `Hang -> F_ext=0`, select Inverted Ready $s_{\text{ready}}^-$ (or fall back to inverted hang/ground start if static inverted hold is physically torque-limited), recovery, inverted forward motion, inverted lowest-point jump, and inverted spins on both bodies.

## Step 8 — Full Linear Motion Grid (Time Permitting)
- Run the `16`-mode bilateral-symmetric `no-spin` linear-motion grid under hardware limits & noise.

---

## Deferred Backlog (Preserved From Previous `ACTIVE_PLAN.md`)
- Hardware-independent virtual batching (`M = 1024, MBS = 1024` decoupled from VRAM) & parameter-free advantage-weighted temperature adaptation.
- `1,000`-update `pink` `6`-jump comparison & constrained athletic jump grid on `humanoid_neck`.
