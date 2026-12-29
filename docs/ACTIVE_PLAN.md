# Active Execution Plan (`docs/ACTIVE_PLAN.md`)

> **Status:** `EXECUTING — Proven Minimal SE(3) Solver + Common-Sense Geometry on Raw Imported Models`
> **Core Directive:**
> 1. **Use What Already Proved to Work First (`queries/minimal_se3_modes.py`):** Revert custom per-robot task wrappers (`queries/task_biped_clean.py`), custom `foot_bodies`/`reference_bodies` biology hacks, and actuator edits so `configs/robots/unitree_h1.xml` and `configs/robots/microduck.xml` are the exact unmodified raw models from onboarding (`commit a559a25`). Run the proven self-contained general solver (`queries/minimal_se3_modes.py`: pure `r = (max(0, v_par) / v0) * niche_gate`, `r_fall = 0`, plain Gaussian `white` PPO, `M_ALGO = 1344`, `MBS = 1024`).
> 2. **Use Common Sense for `L`, `up`, `forward`, and `high` (Zero Blind Heuristic Traps):** Audit and verify `t = 0` standing pose, expanded body span `L`, local `up`/`forward` directions, and `h_min_m` visually before training so neither robot is spawned floating, tilted backward by asymmetric inertia axes, flipped upside-down, or allowed to knee-walk.

---

## 1. Common-Sense Geometry Audit & Exact Fixes (Why Each Exists)

Auditing raw `unitree_h1.xml` and `microduck.xml` (`commit a559a25`) inside `queries/minimal_se3_modes.py` caught three concrete geometry mismatches before running:

1. **Expanded Standing Size `L` vs Collapsed Zero-Control Crouch Size:**
   - **What happened:** Without a `<keyframe>`, `BlindRobotEnv` settled `unitree_h1.xml` under `ctrl = 0` into a folded crouch (`1.44 m` instead of its `1.80 m` standing height), while `microduck.xml`'s STL bounding-sphere `geom_rbound` inflated `L_span` to `0.310 m` instead of its `0.264 m` standing height.
   - **Common-sense fix:** Allow optional `"L_m"` in the query JSON (or true `m.qpos0` expanded mesh-vertex span): `L_m = 1.80` m for Unitree H1 (`v0 = 4.20 m/s`, `tau0 = 0.428 s`) and `L_m = 0.264` m for MicroDuck (`v0 = 1.61 m/s`, `tau0 = 0.164 s`).
2. **Exact STL Mesh Vertex Floor Contact (`mjGEOM_MESH`) in `_vertical_extents`:**
   - **What happened:** `_vertical_extents` fell back to `m.geom_rbound[gid]` on `mjGEOM_MESH` geoms, spawning MicroDuck hovering `3.2 cm` in mid-air (`seed_com_z = 0.163 m` vs true floor-standing `0.133 m`) and shifting automatic `h_min_m` above true standing height.
   - **Common-sense fix:** Compute exact mesh vertex projection along `n0_up` for `mjGEOM_MESH` geoms so both primitive and STL-mesh robots start with their soles kissing `z = 0`.
3. **Common-Sense `up`, `forward`, and `high` (`h_min_m`) in Query JSON:**
   - **What happened:**
     - On `microduck.xml`, principal inertia axis `+e3` points down (`-Z`, flipping the duck upside-down on its head), and `-e3` (`+rest_up`) is tilted `20.8°` from vertical due to asymmetric battery/neck mass (pitching the standing duck `20.8°` backward onto its heels). Meanwhile, `m.qpos0` in both XMLs is already standing straight upright on two feet facing `+X`.
     - On `unitree_h1.xml`, automatic `h_min_m = 0.694 m` (`collapse < 0.576 m`) left upright-torso kneeling (`CoM z = 0.607 m`) inside the allowed band.
   - **Common-sense fix:** Support `"xml_up"` / `"xml_fwd"` / `"xml_left"` (= exact `Rb(qpos0)^T @ world_axis`, `0.0°` inertia-tilt error) and optional explicit `"h_min_m"` in the query JSON:
     - **Unitree H1 (`configs/queries/h1_upright_front_high.json`):** `"L_m": 1.80`, `"up": "+xml_up"`, `"forward": "+xml_fwd"`, `"spin": "none"`, `"height": "high"`, `"h_min_m": 0.84` (standing CoM = `1.011 m`, deep 2-foot squat = `0.788 m`, kneeling = `0.607 m` < collapse `0.722 m`).
     - **Pollen MicroDuck (`configs/queries/microduck_upright_front_high.json`):** `"L_m": 0.264`, `"up": "+xml_up"`, `"forward": "+xml_fwd"`, `"spin": "none"`, `"height": "high"`, `"h_min_m": 0.108` (standing CoM = `0.133 m`, sitting/chin-on-floor = `0.045–0.075 m` < collapse `0.092 m`).

---

## 2. Execution Sequence (Strict Visual & Regression Checks First)

1. **Step 1 — Revert Custom Hacks & Commit Clean State:**
   - Restore `configs/robots/unitree_h1.xml`, `configs/robots/microduck.xml`, and `configs/biology/{unitree_h1,microduck}_biology.json` to raw `commit a559a25`; remove `queries/task_biped_clean.py` and revert its hooks in `queries/{run_modular,ppo_solver,exploration_strategies}.py`.
   - Apply the ~25-line general `mjGEOM_MESH` vertex floor-extent + `"xml_up"`/`"xml_fwd"`/`"h_min_m"`/`"L_m"` JSON support to `queries/minimal_se3_modes.py` (`0` changes to `core/`, `100%` identical behavior on existing `humanoid_neck` queries).
   - Commit to local `git` before running compute.
2. **Step 2 — Smoke Test, GPU/CPU Parity & Visual `t = 0` Verification:**
   - Confirm bit-for-bit unchanged mode geometry on `humanoid_neck` + `< 1e-4` GPU/CPU parity on raw `unitree_h1.xml` and `microduck.xml`.
   - Render and inspect `Round 0` filmstrips on both robots to confirm upright 2-foot floor contact facing `+X` before scaling updates.
3. **Step 3 — Dedicated Single-Mode Training (`minimal_se3_modes.py`) on Unitree H1 & MicroDuck:**
   - Run `queries/minimal_se3_modes.py` on `unitree_h1.xml` and `microduck.xml` (`1` mode = `100%` of `1,344` envs, `MBS = 1024`, atomic `latest.pt` + `checkpoint_resume.pt` + `free_floor_showcase.npz` every eval).
   - Visually inspect multi-frame filmstrips at intermediate checkpoints (`Upd 60, 180, ...`) — verify real 2-foot bipedal motion (`0` knee-walking, `0` face-sledding, `0` loopholes) and test `watch.py` end-to-end before sharing commands.
