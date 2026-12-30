# Active Plan — Staged Camera-Target Zero-Reset Controllers (`docs/ACTIVE_PLAN.md`)

> **Status:** `ALIGNED STAGED PLAN — Ready to Execute Upon User "Go Ahead"`

---

## 1. Core Concept: Mounted Camera Frame Objective ("Physical Self-Righting Gimbal")

Instead of body-specific definitions of `"standing"`, `"robot up"`, and `"robot front"`, a user mounts a virtual **Camera Site** $\mathcal{C} = (\mathbf{p}_{\text{cam}}, R_{\text{cam}})$ on a chosen link of any robot (`R_cam = [r_cam, u_cam, f_cam]`: image-right, image-up, lens-forward) and commands:
1. **Camera Orientation $R_{\text{cam}}^*$:** lens facing direction $\mathbf{f}^*$ + level image-up vector $\mathbf{u}^*$ (default $+\mathbf{n}_{\text{up}}$),
2. **Camera Height $h^*$:** target elevation above the ground,
3. **Camera Velocity $\mathbf{v}^*$:** target velocity vector ($\mathbf{0}$ for `Stop / Ready`, $v^*\,\mathbf{f}^*$ for `Forward`).

The robot's sole objective is to **track $(R_{\text{cam}}^*, h^*, \mathbf{v}^*)$ as closely as physics allows**, while paying `0` ground-contact cost on designated `support_parts` (feet) and dimensionless touch + body-weight normal-force cost (`c_non_foot`) on all other body parts (self-paced by `0.25 + 0.75 * live_foot_only_ema` during training, evaluated at full `1.0x` on `fp64` CPU).

### Why Each Mathematical Choice Exists
- **100% Identical Code Across All Robots AND Across Option B / Option A (JSON-Only Input Config):**
  - Every robot (`MicroDuck` + all `12` MuJoCo Gallery legged robots) and both `Option B` and `Option A` run the **exact same** `build_controller.py`, `core/zero_reset_controller.py`, and `play_controller.py` with **zero per-robot or per-option `if` branches**.
  - Only `configs/controllers/<name>.json` changes:
    - Hardware & camera spot: `robot`, `ready_keyframe` (optional standing keyframe), `camera_body`, `camera_pos_local`, `up_axis`, `forward_axis`, `support_parts`.
    - Command ranges: `height_scale_range`, `pitch_deg_range`, `walk_speed_froude_range`. `Option B` simply sets `[c, c]` (point intervals: `[1.0, 1.0]`, `[0.0, 0.0]`, `[0.16, 0.16]`), while `Option A` sets `[min, max]` intervals on the exact same uniform sampler and 10-number camera input.
- **Camera-frame inputs (`10` dimensionless numbers — identical wiring for Option B and Option A):**
  $\mathbf{u}_{\text{local}}^* = R_{\text{cam}}^\top \mathbf{u}^*$ (`3`), $\mathbf{f}_{\text{local}}^* = R_{\text{cam}}^\top \mathbf{f}^*$ (`3`), $(h^* - h_{\text{cam}})/L$ (`1`), and $R_{\text{cam}}^\top (\mathbf{v}^* / v_0)$ (`3`). Gives exact compass ($SO(2)$) invariance and requires zero architecture change when moving from Option B to Option A.
- **Smooth non-vanishing Lorentzian / Cauchy tracking curves $\frac{1}{1 + (e/\sigma)^2}$ for height & velocity:**
  - Smooth zero-slope peak at $e = 0$ (no cusp jitter around target height or zero speed),
  - Bounded strictly in $(0, 1]$ (never explodes under `2.4x–3.0x BW` knockdown shoves),
  - **Non-vanishing gradient at large error** (unlike narrow Gaussians $e^{-(e/\sigma)^2}$ whose slope dies to `0` far away) — so both flat-on-floor recovery and out-of-reach user requests in Option A smoothly pull the robot to do the best its physics allows.
- **Scale-free $\tau_0 = \sqrt{L/g}$ timing:**
  Control step $\Delta t \approx 0.22\,\tau_0$ (`frame_skip = max(1, round(0.22 * tau_0 / xml_timestep))`), Half-A fall window $= 2.5\,\tau_0$, `fallen_bank` floor settle $= 1.5\,\tau_0$, discount $\gamma = \exp(-\Delta t / (30\,\tau_0))$, and dimensionless joint stillness $(\dot{q}/\omega_0)^2$ so every body scale and XML `timestep` (`0.0005 s` Cassie to `0.004 s` MicroDuck) runs under identical dimensionless math.

---

## 2. Three-Stage Execution Roadmap (Strict One-by-One Verification Gates)

### Stage 1 — Validate Option B on MicroDuck First (Familiar Benchmark Regression Gate)
- **What:** Mount the camera on raw Pollen MicroDuck ([configs/robots/microduck.xml](configs/robots/microduck.xml)) in its upright example pose (`h*` = default standing camera height, level horizon, 5-key live commands: `Stop/Ready`, `Forward`, `Left +45°`, `Right -45°`, `0` `2.4x BW` Knockdown). Train `4` seeds and evaluate on `fp64` CPU + visual filmstrip + live `play_controller.py`.
- **Pass Gate (Must Match or Beat Current MicroDuck PoC Baseline):**
  - `4 / 4` fallen self-righting (`prone`, `supine`, `right_side`, `left_side`) onto 2 feet,
  - `8 / 8` `2.4x BW` 8-direction knockdown shove recovery (`0` resets),
  - `~0%` non-foot ground contact during normal standing, walking (`~0.25 m/s`), `±45°` turning, and stopping (`v_stop <= 0.03 m/s`),
  - Visually clean forward bipedal gait (no neck-twisted sideways crab-walk cheat).
  - *If Option B fails to match current MicroDuck performance, diagnose and fix on MicroDuck before touching any other robot.*

### Stage 2 — Solve the `12` MuJoCo Gallery Legged Robots One by One (Option B)
Once Stage 1 passes, onboard and solve each official `mujoco.readthedocs.io/en/stable/models.html` legged robot **one by one**, using Menagerie's official example visualization pose/keyframe to define camera `(up, front, h*)` (confirmed visually via `MUJOCO_GL=egl` snapshot before training):
1. **Unitree Go1** (`unitree_go1`, `12` `<position>`, `home`)
2. **Unitree A1** (`unitree_a1`, `12` `<position>`, `home`)
3. **Unitree Go2** (`unitree_go2`, `12` `<motor>` `kp=0`, `home`)
4. **Google Barkour vB** (`google_barkour_vb`, `12` `<general>`, `home`)
5. **Google Barkour v0** (`google_barkour_v0`, `12` `<general>`, `dt=0.001 s`, `standing`)
6. **ANYbotics ANYmal C** (`anybotics_anymal_c`, `12` `<position>`)
7. **ANYbotics ANYmal B** (`anybotics_anymal_b`, `12` `<position>`)
8. **Boston Dynamics Spot** (`boston_dynamics_spot`, `12` `<position>`, `home`)
9. **Robotis OP3** (`robotis_op3`, `20` `<position>`)
10. **Unitree G1** (`unitree_g1`, `29` `<position>`, `stand`)
11. **Unitree H1** (`unitree_h1`, `19` `<motor>` `kp=0`, `home`)
12. **Agility Cassie** (`agility_cassie`, `10` `<motor>` `kp=0`, `dt=0.0005 s`, `<equality>` 4-bar linkage, armless)

**Per-Robot Deliverable Gate Before Advancing to Next Robot:**
- `< 1e-4` GPU vs `fp64` CPU parity check,
- Visual filmstrip audit + `fp64` closed-loop torture & knockdown audit (reporting exact physical boundaries honestly if an armless/narrow-hip body like Cassie has a flat-floor physical sink),
- End-to-end tested `play_controller.py --controller milestones/controllers/<robot>_cam_controller.pt` + `watch.py` playable `.npz`,
- Compact `512×288 @ 25 FPS` `.mp4` added to `milestones/highlights_by_body/index.html` and committed/pushed to GitHub.

### Stage 3 — Upgrade to Option A (Live Adjustable Camera Height, Gaze Pitch/Yaw, & Speed)
1. **Test Option A on MicroDuck first** (training over variable `(h*, pitch*, yaw*, v*)` commands including out-of-reach targets to verify smooth crouch $\leftrightarrow$ stand $\leftrightarrow$ tiptoe, gaze pitch/yaw, variable speed, stop, and knockdown self-righting in `play_controller.py`).
2. Once verified on MicroDuck, solve Option A **one by one** across the `12` MuJoCo Gallery legged robots with full playable controllers and highlight videos.
