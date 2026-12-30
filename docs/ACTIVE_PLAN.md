# Active Plan — Minimal Self-Contained MicroDuck Controller PoC (`docs/ACTIVE_PLAN.md`)

> **Status:** `READY FOR FINAL GO-AHEAD (Minimal 5-tap native MuJoCo passive viewer; soft non-foot contact cost; zero code modified yet)`

---

## 1. Exact Scope: Minimal Functional Proof of Concept on Pollen MicroDuck

- **Robot:** Unmodified raw [configs/robots/microduck.xml](configs/robots/microduck.xml) (`0.737 kg`, `L = 0.264 m`, `14` XL330 position servos, armless, `38%` mass in neck + head shell).
- **Designated Feet (`0` ground-contact cost):** `left_foot_collision` (`ankle_left`) and `right_foot_collision` (`ankle_right`), declared in `configs/controllers/microduck_poc.json`.
- **No `Relaxed` State:** Default state at startup is **`Ready / Stop`** (`walk_flag = 0`) — upright balanced stance on the two feet, zero horizontal drift, facing the current target heading $\psi^*$.
- **Simple Native `mujoco.viewer.launch_passive` Tap Controls (`0` custom OpenGL/GLFW boilerplate, `0` hotkey collisions with MuJoCo viewer):**
  1. **`Up-Arrow` (or `1`):** **Forward** — sets `walk_flag = 1` (walks forward along target heading $\psi^*$ until `Stop` is pressed).
  2. **`Down-Arrow` (or `2`):** **Stop / Ready** — sets `walk_flag = 0` (decelerates and holds quiet 2-foot `Ready` stance).
  3. **`Left-Arrow` (or `[` / `,`):** **Turn Left `45°`** — shifts $\psi^* \leftarrow \psi^* + 45^\circ$ (turns `+45°` in place if stopped, or steers `+45°` left if walking forward).
  4. **`Right-Arrow` (or `]` / `.`):** **Turn Right `45°`** — shifts $\psi^* \leftarrow \psi^* - 45^\circ$.
  5. **`0` (or `Enter`):** **Knockdown Test** — applies a strong random 3D force/torque push impulse to `trunk_base` / `jaw_soft` (`0` state resets) so we watch the policy self-right back onto its two feet and resume `Ready` (or resume walking if `walk_flag == 1`).

---

## 2. Observation & Command Interface (`100%` Onboard, Zero World-Origin Leak)

- **Onboard Proprioception + IMU + Touch:**
  - Body-frame gravity vector (`3`), body angular velocity (`3`), joint angle offsets (`14`), joint velocities (`14`), previous action (`14`), and per-link local touch/contact force indicators.
- **3-Scalar Ego-Centric Command Input:**
  - `(walk_flag, cos(psi* - psi_body), sin(psi* - psi_body))` where `walk_flag in {0, 1}` and `psi_body` is current heading yaw.

---

## 3. First-Principles Objective & Zero-Reset Training (`core/`)

1. **Physical Trade-Off Reward (`r = r_upright_task - c_non_foot - c_effort`):**
   - **Smooth Upright Task Term (`r_upright_task >= 0`):**
     - Smooth uprightness factor $g_{\text{up}} \in [0, 1]$ giving continuous gradient from lying flat (`0`) up to 2-foot standing height (`1`).
     - Multiplied by heading alignment $\to \psi^*$ and velocity tracking:
       - `walk_flag == 0` (**Ready / Stop / Turn-in-Place `±45°`**): rewards zero planar velocity ($\mathbf{v}_{xy} \to \mathbf{0}$) and zero residual yaw rate once $\Delta\psi \to 0$.
       - `walk_flag == 1` (**Forward**): rewards sustainable, stoppable 2-foot forward walking speed $v_{\text{fwd}} \to v^*$ along $\psi^*$ with zero lateral drift.
   - **Non-Foot Ground Contact Cost (`c_non_foot >= 0`):**
     - `0` on `left_foot_collision` & `right_foot_collision`.
     - On all other geoms: dimensionless touch + body-weight normal-force cost, $\alpha_{\text{touch}}\mathbb{I}(F_{\text{nf}} > 0) + \alpha_{\text{force}}(F_{\text{nf}} / (M g))$.
     - Because episodes **never terminate/reset on falls**, lying on the floor continuously pays $c_{\text{non-foot}}$ for `0` reward, so the policy freely accepts `~0.5 s` of gentle neck/head/trunk push-off cost to self-right onto its two feet and stays `100%` foot-only during standing, walking, `±45°` turning, and stopping.
2. **Multi-Seed Hardware-Invariant PPO:**
   - `R = 4` independent parallel policy seeds (`GroupedLinear` `bmm`), mixed initial poses (`50%` upright `Ready`, `50%` random 3D fallen poses), random mid-episode command toggles (`Stop <-> Forward`, `±45°` turns), and random mid-episode knockdown pushes (`0` fall resets).
3. **Authoritative `fp64` CPU Closed-Loop Acceptance Test:**
   - One continuous `60 s` zero-reset `fp64` CPU scripted torture episode (`Fallen Drop -> Self-Right to Ready -> Forward -> Stop -> Turn +45°/+90° -> Turn -45° -> Forward+Turn -> Hard Knockdown Push -> Self-Right -> Stop`), saved as both playable `watch.py` `.npz` / `.mp4` and interactive `play_controller.py`.

---

## 4. Clean Deliverables

1. `configs/controllers/microduck_poc.json` — human-readable robot + `support_parts` spec.
2. General zero-reset controllable policy trainer `build_controller.py` (`--resume` ready, immediate `Round 0` checkpoint).
3. Self-contained `runs/microduck/controller_poc/controller.pt` (`act(obs, walk_flag, target_yaw)`).
4. `play_controller.py` — lightweight native `mujoco.viewer.launch_passive` `60 FPS` interactive simulator (`Up` forward, `Down` stop, `Left` `+45°`, `Right` `-45°`, `0`/`Enter` knockdown).
