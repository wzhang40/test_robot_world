# Active Execution Plan (`docs/ACTIVE_PLAN.md`)

> **Status:** `EXECUTING — Strict Sequential Mastery (Complete & Visually Verify Each Task Before Moving On)`
> **Core Directive:**
> 1. **Forget Hang-and-Hold, Recovery-From-Pretzels, and Moment-of-Inertia Axes:** Define local directions (`up`, `forward`, `right`), standing postures (`home` keyframe with feet barely kissing `z = 0` and CoM centered over the soles), and foot support links (`foot_bodies`) using **common sense** from each robot's real geometry (`Unitree H1` = humanoid; `Pollen MicroDuck` = duck), stored cleanly in `configs/robots/` and `configs/biology/` (`0` edits to `core/`).
> 2. **Strict Sequential Execution — Zero Skipping:** Completely solve and **visually verify** (natural, non-loophole, real-hardware-sensible motion in 3D filmstrips + end-to-end tested `watch.py` playable `.npz`) **one task on both H1 and MicroDuck before moving to the next**.

---

## 1. Why the Previous Runs Produced Nonsensical Loopholes (And How Each Fix Solves It)

1. **Raw `25 Hz` Open-Loop `<motor>` Torque on H1 vs Real Hardware Motor-Driver PD Impedance:**
   - **Why:** Real Unitree H1 motors (and `unitree_rl_gym` / MuJoCo Playground) run a high-rate inner PD impedance loop $\tau = \text{clip}(K_p(q_{\text{des}} - q) - K_d \dot{q}, -\tau_{\max}, +\tau_{\max})$. Raw `25 Hz` open-loop torques (`kp = 0`) collapsed under gravity or slammed `13/19` joints into mechanical hard stops.
   - **What:** Configure `configs/robots/unitree_h1.xml` with `<position>` impedance actuators (`hips/torso kp=150, kd=3.5`; `knees kp=200, kd=4.5`; `ankles kp=50, kd=2.5`; `shoulders kp=40, kd=1.5`; `shoulder_yaw/elbows kp=20, kd=1.0`) **strictly clamped via `forcerange` to H1's exact physical torque limits (`±200, ±300, ±40, ±18 N·m`)**. Keep MicroDuck's exact XL330 `<position kp="0.55" forcerange="-0.96 0.96"/>`.
2. **Centered Common-Sense Upright Standing Keyframe (`<keyframe name="home">`):**
   - **Why:** Dropping `qpos0` straight-legged with zero control knocked both robots off balance at `t = 0`.
   - **What:** Set `<key name="home">` with flat soles kissing `z = 0.0002 m` and CoM centered directly over the foot soles (`H1`: `hip_pitch=-0.25, knee=+0.70, ankle=-0.45`, arms relaxed at sides `shoulder_pitch=+0.20, elbow=+1.20`, `z=0.9921 m`; `MicroDuck`: Pollen `HOME` stance `hip_roll=∓5°, hip_pitch=∓22°, knee=0°, ankle=±22°, neck_pitch=+20°, head_pitch=+20°`, `z=0.1186 m`).
3. **Multi-Link Common-Sense Orientation & Strict Feet-Only Floor Contact (Closing All Posture Loopholes):**
   - **Why:** Single-link `torso_link` inertia axes + `height: any` allowed H1 to knee-walk or fold its torso upside-down between right-side-up knees, and allowed MicroDuck to toboggan-slide on its yellow head.
   - **What:** Store `reference_bodies` (`["pelvis", "torso_link"]` on H1; `["trunk_base", "jaw_soft"]` on MicroDuck) and `foot_bodies` (`["left_ankle_link", "right_ankle_link"]` on H1; `["ankle_left", "ankle_right"]` on MicroDuck) in `configs/biology/<robot>_biology.json`. Require **all** `reference_bodies` to maintain `up` and `forward` alignment, and **immediately terminate (`failed = True`) if any non-foot collision geom touches the floor** during upright tasks.
4. **First-Principles Anti-Dive Baseline, Smoothness, Hardware Pain Ceiling & Gentle Exploration (`t_max <= 0.40`):**
   - **Why:** With $\gamma = 0.992$ ($1/(1-\gamma) = 125$ steps), a `1 s` (`25`-step) free-fall forward dive at $0.45\,v_0$ earned return $\approx 10.3$, beating a careful balanced walk at $0.06\,v_0$ ($125 \times 0.06 = 7.5$). Meanwhile `pink_adaptive` heating to `T = 1.65` applied `±90°` random servo kicks that knocked 2-foot walkers over.
   - **What:**
     - Analytical upright-standing baseline $b_0 = 0.20 > \frac{T_{\text{dive}}}{1/(1-\gamma)}\frac{v_{\text{dive}}}{v_0} \approx 0.10$ inside the multiplicative posture gate so staying upright on two feet **always** strictly beats diving/falling, while forward speed $v_{\text{fwd}}/v_0$ strictly beats standing still.
     - Action-rate smoothness penalty (`||a_t - a_{t-1}||^2 / A`), mild `q_home` upper-body posture anchor (`0.08`), strict hardware pain gate `exp(-1.0 * pain)` + termination on `pain > 4.0`, and bounded exploration temperature (`t_max = 0.40`) so explorers probe footsteps without ragdoll thrashing.

---

## 2. Strict Un-Skipped Task Sequence (Both Unitree H1 & MicroDuck at Each Stage)

### Task 1 — True Upright 2-Foot Quiet Standing (`30 s` Under Hardware Noise & External Pushes)
- Train closed-loop blind upright balance from `home` keyframe under datasheet `motor_noise`, `sensor_noise`, initial pose jitter, and random horizontal 3D push impulses during training.
- **Completion Gate (Must Pass Visually on Both H1 & MicroDuck Before Task 2):** `30.0 s` continuous 2-foot stand in `fp64` CPU (`xfrc_applied === 0`, hardware noise on), `0` non-foot floor contacts, calm natural human/duck posture (`min_up_cos >= 0.93`, low pain, zero chatter), `watch.py` verified.

### Task 2 — True Upright Bipedal Forward Walking / Fast Walking Facing Front (Feet-Only)
- Warm-start directly from Task 1's verified standing policy weights so the agent begins already balanced on two feet.
- Optimize forward speed facing `+X` with strict feet-only floor contact, both `pelvis`+`torso` (H1) and `trunk`+`head` (MicroDuck) upright & facing front, natural arm/neck calm, and full hardware torque/noise/pain limits.
- **Completion Gate (Must Pass Visually on Both H1 & MicroDuck Before Task 3):** Clean, natural alternating 2-foot bipedal walking/running sustained for a full `30.0 s` in `fp64` CPU (`0` knee-walking, `0` face-sledding, `0` falls), visually inspected in multi-frame filmstrips and `watch.py` verified.

### Task 3 — Controlled Upright Jump From Standing (Highest Lowest-Point Clearance + 2-Foot Upright Landing)
- Only start after Task 2 passes. Start from upright 2-foot standing, maximize whole-body floor clearance (`lowest point`) **gated on landing back upright onto two feet and holding standing balance** (zero kamikaze flips or head crashes, `pain <= 4.0`).

### Task 4 — Upright Spins (Up-Axis Yaw Turn-in-Place on Two Feet First; H1 First, Then MicroDuck)
- Only start after Task 3 passes. Train controlled upright 2-foot yaw spinning around `+Z` (`up` axis) on H1 first, then MicroDuck, followed by hardware-safe right-axis spin assessment.

### Task 5 — Remaining Linear Directions & Physical Feasibility Modes
- Only start after Task 4 passes. Train clean 2-foot backward walking and lateral sidestepping (`left`/`right`) on both robots, plus non-loophole upside-down evaluation where physically torque-feasible.
