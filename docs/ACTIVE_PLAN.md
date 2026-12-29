# Active Execution Plan (`docs/ACTIVE_PLAN.md`)

> **Status:** `EXECUTING — Early-Stop-on-Mastery Across Remaining Tasks (Lowest-Point Jump, Spins, Upside-Down, Linear Modes)`
> **Core Directive:**
> 1. **Proven Minimal Solvers (`minimal_se3_modes.py` & `minimal_physics_jumps.py`) + Raw Imported Models (`commit a559a25`) + Common-Sense Geometry (`L_m`, `xml_up`/`xml_fwd`, `h_min_m`):** Zero custom per-robot trainers, zero actuator modifications, zero `core/` edits.
> 2. **Early-Stop on Consecutive Mastery (`--stop-on-mastery`):** Once a locomotion/spin mode runs consecutively for the full `30.0 s` `fp64` CPU free-floor verification with `100%` in-niche (`0` niche-gate errors), stop immediately and spend GPU compute on the next task rather than over-polishing speed. (Alternative initializations or `DOMiNO` inside the same niche gate can be explored afterward if time permits.)

---

## 1. Completed & Verified Baselines (Raw Models)

- **Unitree H1 — Upright Front High (`runs/unitree_h1/minimal_upright_front_high/free_floor_showcase.npz`):**
  - Mastered at `Upd 200` (`3.07 m/s`, `9 min`), reached **`5.55 m/s` (`+161.5 m / 30 s`, `100.0%` in-niche, `meanZ = 0.900 m`)** at `Upd 600` (emergent oblique-hip + chest-forward sprint using H1's `torso` yaw joint).
- **Pollen MicroDuck — Upright Front High (`runs/microduck/minimal_upright_front_high/free_floor_showcase.npz`):**
  - Mastered in **`50` updates (`96 s`)**: **`0.28 m/s` (`+8.46 m / 30 s`, `100.0%` in-niche, `meanZ = 0.145 m`)** clean upright 2-foot duck waddle; stopped immediately upon mastery to allocate compute to remaining tasks.

---

## 2. Remaining Task Queue (With Early-Stop & Visual Filmstrip Audit at Each Step)

1. **Task A (Step 5) — Highest Lowest-Point Jump (`03_highest_lowest_point`) on Unitree H1 & MicroDuck:**
   - Run `queries/minimal_physics_jumps.py --objectives 2` (`K = 1` dedicated specialist = `6x` faster, `1,344` GPU worlds, `--L-m 1.80` on H1 and `--L-m 0.264` on MicroDuck, `200` updates with `--eval-every 40`).
   - Visually inspect jump filmstrips and verify `watch.py` playable `.npz` on both bodies.
2. **Task B (Step 6) — Upright Spins Along Right Axis & Up Axis (H1 First, Then MicroDuck):**
   - Run `queries/minimal_se3_modes.py --stop-on-mastery --eval-every 40 --updates 320` on:
     - `00_up_axis_spin_walk` (`"up": "+xml_up"`, `"forward": "+xml_fwd"`, `"spin": "up_ccw"`, `"height": "high"`, `h_min_m`)
     - `01_up_axis_pure_spin` (`"up": "+xml_up"`, `"forward": "+xml_fwd"`, `"spin": "up_ccw"`, `"pure_spin": true`, `"height": "high"`, `h_min_m`)
     - `02_right_axis_forward_roll` (`"up": "+xml_up"`, `"forward": "+xml_fwd"`, `"spin": "right_fwd"`, `"height": "any"`)
   - First complete & visually inspect H1, then MicroDuck.
3. **Task C (Step 7) — Upside-Down Modes (`-xml_up`) on Unitree H1 & MicroDuck:**
   - Run `queries/minimal_se3_modes.py --stop-on-mastery --eval-every 40 --updates 320` on inverted front locomotion (`"up": "-xml_up"`, `"forward": "+xml_fwd"`, `"spin": "none"`) and inverted up-axis spin (`"up": "-xml_up"`, `"spin": "up_ccw"`), using common-sense inverted CoM height bounds so torso-folding while standing on knees cannot masquerade as upside-down.
4. **Task D (Step 8) — Remaining Upright Linear Motions (`Backward`, `Left`, `Right`) on Unitree H1 & MicroDuck:**
   - Run `queries/minimal_se3_modes.py --stop-on-mastery --eval-every 40 --updates 320` on `backward` (`"-xml_fwd"`), `sideways_left` (`"+xml_left"`), and `sideways_right` (`"-xml_left"`) with upright `h_min_m`.
