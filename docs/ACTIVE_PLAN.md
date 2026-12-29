# Active Execution Plan (`docs/ACTIVE_PLAN.md`)

> **Status:** `EXECUTING — Zero Code Edits: Multi-Agent Independent JSON Replicas + External Full-30s Mastery Monitoring`
> **Core Directive:**
> 1. **Zero Python / Algorithm Edits (`0` Code Changes):** Do not modify `core/` or `queries/*.py` (preventing new bugs; `core/` consolidation will only happen after rigorous regression testing). Do not use internal `--stop-on-mastery`.
> 2. **Multiple Independent Agents Without Weight Sharing via Pure JSON Replicas:** `MultiModeActorCritic(K, ...)` already initializes and trains `K` 100% independent networks in parallel (`0` shared weights, `0` shared obs stats, `0` shared state pools). Listing `R` independent replicas of a trick in the query `.json` trains `R` independent agents simultaneously with zero code edits.
> 3. **External Strict `30.0 s` Mastery Monitoring:** Run with high update ceiling (`--updates 600..800 --eval-every 40`) and monitor externally at each checkpoint:
>    - **Linear tricks:** At least one agent completes the **entire `30.0 s` `fp64` CPU episode (`fell == False`, `100.0%` in-niche, `0` niche-gate errors)**, verified visually in filmstrips.
>    - **Spin tricks:** At least one agent completes the **entire `30.0 s` episode (`100.0%` in-niche)** AND completes **`>= 5` net monotonic full `360°` whole-body rotations** on **both** `root` (`pelvis`/`trunk_base`) and `bolt_body` (ruling out halfway-and-back oscillation).
>    - **If stuck for multiple eval cycles:** Re-initialize cleanly by restarting with a fresh `--seed` (`0` code edits).

---

## 1. Already Strictly Mastered (`30.0 / 30.0 s`, `100.0%` In-Niche, Whole-Body Verified)

- **Unitree H1:**
  1. `upright_front_high`: **`5.55 m/s`** (`+161.5 m / 30 s`, `100.0%` in-niche)
  2. `upright_back_high`: **`2.57 m/s`** (`+75.6 m / 30 s`, `100.0%` in-niche)
  3. `upright_right_high`: **`3.47 m/s`** (`+101.3 m / 30 s`, `100.0%` in-niche)
  4. `up_axis_pure_spin`: **`14.62 rad/s`** (`+69.1` full `360°` whole-body rotations / `30 s`, `100.0%` in-niche)
  5. Vertical Jumps: `01_highest_point = 2.416 m`, `02_highest_com = 1.510 m` (`1.227 m` floor clearance)
- **Pollen MicroDuck:**
  1. `upright_front_high`: **`0.28 m/s`** (`+8.5 m / 30 s`, `100.0%` in-niche)
  2. `up_axis_spin_walk`: **`0.72 m/s`** (`+21.4 m / 30 s` + `+45.1` full `360°` whole-body rotations / `30 s`, `100.0%` in-niche)
  3. `up_axis_pure_spin`: **`7.80 rad/s`** (`+37.3` full `360°` whole-body rotations / `30 s`, `100.0%` in-niche)
  4. Jumps: `03_highest_lowest_point = 0.070 m` (`t_air = 0.136 s`), `01_highest_point = 0.339 m`, `02_highest_com = 0.187 m`

---

## 2. Multi-Agent Training Queue for Remaining Unmastered Tricks (`0` Code Edits)

1. **Run 1 — MicroDuck Upright `backward`, `left`, `right` (`2` independent agents x `3` directions = `6` parallel agents):**
   - `configs/queries/microduck_linear_back_left_right_6agents.json` (`--parallel-modes 6 --updates 600 --eval-every 40`).
   - Stop externally once at least 1 agent in each feasible direction holds `30.0 / 30.0 s` (`100.0%` in-niche).
2. **Run 2 — Unitree H1 `upright_left_high` + `up_axis_spin_walk` (`3` independent agents x `2` tricks = `6` parallel agents):**
   - `configs/queries/h1_left_and_upspin_6agents.json` (`--parallel-modes 6 --updates 800 --eval-every 40`).
   - Stop externally once at least 1 `upright_left_high` agent AND at least 1 `up_axis_spin_walk` agent (`>= 5` full whole-body rotations) hold `30.0 / 30.0 s` (`100.0%` in-niche).
3. **Run 3 — Unitree H1 `right_axis_forward_roll` (`4` independent agents in parallel):**
   - `configs/queries/h1_right_roll_4agents.json` (`--parallel-modes 4 --updates 800 --eval-every 40`).
   - Externally verify unwrapped `pelvis` (`root`) revolutions `>= 5` full `360°` turns over `30.0 s` (re-seeding with `--seed` if agents stall in torso-yaw oscillation).
