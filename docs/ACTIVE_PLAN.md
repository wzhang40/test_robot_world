# Active Execution Plan (`docs/ACTIVE_PLAN.md`)

> **Status:** `WAVES 1–5 COMPLETED (48 STRICTLY MASTERED TRICKS: 24 H1 + 24 MICRODUCK!) -> EXECUTING WAVE 6`
> **Core Directive (`0` Code Edits):**
> 1. **Zero Python / Algorithm Edits:** Keep `core/` and `queries/*.py` frozen while discovering new tricks via pure JSON multi-agent configurations.
> 2. **Mastered-Only Highlight Rule:** Only tricks that survive the full `30.0 s` `fp64` CPU free-floor episode (`xfrc_applied === 0`, `fell == False`, visual filmstrip audited, `>= 5` monotonic whole-body `360°` revolutions on both `root` and `bolt_body` for spins) qualify as mastered.

---

## 1. Cumulative Mastered Tricks (`24` Unitree H1 + `24` Pollen MicroDuck = `48` Verified Skills)

- **Wave 1 (`commit b5b1707`, published in `milestones/highlights_by_body/`):** `10` H1 + `10` MicroDuck = `20` tricks.
- **Wave 2 (`commit 44d1051`):** `+3` H1 + `+3` MicroDuck = `+6` tricks.
- **Wave 3 (`commit 0afa5bf`):** `+6` H1 (`3` SE(3) + `3` jumps) + `+6` MicroDuck (`3` SE(3) + `3` jumps) = `+12` tricks.
- **Wave 4 (`commit 27c3167`):** `+3` H1 + `+3` MicroDuck = `+6` tricks.
- **Wave 5 (`+4` Strictly Whole-Body Verified Tricks; `2` non-rotating/precessing candidates rejected by whole-body unwrapped spin audit):**
  - **Unitree H1 (`+2` new tricks in `runs/unitree_h1/minimal_wave5_cwspin_backroll_windmill/free_floor_showcase.npz`):**
    23. `upright_cw_spin_walk` (`a0`, clip `0`): **`4.22 m/s`** (`+121.3 m / 30 s`) + **`8.00 rad/s`** (**`-37.5` `pelvis` / `-37.9` `torso` clockwise `360°` revolutions**, `100%` in-niche, `CoT = 1.28`)
    24. `prone_breakdance_windmill` (`a0`, clip `4`): **`2.70 m/s`** (`+79.6 m / 30 s`) + **`4.01 rad/s`** (**`+18.4` whole-body `360°` revolutions**, `100%` in-niche; `a1` clip `5` also `+19.8` revs at `2.41 m/s`)
    *(Rejected by spin audit: `right_axis_backroll` clips `2,3` had `+0.09` / `+0.20` torso revolutions — waist precession rather than whole-body somersaults.)*
  - **Pollen MicroDuck (`+2` new tricks in `runs/microduck/minimal_wave5_cartwheel_windmill_cwpure/free_floor_showcase.npz`):**
    23. `sideways_cartwheel` (`a0`, clip `0`): **`0.95 m/s`** (`+28.4 m / 30 s`) + **`9.74 rad/s`** (**`+46.5` whole-body `360°` revolutions** around `Y`, `100%` in-niche; `a1` clip `1` also `+49.7` revs at `0.87 m/s`)
    24. `upright_cw_pure_spin` (`a1`, clip `5`): **`14.70 rad/s` (`2.34 rev/s` = `-71.6` clockwise whole-body `360°` revolutions in `30 s`)**, stationary (`v = -0.002 m/s`, `travel = +0.49 m / 30 s`, `100%` in-niche)
    *(Rejected by spin audit: `prone_breakdance_windmill` clip `3` oscillated yaw `+0.13` net revs without full `360°` turns.)*

---

## 2. Wave-6 Multi-Agent Trick Discovery Queue (`0` Code Edits)

1. **Wave 6A — Unitree H1 Supine Corkscrew (`front_ccw`), Clockwise Pure In-Place Pirouette (`up_cw`), & Upright Deep-Squat Duck Walk (`configs/queries/h1_wave6_supinecork_cwpure_squat_6agents.json`, `6` independent agents).**
2. **Wave 6B — Pollen MicroDuck Supine Corkscrew (`front_ccw`), Upside-Down Backward Paddle, & Upside-Down Sideways Left Scoot (`configs/queries/microduck_wave6_supinecork_invback_invleft_6agents.json`, `6` independent agents).**
