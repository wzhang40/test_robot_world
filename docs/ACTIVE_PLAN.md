# Active Execution Plan (`docs/ACTIVE_PLAN.md`)

> **Status:** `WAVES 1–4 COMPLETED (44 MASTERED TRICKS: 22 H1 + 22 MICRODUCK!) -> EXECUTING WAVE 5`
> **Core Directive (`0` Code Edits):**
> 1. **Zero Python / Algorithm Edits:** Keep `core/` and `queries/*.py` frozen while discovering new tricks via pure JSON multi-agent configurations.
> 2. **Mastered-Only Highlight Rule:** Only tricks that survive the full `30.0 s` `fp64` CPU free-floor episode (`xfrc_applied === 0`, `fell == False`, visual filmstrip audited, `>= 5` monotonic whole-body `360°` revolutions on both `root` and `bolt_body` for spins) qualify as mastered.

---

## 1. Cumulative Mastered Tricks (`22` Unitree H1 + `22` Pollen MicroDuck = `44` Verified Skills)

- **Wave 1 (`commit b5b1707`, published in `milestones/highlights_by_body/`):** `10` H1 + `10` MicroDuck = `20` tricks.
- **Wave 2 (`commit 44d1051`):** `+3` H1 (`upside_down_front_low 4.37 m/s`, `upside_down_headspin 3.98 m/s & +29.6 revs`, `prone_headfirst_crawl 2.70 m/s`) + `+3` MicroDuck (`upside_down_headspin 0.39 m/s & +19.2 revs`, `prone_belly_crawl 0.77 m/s`, `supine_back_paddle 0.71 m/s`) = `+6` tricks.
- **Wave 3 (`commit 0afa5bf`):** `+6` H1 (`supine_feetfirst_scoot 4.25 m/s`, `prone_corkscrew_torpedo 3.23 m/s & +36.1 revs`, `upside_down_pure_headspin 23.50 rad/s & +107.9 revs`, jumps `t_air = 0.708 s`, `d_CoM = 2.277 m`, `gap = 1.228 m`) + `+6` MicroDuck (`upright_back_crouch 0.75 m/s`, `upside_down_pure_headspin 7.45 rad/s & +35.6 revs`, `prone_corkscrew_torpedo 0.84 m/s & +57.3 revs`, jumps `t_air = 0.240 s`, `d_CoM = 0.286 m`, `gap = 0.325 m`) = `+12` tricks.
- **Wave 4 (`6/6` New Trick Categories Mastered!):**
  - **Unitree H1 (`+3` new tricks in `runs/unitree_h1/minimal_wave4_cartwheel_backspin_sidelying/free_floor_showcase.npz`):**
    20. `sideways_cartwheel` (`a1`, clip `1`): **`3.80 m/s`** (`+110.6 m / 30 s`) + **`6.09 rad/s`** (**`+30.1` `pelvis` / `+28.7` `torso` lateral cartwheel `360°` revolutions**, `100%` in-niche)
    21. `supine_backspin_turtle` (`a0`, clip `2`): **`2.32 m/s`** (`+68.2 m / 30 s`) + **`3.90 rad/s`** (**`+16.9` whole-body `360°` revolutions** on its back, `100%` in-niche)
    22. `sidelying_headfirst_crawl` (`a0`, clip `4`): **`3.38 m/s`** (`+98.7 m / 30 s`, `100%` in-niche)
  - **Pollen MicroDuck (`+3` new tricks in `runs/microduck/minimal_wave4_backspin_sidelying_cwspin/free_floor_showcase.npz`):**
    20. `upright_cw_spin_walk` (`a0`, clip `4`): **`1.33 m/s` (`+39.4 m / 30 s` — `5.0 L/s`, new MicroDuck speed record!)** + **`11.89 rad/s`** (**`-62.0` clockwise whole-body `360°` revolutions**, `100%` in-niche, `meanZ = 0.147 m`)
    21. `supine_backspin_turtle` (`a0`, clip `0`): **`0.51 m/s`** (`+15.2 m / 30 s`) + **`4.72 rad/s`** (**`+15.9` whole-body `360°` revolutions** on its back shell, `100%` in-niche)
    22. `sidelying_headfirst_crawl` (`a0`, clip `2`): **`0.59 m/s`** (`+17.6 m / 30 s`, `100%` in-niche)

---

## 2. Wave-5 Multi-Agent Trick Discovery Queue (`0` Code Edits)

1. **Wave 5A — Unitree H1 Clockwise Spin-Walk (`up_cw`), Backward Somersault Roll, & Prone Breakdance Windmill (`configs/queries/h1_wave5_cwspin_backroll_windmill_6agents.json`, `6` independent agents).**
2. **Wave 5B — Pollen MicroDuck Sideways Cartwheel, Prone Breakdance Windmill, & Clockwise Pure In-Place Pirouette (`configs/queries/microduck_wave5_cartwheel_windmill_cwpure_6agents.json`, `6` independent agents).**
