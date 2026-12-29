# Active Execution Plan (`docs/ACTIVE_PLAN.md`)

> **Status:** `MILESTONE b5b1707 PUSHED TO GITHUB (13 Bodies / 181 Verified Skills) -> EXECUTING WAVE-2 TRICK DISCOVERY`
> **Core Directive (`0` Code Edits):**
> 1. **Zero Python / Algorithm Edits:** Keep `core/` and `queries/*.py` frozen while discovering new tricks via pure JSON multi-agent configurations (`MultiModeActorCritic` trains `K` independent zero-weight-sharing networks in parallel).
> 2. **Mastered-Only Highlight Rule:** Only tricks that survive the full `30.0 s` `fp64` CPU free-floor episode (`xfrc_applied === 0`, `fell == False`, visual filmstrip audited, `>= 5` monotonic whole-body `360°` revolutions on both `root` and `bolt_body` for spins) enter `milestones/highlights_by_body/`.

---

## 1. Published & Verified on GitHub (`commit b5b1707`)

- **Unitree H1 (`milestones/highlights_by_body/unitree_h1_highlights.npz` + `videos/unitree_h1_highlights.mp4`, `10` mastered tricks):**
  1. `01_upright_front_high`: **`5.55 m/s`** (`+161.5 m / 30 s`, `100%` in-niche)
  2. `02_upright_back_high`: **`2.98 m/s`** (`+87.9 m / 30 s`, `100%` in-niche)
  3. `03_upright_left_high`: **`2.82 m/s`** (`+82.6 m / 30 s`, `100%` in-niche)
  4. `04_upright_right_high`: **`3.64 m/s`** (`+106.6 m / 30 s`, `100%` in-niche)
  5. `05_up_axis_pure_spin`: **`14.62 rad/s`** (`+69.1` whole-body `360°` revs / `30 s`, `100%` in-niche)
  6. `06_up_axis_spin_walk`: **`2.36 m/s`** (`+68.0 m / 30 s` + **`6.94 rad/s`**, `+32.1` whole-body revs, `100%` in-niche)
  7. `07_right_axis_logroll`: **`1.24 m/s`** (`+36.6 m / 30 s` + **`5.77 rad/s`**, `+27.0` whole-body revs, `100%` in-niche)
  8. `08_right_axis_somersault`: **`1.12 m/s`** (`+33.0 m / 30 s` + `+3.7` pelvis / `+7.8` torso end-over-end somersaults)
  9. `09_jump_highest_point`: **`2.416 m`** peak reach (`+0.620 m` above standing, `t_air = 0.640 s`)
  10. `10_jump_highest_com`: **`1.510 m`** peak CoM (`+0.502 m` leap, **`1.227 m`** whole-body floor clearance, `t_air = 0.732 s`)

- **Pollen MicroDuck (`milestones/highlights_by_body/microduck_highlights.npz` + `videos/microduck_highlights.mp4`, `10` mastered tricks):**
  1. `01_upright_front_high`: **`0.28 m/s`** (`+8.5 m / 30 s`, `100%` in-niche)
  2. `02_upright_left_high`: **`0.72 m/s`** (`+21.3 m / 30 s`, `100%` in-niche)
  3. `03_upright_right_high`: **`0.74 m/s`** (`+22.0 m / 30 s`, `100%` in-niche)
  4. `04_upside_down_front_low`: **`0.36 m/s`** (`+10.8 m / 30 s`, `98.7%` in-niche inverted head-shell paddle)
  5. `05_up_axis_pure_spin`: **`7.80 rad/s`** (`+37.3` whole-body `360°` revs / `30 s`, `100%` in-niche)
  6. `06_up_axis_spin_walk`: **`0.72 m/s`** (`+21.4 m / 30 s` + **`9.50 rad/s`**, `+45.1` whole-body revs, `100%` in-niche)
  7. `07_right_axis_logroll`: **`0.45 m/s`** (`+13.5 m / 30 s` + **`6.87 rad/s`**, `+32.6` whole-body revs, `100%` in-niche)
  8. `08_jump_lowest_point`: **`0.070 m`** 2-foot airborne clearance (`t_air = 0.136 s`)
  9. `09_jump_highest_point`: **`0.339 m`** peak reach (`+7.2 cm` above standing)
  10. `10_jump_highest_com`: **`0.187 m`** peak CoM (`+5.5 cm` rise)

---

## 2. Wave-2 Multi-Agent Trick Discovery Queue (`0` Code Edits)

1. **Wave 2A — Unitree H1 Inverted & Low Crawls (`configs/queries/h1_wave2_inverted_and_crawls_6agents.json`, `6` independent parallel agents):**
   - `upside_down_front_low` (`2` agents): inverted `-xml_up` low frog/head-shoulder crawl (`+xml_fwd`).
   - `upside_down_headspin` (`2` agents): inverted `-xml_up` breakdance headspin (`spin: up_ccw`).
   - `prone_headfirst_crawl` (`2` agents): belly-down `-xml_fwd` up, `+xml_up` forward army crawl.
   - **Why:** Unlocks H1's Step-7 inverted tricks without demanding an infeasible rigid-arm tall handstand, plus prone quadrupedal crawling.
2. **Wave 2B — Pollen MicroDuck Inverted Headspin & Belly/Back Crawls (`configs/queries/microduck_wave2_crawls_and_headspin_6agents.json`, `6` independent parallel agents):**
   - `upside_down_headspin` (`2` agents): spinning upside-down on MicroDuck's smooth rounded head dome (`spin: up_ccw`).
   - `prone_belly_crawl` (`2` agents): penguin belly-toboggan crawl (`up: -xml_fwd, forward: +xml_up`).
   - `supine_back_paddle` (`2` agents): lying-on-back feet-first paddle (`up: +xml_fwd, forward: -xml_up`).
3. **Wave 2C — Remaining Physics Jump Objectives (`--objectives 3,4,5`: longest airborne time, farthest airborne CoM, farthest contact gap) & Corkscrew `front_ccw` Rolls** on both robots.
