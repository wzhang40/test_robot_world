# Active Execution Plan (`docs/ACTIVE_PLAN.md`)

> **Status:** `WAVE 2 COMPLETED (6/6 NEW TRICK CATEGORIES MASTERED!) -> EXECUTING WAVE 3 TRICK & JUMP DISCOVERY`
> **Core Directive (`0` Code Edits):**
> 1. **Zero Python / Algorithm Edits:** Keep `core/` and `queries/*.py` frozen while discovering new tricks via pure JSON multi-agent configurations.
> 2. **Mastered-Only Highlight Rule:** Only tricks that survive the full `30.0 s` `fp64` CPU free-floor episode (`xfrc_applied === 0`, `fell == False`, visual filmstrip audited, `>= 5` monotonic whole-body `360°` revolutions on both `root` and `bolt_body` for spins) enter `milestones/highlights_by_body/`.

---

## 1. Published on GitHub (`commit b5b1707` — `10 + 10 = 20` Tricks) + Newly Mastered Wave-2 Tricks (`+6` Tricks = `26` Mastered!)

### Newly Mastered in Wave 2 (`100%` Visually & Whole-Body Spin Audited):
- **Unitree H1 (`runs/unitree_h1/minimal_wave2_inverted_and_crawls/free_floor_showcase.npz`):**
  11. `upside_down_front_low` (`a0`, clip `0`): **`4.37 m/s`** (`+126.4 m / 30 s`, **`100.0%` in-niche**, `meanZ = 0.47 m`, `CoT = 1.59`) — inverted hand/elbow gallop!
  12. `upside_down_headspin` (`a0`, clip `2`): **`3.98 m/s`** (`+114.2 m / 30 s`) + **`5.71 rad/s`** (**`+29.56` `pelvis` / `+29.97` `torso` revolutions** in `30 s`, **`99.5%` in-niche**, `meanZ = 0.57 m`) — inverted traveling breakdance tornado!
  13. `prone_headfirst_crawl` (`a0`, clip `4`): **`2.70 m/s`** (`+80.0 m / 30 s`, **`100.0%` in-niche**, `meanZ = 0.25 m`) — belly-down headfirst army crawl!
- **Pollen MicroDuck (`runs/microduck/minimal_wave2_crawls_and_headspin/free_floor_showcase.npz`):**
  11. `upside_down_headspin` (`a0`, clip `0`): **`0.39 m/s`** (`+11.8 m / 30 s`) + **`4.16 rad/s`** (**`+19.18` whole-body `360°` revolutions** on both `root` & `bolt_body`, **`100.0%` in-niche**) — upside-down headspin on rounded yellow head dome!
  12. `prone_belly_crawl` (`a1`, clip `3`): **`0.77 m/s`** (`+23.0 m / 30 s`, **`100.0%` in-niche**) — fastest MicroDuck linear gait yet (penguin belly crawl)!
  13. `supine_back_paddle` (`a0`, clip `4`): **`0.71 m/s`** (`+21.0 m / 30 s`, **`100.0%` in-niche**) — lying-on-back feet-first paddle!

---

## 2. Wave-3 Multi-Agent Trick & Jump Discovery Queue (`0` Code Edits)

1. **Wave 3A — Unitree H1 Supine Scoot, Corkscrew Torpedo Roll (`front_ccw`), & Pure In-Place Headspin (`configs/queries/h1_wave3_supine_corkscrew_headspin_6agents.json`, `6` independent agents):**
   - `supine_feetfirst_scoot` (`2` agents): lying on back (`+xml_fwd` up), feet-first (`-xml_up` forward).
   - `prone_corkscrew_torpedo` (`2` agents): corkscrew barrel-roll around spine along travel axis (`spin: front_ccw`).
   - `upside_down_pure_headspin` (`2` agents): pure in-place (`v = 0`) inverted breakdance headspin (`pure_spin: true`).
2. **Wave 3B — Pollen MicroDuck Pure In-Place Headspin, Corkscrew Roll (`front_ccw`), & Balanced Backward Walk (`configs/queries/microduck_wave3_corkscrew_pureheadspin_back_6agents.json`, `6` independent agents):**
   - `upside_down_pure_headspin` (`2` agents): pure in-place top-spin on rounded head shell (`pure_spin: true`).
   - `prone_corkscrew_torpedo` (`2` agents): corkscrew roll around trunk axis (`spin: front_ccw`).
   - `upright_back_crouch` (`2` agents): forward-pitched crouch allowance (`h_min_m: 0.095`) for backward bipedal walking.
3. **Wave 3C — Remaining Physics Jump Objectives (`04_longest_airborne_time`, `05_farthest_airborne_com`, `06_farthest_contact_gap`)** on Unitree H1 and Pollen MicroDuck.
