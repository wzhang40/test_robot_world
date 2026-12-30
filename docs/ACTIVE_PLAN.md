# Active Execution Plan (`docs/ACTIVE_PLAN.md`)

> **Status:** `WAVE 2 (+6) & WAVE 3 (+12) ALL MASTERED -> 38 VERIFIED H1+MICRODUCK TRICKS! EXECUTING WAVE 4`
> **Core Directive (`0` Code Edits):**
> 1. **Zero Python / Algorithm Edits:** Keep `core/` and `queries/*.py` frozen while discovering new tricks via pure JSON multi-agent configurations.
> 2. **Mastered-Only Highlight Rule:** Only tricks that survive the full `30.0 s` `fp64` CPU free-floor episode (`xfrc_applied === 0`, `fell == False`, visual filmstrip audited, `>= 5` monotonic whole-body `360°` revolutions on both `root` and `bolt_body` for spins) qualify as mastered.

---

## 1. Cumulative Mastered Tricks on Unitree H1 (`19` Tricks) & Pollen MicroDuck (`19` Tricks)

- **Wave 1 (`commit b5b1707` on GitHub Pages):** `10` H1 tricks + `10` MicroDuck tricks = `20` tricks.
- **Wave 2 (`commit 44d1051`):** `+3` H1 (`upside_down_front_low 4.37 m/s`, `upside_down_headspin 3.98 m/s & +29.6 revs`, `prone_headfirst_crawl 2.70 m/s`) + `+3` MicroDuck (`upside_down_headspin 0.39 m/s & +19.2 revs`, `prone_belly_crawl 0.77 m/s`, `supine_back_paddle 0.71 m/s`) = `+6` tricks.
- **Wave 3 (`100%` `12/12` SE(3) agents + `6/6` Jump Objectives Mastered!):**
  - **Unitree H1 (`+6` new tricks/jumps):**
    14. `supine_feetfirst_scoot` (`a0`, clip `0`): **`4.25 m/s`** (`+123.7 m / 30 s`, `100%` in-niche)
    15. `prone_corkscrew_torpedo` (`a1`, clip `3`): **`3.23 m/s`** (`+95.3 m / 30 s`) + **`6.59 rad/s`** (`+36.1` `pelvis` / `+36.5` `torso` corkscrew revs around `+X`, `100%` in-niche)
    16. `upside_down_pure_headspin` (`a1`, clip `5`): **`23.50 rad/s`** (`+107.9` `pelvis` / `+108.3` `torso` whole-body `360°` revs in place, `travel = -0.40 m / 30 s`, `100%` in-niche, `meanZ = 0.72 m`)
    17. `04_longest_airborne_time`: **`0.708 s`** (`0.776 s` on mode `05`, `z_min = 0.916 m`)
    18. `05_farthest_airborne_com`: **`2.277 m`** single-flight airborne CoM leap (`t_air = 0.776 s`, `z_min = 1.163 m`)
    19. `06_farthest_contact_gap`: **`1.228 m`** single-flight floor-contact chasm cleared
  - **Pollen MicroDuck (`+6` new tricks/jumps):**
    14. `upright_back_crouch` (`a0`, clip `4` — completes all 4 upright compass directions!): **`0.75 m/s`** (`+21.7 m / 30 s`, `100%` in-niche, `net_omega = 0.06 rad/s`)
    15. `upside_down_pure_headspin` (`a0`, clip `0`): **`7.45 rad/s`** (`+35.6` whole-body `360°` revs in place on head dome, `travel = -0.05 m / 30 s`, `100%` in-niche)
    16. `prone_corkscrew_torpedo` (`a0`, clip `2`): **`0.84 m/s`** (`+24.7 m / 30 s` — new MicroDuck speed record!) + **`9.02 rad/s`** (`+57.3` whole-body corkscrew revs around `+X`, `100%` in-niche)
    17. `04_longest_airborne_time`: **`0.240 s`** (`z_min = 9.3 cm` airborne floor clearance)
    18. `05_farthest_airborne_com`: **`0.286 m`** (`28.6 cm` airborne CoM leap, `> 1.08 L`)
    19. `06_farthest_contact_gap`: **`0.325 m`** (`32.5 cm` floor-contact chasm cleared, **`1.23 L`**)

---

## 2. Wave-4 Multi-Agent Trick Discovery Queue (`0` Code Edits)

1. **Wave 4A — Unitree H1 Sideways Cartwheel, Supine Backspin Turtle, & Side-Lying Crawl (`configs/queries/h1_wave4_cartwheel_backspin_sidelying_6agents.json`, `6` independent agents).**
2. **Wave 4B — Pollen MicroDuck Supine Backspin Turtle, Side-Lying Crawl, & Clockwise Upright Spin-Walk (`configs/queries/microduck_wave4_backspin_sidelying_cwspin_6agents.json`, `6` independent agents).**
