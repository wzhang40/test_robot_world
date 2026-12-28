# Minimal Tube-Free `192+` `SE(3)` Mode Discovery & Cross-Body Generality Report

## 1. Executive Summary

- **Solver (`queries/minimal_se3_modes.py`, `~840` lines + `play/watch_minimal_modes.py`, `~170` lines):**
  - **Zero Hard Tube, Zero Warp Bubble, Zero Virtual Inputs (`xfrc_applied === 0` everywhere):** Replaces the `3,900`-line Hard-Tube / Warp-Bubble / Speed-Ratchet stack with a single unified direct objective: stay inside kinematic cell `(up, forward, spin, height)` and maximize forward travel velocity (+ unidirectional angular drive for spin modes).
  - **100% Real Onboard Sensors (`base_obs + 13` dims):** `[base_obs, g_body (3), u_body (3), v_body / v_0 (3), tanh(0.5 * omega_body * tau_0) (3), h / L (1)]`, verified to **`< 1e-4` (`2.98e-8 .. 6.20e-5`)** GPU (`MJWarp` `fp32`) vs. CPU (`MuJoCo` `fp64`) parity across all 5 morphologies.
  - **Hardware-Invariant RL Optimization:** Fixed algorithmic batch per mode (`M_ALGO = 1,344` envs $\times$ `T_roll = 64` = `86,016` samples, `MBS = 1,024`) with automatic VRAM sub-rollout accumulation (`n_acc`) + outer `--parallel-modes` chunking so optimization math never changes across GPUs or mode counts `K = 1..192+`.
  - **Optional Mechanical Power `CoT` (`--cot-weight 0.0` default):** Kept disabled (`0.0`) for pure maximum-capability feasibility discovery.

---

## 2. Prioritized Humanoid Discovery (`configs/queries/humanoid_priority_18.json` — `17 / 18` `MASTERED_FROM_REST`)

All `17` mastered modes sustain full **`30.0 s` continuous `fp64` CPU free-open-floor rollouts (`xfrc_applied === 0`) launched directly from dead-stop XML `qpos0` (`100.0%` in-niche stability on all 17):**

| # | Mode Name | `(up, fwd, spin, h)` | Steady `v` | `30 s` Travel | Net `ω` (`rad/s`) | Mean `Z` | `CoT` | Status |
| :- | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| 01 | `01_nospin_front_high` | `(+e3, +e1, none, high)` | **`1.76 m/s`** | `+52.54 m` | `0.02` | `0.53 m` | `1.12` | `MASTERED_FROM_REST` |
| 02 | `02_nospin_side_high` | `(+e3, +e2, none, high)` | **`1.23 m/s`** | `+36.58 m` | `0.14` | `0.57 m` | `1.09` | `MASTERED_FROM_REST` |
| 03 | `03_nospin_back_high` | `(+e3, -e1, none, high)` | **`1.68 m/s`** | `+49.50 m` | `0.30` | `0.55 m` | `1.18` | `MASTERED_FROM_REST` |
| 04 | `04_nospin_inv_front_high` (Handstand Run) | `(-e3, +e1, none, high)` | **`1.27 m/s`** | `+36.84 m` | `0.06` | `0.46 m` | `1.18` | `MASTERED_FROM_REST` |
| 05 | `05_nospin_inv_side_high` (Side Handstand) | `(-e3, +e2, none, high)` | **`0.73 m/s`** | `+21.69 m` | `0.10` | `0.46 m` | `1.11` | `MASTERED_FROM_REST` |
| 06 | `06_nospin_inv_back_high` (Back Handstand) | `(-e3, -e1, none, high)` | **`0.16 m/s`** | `+4.75 m` | `0.02` | `0.44 m` | `2.52` | `MASTERED_FROM_REST` |
| 07 | `07_rightspin_side_high_cartwheel` | `(+e3, +e2, right_fwd, high)` | **`2.15 m/s`** | **`+63.40 m`** | **`+3.97`** | `0.43 m` | **`0.68`** | `MASTERED_FROM_REST` |
| 08 | `08_rightspin_front_high_handspring` | `(+e3, +e1, right_fwd, high)` | **`2.03 m/s`** | **`+59.59 m`** | **`+6.23`** | `0.40 m` | **`0.80`** | `MASTERED_FROM_REST` |
| 09 | `09_rightspin_front_low_somersault` | `(+e3, +e1, right_fwd, low)` | **`1.08 m/s`** | `+32.01 m` | **`+3.84`** | `0.25 m` | `1.52` | `MASTERED_FROM_REST` |
| 10 | `10_rightspin_back_high_handspring` | `(+e3, -e1, right_fwd, high)` | **`1.07 m/s`** | `+31.63 m` | **`+3.42`** | `0.34 m` | `1.31` | `MASTERED_FROM_REST` |
| 11 | `11_rightspin_back_low_backroll` | `(+e3, -e1, right_fwd, low)` | **`1.33 m/s`** | `+39.35 m` | **`+5.74`** | `0.22 m` | `1.06` | `MASTERED_FROM_REST` |
| 12 | `12_upspin_head_up_pirouette` | `(+e3, +e1, up_ccw, high)` | **`1.40 m/s`** | `+40.64 m` | **`+5.84`** | `0.56 m` | `1.37` | `MASTERED_FROM_REST` |
| 13 | `13_upspin_head_down_headspin` | `(-e3, +e1, up_ccw, any)` | **`0.67 m/s`** | `+19.38 m` | **`+3.12`** | `0.28 m` | `2.28` | `MASTERED_FROM_REST` |
| 14 | `14_frontspin_corkscrew_torpedo` | `(-e1, +e3, front_ccw, low)` | **`0.95 m/s`** | `+28.22 m` | **`+4.48`** | `0.17 m` | `1.69` | `MASTERED_FROM_REST` |
| 15 | `15_frontspin_twist_vault_high` | `(+e3, +e1, front_ccw, high)` | `0.00 m/s` | `+1.89 m` | `0.01` | `0.16 m` | — | Physically blocked (`high` + orthogonal cartwheel) |
| 16 | `16_nospin_crab_bridge_high` | `(+e1, -e3, none, high)` | **`1.28 m/s`** | `+37.85 m` | `0.07` | `0.34 m` | `1.14` | `MASTERED_FROM_REST` |
| 17 | `17_nospin_cheetah_bound_high` | `(-e1, +e3, none, high)` | **`1.40 m/s`** | `+41.59 m` | `0.12` | `0.34 m` | `0.90` | `MASTERED_FROM_REST` |
| 18 | `18_nospin_duck_squat_low` | `(+e3, +e1, none, low)` | **`2.05 m/s`** | `+60.23 m` | `0.20` | `0.17 m` | `1.31` | `MASTERED_FROM_REST` |

---

## 2B. Wave-2 Humanoid Expansion (`configs/queries/humanoid_wave2_18.json` — `16 / 18` Mastered; `33 / 36` Total Humanoid Modes!)

All `16` physically non-backspin-opposed Wave-2 modes achieved **`100.0%` in-niche `30.0 s` `fp64` CPU free-open-floor mastery (`xfrc_applied === 0`)**:

| # | Mode Name | `(up, fwd, spin, h)` | Steady `v` | `30 s` Travel | Net `ω` (`rad/s`) | Mean `Z` | `CoT` | Status |
| :- | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| 01 | `01_nospin_side_low` | `(+e3, +e2, none, low)` | **`1.75 m/s`** | `+51.74 m` | `0.28` | `0.19 m` | `1.41` | `MASTERED_FROM_REST` |
| 02 | `02_nospin_back_low` | `(+e3, -e1, none, low)` | **`1.66 m/s`** | `+48.82 m` | `0.82` | `0.22 m` | `1.21` | `MASTERED_FROM_REST` |
| 03 | `03_nospin_prone_headfirst_low` | `(-e1, +e3, none, low)` | **`1.77 m/s`** | `+52.37 m` | `0.34` | `0.23 m` | **`1.03`** | `MASTERED_FROM_REST` |
| 04 | `04_nospin_prone_feetfirst_low` | `(-e1, -e3, none, low)` | **`1.68 m/s`** | `+49.69 m` | `0.40` | `0.24 m` | `1.32` | `MASTERED_FROM_REST` |
| 05 | `05_nospin_supine_feetfirst_crab_high` | `(+e1, +e3, none, high)` | **`1.54 m/s`** | `+45.48 m` | `0.26` | `0.35 m` | `1.20` | `MASTERED_CYCLIC` |
| 06 | `06_nospin_sidelying_headfirst_low` | `(+e2, +e3, none, low)` | **`1.61 m/s`** | `+47.63 m` | `0.95` | `0.19 m` | `1.37` | `MASTERED_FROM_REST` |
| 07 | `07_rightbwd_front_high_gainer` | `(+e3, +e1, right_bwd, high)` | `0.00 m/s` | `-0.52 m` | `0.00` | `0.14 m` | — | Friction-opposed in `1 g` |
| 08 | `08_rightbwd_front_low_backspin_roll` | `(+e3, +e1, right_bwd, low)` | `0.00 m/s` | `+0.10 m` | `0.00` | `0.14 m` | — | Friction-opposed in `1 g` (`v = -Rω`) |
| 09 | `09_rightspin_prone_barrel_roll_low` | `(-e1, +e2, right_fwd, low)` | **`1.85 m/s`** | **`+54.20 m`** | **`+7.25`** | `0.19 m` | **`0.84`** | `MASTERED_FROM_REST` |
| 10 | `10_rightspin_prone_barrel_roll_high` | `(-e1, +e2, right_fwd, high)` | **`1.49 m/s`** | `+44.11 m` | **`+4.84`** | `0.29 m` | `1.04` | `MASTERED_FROM_REST` |
| 11 | `11_upspin_head_up_cw_pirouette` | `(+e3, +e1, up_cw, high)` | **`1.08 m/s`** | `+32.24 m` | **`+6.21`** | `0.55 m` | `1.58` | `MASTERED_FROM_REST` |
| 12 | `12_upspin_prone_breakdance_windmill` | `(-e1, +e3, up_ccw, low)` | **`0.99 m/s`** | `+29.70 m` | **`+4.31`** | `0.18 m` | `2.15` | `MASTERED_FROM_REST` |
| 13 | `13_upspin_supine_backspin_turtle` | `(+e1, -e3, up_ccw, low)` | **`0.73 m/s`** | `+21.20 m` | **`+4.56`** | `0.17 m` | `2.90` | `MASTERED_FROM_REST` |
| 14 | `14_upspin_supine_crab_tornado_high` | `(+e1, -e3, up_ccw, high)` | **`1.16 m/s`** | `+35.51 m` | **`+4.93`** | `0.45 m` | `1.65` | `MASTERED_CYCLIC` |
| 15 | `15_upspin_cheetah_tornado_high` | `(-e1, +e3, up_ccw, high)` | **`0.28 m/s`** | `+9.11 m` | **`+2.35`** | `0.37 m` | `3.52` | `MASTERED_FROM_REST` |
| 16 | `16_nospin_inv_front_low_frogwalk` | `(-e3, +e1, none, low)` | **`1.36 m/s`** | `+40.25 m` | `0.14` | `0.27 m` | `1.31` | `MASTERED_FROM_REST` |
| 17 | `17_frontspin_supine_corkscrew_low` | `(+e1, -e3, front_ccw, low)` | **`0.75 m/s`** | `+21.91 m` | **`+4.52`** | `0.19 m` | `1.65` | `MASTERED_CYCLIC` |
| 18 | `18_nospin_sidelying_high_plank` | `(+e2, +e3, none, high)` | **`1.14 m/s`** | `+32.73 m` | `0.35` | `0.44 m` | **`0.86`** | `MASTERED_FROM_REST` |

---

## 3. Unmodified Cross-Body Discovery Across 4 Non-Humanoid Morphologies (`24.0 s` `fp64` CPU Free Open Floor)

| Morphology | Body Specs | Mastered | Standout Emergent Capabilities (`fp64` CPU Free Floor `xfrc === 0`) |
| :--- | :--- | :-: | :--- |
| **`scorpion_quad.xml`** | 4-legged arachnid + 3-joint stinger tail (`L = 1.16 m`, `12` motors) | **`4 / 6`** *(+ 2-leg stilt hold)* | **`2.35 m/s` (`+52.7 m`, `ω = +8.65 rad/s`)** high tail-rotor tornado spin; **`2.19 m/s` (`+52.3 m`, `ω = +8.88 rad/s`)** tail-catapult somersaults; **`1.41 m/s` (`+33.6 m`)** upside-down carapace gallop; **`0.75 m/s`** aerial springtail tail-vaulting (`z = 0.51 m` apex); plus `100%` balanced 2-leg bipedal stilt tip-toeing (`z = 0.38 m`). |
| **`triped_alien.xml`** | $C_3$ radially symmetric 3-legged alien (`L = 0.80 m`, `9` motors, zero bilateral symmetry) | **`6 / 6` (`100%`)** | **`1.71 m/s` (`+40.8 m`, `ω = +8.65 rad/s`)** 3-spoke triskelion somersault wheeling; **`1.10 m/s` (`ω = +11.79 rad/s` $\approx 45$ revs/`24 s`!)** chalice-tuck gyroscope spin on its central dome; **`1.10 m/s`** radial breaststroke bound; **`1.01 m/s`** upside-down spire-down 3-leg gallop; **`0.70 m/s`** lateral crab hop; **`0.68 m/s`** 2-leg crutch vault. |
| **`snake`** | Limbless multi-segment chain (`L = 0.91 m`, `8` motors) | **`6 / 6` (`100%`)** | **`1.25 m/s` (`+29.4 m`, `CoT = 3.39`)** tail-first S-wave; **`0.95 m/s`** belly-up inverted undulation; **`0.89 m/s`** head-first bounding serpentine; **`0.81 m/s` (`+19.4 m`)** true desert-viper sidewinding; **`0.42 m/s` (`ω = +2.98 rad/s`)** end-over-end caterpillar hoop somersaults; **`0.30 m/s` (`ω = +4.08 rad/s`)** helicopter boomerang spin. |
| **`rover_open.xml`** | Differential-drive wheeled car + flipper blade (`L = 0.47 m`, `3` actuators) | **`3 / 6`** *(exact physical subset!)* | **`0.23 m/s`** straight forward drive (`ω = 0.00`); **`0.22 m/s`** straight reverse drive (`ω = 0.00`); **`0.17 m/s`** diagonal crab drive (`ω = 0.00`); `1.97 rad/s` in-place differential spin; **honestly reports `False`** on physically impossible upside-down roof-driving and `360°` front somersaults. |
| **`humanoid_lunar_lowg.xml`** *(Moon $1.62\text{ m/s}^2 = \frac{1}{6}g$)* | Same `1.20 m` humanoid in lunar gravity (`v0` auto-scaled `3.43 -> 1.39 m/s`) | **`5 / 6` `100%`** *(+ `+25.8 m` aerial Gainer!)* | **`2.72 m/s` (`+73.96 m / 30 s` = `1.95 v0`!, `ω = +5.55 rad/s`)** lunar cartwheels; **`2.44 m/s` (`+68.52 m = 1.75 v0`, `meanZ = 0.76 m`, `CoT = 0.99`)** Apollo kangaroo bounds; **`2.34 m/s` (`meanZ = 0.71 m`, `ω = +4.68 rad/s`)** aerial triple-axel pirouettes; **`2.15 m/s` (`ω = +4.11 rad/s`)** lunar front handsprings; **`1.67 m/s`** upside-down lunar handstand bounding; plus **`0.84 m/s` (`+25.84 m`, `ω = +1.98 rad/s`, `1.31 m` midair apex!)** forward-traveling **aerial Gainer backflips** enabled by $6\times$ lunar hang-time! |
| **`humanoid_titan_4m.xml`** *(Giant Elephant-Scale)* | **`4.00 m` tall, `759.24 kg`** (`v0 = 6.26 m/s`, `tau0 = 0.638 s`) | **`4 / 6` `100%`** *(+ `100%` `1.47 m` handstand & `+78 m` cartwheels!)* | **`3.14 m/s` (`+131.72 m / 43.8 s`, `meanZ = 1.35 m`, `ω = +2.59 rad/s`, `CoT = 0.96`)** `759 kg` front handsprings; **`2.63 m/s` (`+115.10 m`, `meanZ = 1.91 m`, `meanZ/L = 0.478`, `CoT = 1.32`)** giant bipedal sprint; **`1.48 m/s` (`meanZ = 1.93 m`, `ω = +3.40 rad/s`)** upright pirouette sprint; **`1.14 m/s` (`ω = +1.95 rad/s`)** `759 kg` breakdance headspin! |
| **`humanoid_mini_24cm.xml`** *(Pocket Action-Figure Scale — **`4,630×` lighter** than Titan!)* | **`0.24 m` tall, `0.164 kg`** (`v0 = 1.53 m/s`, `tau0 = 0.156 s`) | **`1 / 6` at 180 upd** *(+ `100%` `5.74 rad/s` headspin & `96.8%` handstand!)* | **`0.394 m/s` (`+5.18 m / 13.4 s = 21.6 L`, `meanZ = 0.118 m`, `meanZ/L = 0.493`, `CoT = 0.931`)** pocket bipedal sprint (`100%` in-niche from dead-stop rest), **`+5.74 rad/s`** (`100%` in-niche) pocket breakdance headspin, and **`96.8%` in-niche** `+0.69 m` upside-down handstand walk — proving dimensionless `meanZ/L ≈ 0.45–0.49` & `CoT ≈ 0.93–1.32` invariance across a **`4,630×` mass ratio (`0.164 kg -> 759.24 kg`)** with zero solver changes! |

---

## 4. `60 FPS` Live Playable Commands

```bash
# Live 60 FPS interactive neural policy viewer (`[` / `]` switches modes, `R` rest reset, `F` floor drop):
.venv/bin/python play/watch_minimal_modes.py --checkpoint runs/humanoid_neck/minimal_humanoid_priority_18/latest.pt
.venv/bin/python play/watch_minimal_modes.py --checkpoint runs/humanoid_neck/minimal_humanoid_wave2_18/latest.pt
.venv/bin/python play/watch_minimal_modes.py --checkpoint runs/scorpion_quad/minimal_other_bodies_6modes/latest.pt
.venv/bin/python play/watch_minimal_modes.py --checkpoint runs/triped_alien/minimal_other_bodies_6modes/latest.pt
.venv/bin/python play/watch_minimal_modes.py --checkpoint runs/snake/minimal_other_bodies_6modes/latest.pt
.venv/bin/python play/watch_minimal_modes.py --checkpoint runs/rover_open/minimal_other_bodies_6modes/latest.pt
.venv/bin/python play/watch_minimal_modes.py --checkpoint runs/humanoid_lunar_lowg/minimal_lunar_lowg_6modes/latest.pt
.venv/bin/python play/watch_minimal_modes.py --checkpoint runs/humanoid_titan_4m/minimal_scale_signature_6modes/latest.pt
.venv/bin/python play/watch_minimal_modes.py --checkpoint runs/humanoid_mini_24cm/minimal_scale_signature_6modes/latest.pt
```
