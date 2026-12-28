# Milestone v3: First-Principles `10D SE(3) × (h/h*)` Kinematic Islands & Open-Front Warp Bubble (`4.25 m/s` Upright Bipedal Sprinting)

Frozen, self-contained artifacts from `Update 400` (`206.4M` steps, `core/` 100% untouched, zero limb names, zero hardcoded height thresholds) on `humanoid_neck` ($L = 1.197\text{ m}$, $v_0 = \sqrt{gL} = 3.4268\text{ m/s}$).

## Verified `fp64` CPU Self-Propelled Gaits (`xfrc_applied === 0` Free Open Floor, `30.0 s`)

| Island | Kinematic Family | Open-Front Warp Bubble (`26 s` Verified) | Pure `fp64` Free Open Floor (`30.0 s`, `xfrc === 0`) | Mean CoM $z$ | `CoT` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`0: ATT_UPRIGHT_EXT_FWD`** | Alternating bipedal sprinting (`ω ≈ 0`) | **`4.25 m/s`** (`1.24 v_0`, `+106.6 m / 26 s`) | **`3.99 m/s`** (`+116.93 m / 30.0 s`, `0` falls) | `0.55 m` | `1.01` |
| **`1: ATT_VENTRAL_FWD`** | Prone belly-down crawl/gallop (`ω ≈ 0`) | **`1.57 m/s`** (`100%` `0`-wall) | **`1.54 m/s`** (`+45.79 m / 30.0 s`) | `0.23 m` | `1.29` |
| **`2: ATT_DORSAL_FWD`** | Supine back-down crab-scoot (`ω ≈ 0`) | **`1.82 m/s`** (`100%` `0`-wall) | **`1.80 m/s`** (`+53.41 m / 30.0 s`) | `0.25 m` | `1.05` |
| **`3: SPIN_E1_IMAX`** | Principal `e_1` (`I_max`) roll/tumble | **`2.69 m/s`** (`100%` `0`-wall) | **`2.65 m/s`** (`+78.84 m / 30.0 s`) | `0.22 m` | `0.89` |

*(Also includes `humanoid_neck_twozone_roll_policy.pt` from Milestone B: `2.63 m/s` unimodal Two-Zone barrel-roller.)*

## `60 FPS` Live & Recorded Playback Commands

```bash
# 1. Interactive 60 FPS live neural policy (< 0.25 ms CPU):
#    Keys 1..6 switch islands | +/- adjust speed | T toggles Warp Bubble <-> Free Open Floor | R respawns
.venv/bin/python play/watch_warp_islands.py --checkpoint milestones/se3_warp_islands_v3/humanoid_neck_6islands_policy.pt --island 1

# 2. Pure fp64 Free-Floor (xfrc_applied === 0, zero wall force, zero leading green ball) recorded showcase:
.venv/bin/python watch.py --playable milestones/se3_warp_islands_v3/free_floor_self_propelled_4modes.npz --chronological

# 3. Unimodal Two-Zone 2.63 m/s barrel-rolling comparison policy:
.venv/bin/python play/watch_hard_tube_3L.py --checkpoint milestones/se3_warp_islands_v3/humanoid_neck_twozone_roll_policy.pt
```
