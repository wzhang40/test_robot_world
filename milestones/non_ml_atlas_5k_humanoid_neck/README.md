# Milestone: Non-ML Capability Atlas & 5,001-Node Half-Cube Transition Map (`humanoid_neck`)

Compact frozen milestone bundle (`~3.3 MB`) containing verified JSON summaries, key plots, and playable 3D MuJoCo trajectory bundles from our **100% Non-ML / Non-DL / Non-RL** GPU Predictive Sampling (Dial-MPC) capability-discovery campaign.

Full documentation:
- [../../NON_ML_CAPABILITY_ATLAS.md](../../NON_ML_CAPABILITY_ATLAS.md) — 56-hub `humanoid_neck` & 32-hub `snake` posture-funnel atlases
- [../../ATLAS_5K_TRANSITION_MAP.md](../../ATLAS_5K_TRANSITION_MAP.md) — 5,001-node `(3L)³` half-cube workspace map (`25M`-pair APSP, empowerment, centroids, 5-level noise hierarchy)

## Key Numbers (`humanoid_neck`, GPU-CPU parity `2.55e-07`)
- **5,001-node `(3L)³` map:** `2,261` `HOLD` (`45.2%`) + `812` `TOUCH-only` (`16.2%`) = `3,073 / 5,000` (`61.5%`); `6,093` unique verified edges; `4,617,110 / 25,005,000` (`18.46%`) APSP pairs; `CORE_SCC = 2,042`; `549` cycles.
- **5-level noise filtration (`σ = 0.00 → 0.55`):** surviving `HOLD` nodes `1,629 → 1,533 → 955 → 239 → 3` (all 3 storm survivors flat on the ground, `CoM = 0.07–0.11 m`); mean pain `0.0175 → 0.5377` (`31×`); weighted mean altitude `0.386 → 0.208 m`.
- **56-hub posture atlas (`humanoid_neck`):** `56/56` stable hubs, `461/616` edges (`74.8%`), `SCC = [55, 1]`, `8,521` cycles, `max E_0 = 3.585 bits`, storm shield reduces pain by `-51%` (`0.44` vs `0.89`).
- **32-hub posture atlas (`snake`):** `32/32` single giant SCC, `307/320` edges (`95.9%`), `max E_0 = 3.459 bits`.

## Replay in 3D MuJoCo (`watch.py`)

```bash
# 1) 5K showcase (10 clips: extreme holds up to 1.36m, handstands 1.13m, cross-part swaps, storm)
.venv/bin/python watch.py --playable milestones/non_ml_atlas_5k_humanoid_neck/highlights_5k_showcase.npz --chronological

# 2) Zero-noise 56-hub empowerment & transitions (16 clips, 0.0000 CPU replay error, no storm kicks)
.venv/bin/python watch.py --playable milestones/non_ml_atlas_5k_humanoid_neck/showcase_no_noise_empowerment.npz --chronological

# 3) Shortest-time hubs (#34, #39, #29) & 5K standing minimax centers (#545, #601)
.venv/bin/python watch.py --playable milestones/non_ml_atlas_5k_humanoid_neck/showcase_fastest_hubs.npz --chronological
```
