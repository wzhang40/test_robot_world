# 5,001-Node Half-Cube Transition Map — `humanoid_neck` (Non-ML)

> **Zero ML / Zero DL / Zero RL · Zero upright or part-name heuristics · Zero pain/fatigue/noise inside Phases 1–2 MPC planning costs (passively logged only)**

## 1. Overview & Experimental Setup

| Property | Value |
|---|---|
| Robot | `humanoid_neck` (`M = 20.50 kg`, `g = 9.81 m/s²`, `W = 201.1 N`, `L = 1.197 m`, `τ₀ = 0.349 s`, `v₀ = 3.427 m/s`) |
| Dimensions | `nq = 25`, `nv = 24`, `nu = 18`, `13` links, `15` geoms, `19` touch sensors (weak neck servos: `±3.2 N·m`) |
| Simulation parity | `dt = 0.04 s` (`timestep = 0.004`, `frame_skip = 10`), `action_smoothing = 0.55`, max `|qpos_gpu − qpos_cpu| = 2.547e-07` |
| State grid | `1,000` uniform random points in `(3L)³` upper half-cube (`seed = 202608`) × `5` parts (`head`, `l_hand`, `r_hand`, `l_foot`, `r_foot`) + `Birth #0` = **`5,001` nodes** (`25,005,000` ordered pairs) |
| Solver | Exact-physics GPU spline shooting / Dial-MPC (MuJoCo Warp on RTX 5060 Ti, `N_gpu = 8,192`) |
| Total runtime | Phase 1: `11,991.0 s` · Phase 2 (round-robin + APSP + 0-TP): `4,827.2 s` · Phase 3: `990.3 s` |
| Artifacts | `atlas_5k/humanoid_neck/` ([atlas_5k_summary.json](atlas_5k/humanoid_neck/atlas_5k_summary.json), `phase1_nodes.pt`, `phase2_edges.pt`, `phase3_analysis.pt`) |

---

## 2. Phase 1 — Workspace Reachability (`2.66B` sim steps, `11,991 s`)

From settled `Birth #0` (with chaining across previously solved states), Phase 1 solved **`2,261` `HOLD` (`45.2%`) + `812` `TOUCH-only` (`16.2%`) = `3,073 / 5,000` (`61.5%`)** targets, with **`1,927` `UNSOLVED` (`38.5%`)** and **`2,556` verified edges** (`20` hindsight `HOLD`s; `nan_count = 850,527 / 2.66B = 0.032%`).

| Body Part | `HOLD` | `TOUCH-only` | `UNSOLVED` | Max `HOLD` `z` | Max `TOUCH` `z` |
|---|---:|---:|---:|---:|---:|
| `head` | `451` | `123` | `426` | `1.149 m` | `1.149 m` |
| `l_hand` | `485` | `172` | `343` | **`1.363 m`** | `1.377 m` |
| `r_hand` | `474` | `187` | `339` | `1.293 m` | **`1.409 m`** |
| `l_foot` | `426` | `167` | `407` | `1.126 m` | `1.145 m` |
| `r_foot` | `425` | `163` | `412` | `1.127 m` | `1.145 m` |
| **Total** | **`2,261`** | **`812`** | **`1,927`** | `1.363 m` | `1.409 m` |

**Key physical finding — non-monotonic mid-squat valley:** In `workspace_reachability_5parts.png`, `head` `HOLD` rate plunges from `>95%` near the floor to **`~40%` around `z = 0.7 m`** (unstable deep squat/stoop), then **rebounds to `~49%` at `z = 0.9 m`** (balanced bipedal stand!). Both feet reach and hold **`1.13 m`** via vertical handstands. Above `z = 1.4 m`, `HOLD` rate hits `0%` for all parts.

---

## 3. Phase 2 — Transition Graph, Exact `25M`-Pair APSP & 0-Teleport Check

- **Round-robin directed edge discovery (`4,500 s` cap, interleaved across all 5 body parts):** `6,043` attempted → **`3,390` direct + `280` hindsight = `6,093` unique verified edges** (combined with Phase 1).
- **Exact GPU APSP (`5,001 × 5,001 × 4` metrics, `0.6 s`, `networkx` cross-check max err `5.245e-06`):**
  - Reachable ordered pairs: **`4,617,110 / 25,005,000` (`18.46%`)**
  - Shortest path length: **`mean = 7.764` hops**, `mode = 7` hops (`685,580` pairs), **`max = 23` hops**
  - Mean fastest time: **`16.407 s`** · Mean min pain: **`0.751`** · Mean min fatigue: **`2.146`**
- **Critical discovery — Continuous 0-Teleport Multi-Hop Verification (`n = 80` chains, `410` hops):**
  - Full chain success (no teleport): **`6 / 80` (`7.5%`)**
  - Per-hop success: **`108 / 410` (`26.34%`)**
  - **Root cause (task-space non-Markovianity):** Graph nodes are indexed by `(part, x, y, z)`, *not* full-body canonical state `(qpos, qvel)`. Arriving at node `B` from `A` leaves the torso, free limbs, and velocity in a different configuration than edge `B → C` was planned from. By contrast, when nodes are **full-body posture funnels** (as in the 56-hub atlas), continuous 0-TP chaining works reliably.

---

## 4. Graph Structure, Centroids & Empowerment (`Phase 3`, `990.3 s`)

### Node Classification (`5,001` nodes)

| Class | Count | Share | Notes |
|---|---:|---:|---|
| `CORE_SCC` | **`2,042`** | `40.8%` | `90.3%` of all `HOLD` nodes are mutually reachable |
| `TERMINAL_TRAP` | `220` | `4.4%` | Empirical under `4,500 s` Phase 2 edge budget (not proven physical traps) |
| `TOUCH_ONLY_DYNAMIC` | `812` | `16.2%` | Dynamic touch achievable, `26`-tick calm hold unsolved |
| `UNREACHABLE` | `1,927` | `38.5%` | Mostly `z > 1.3–1.4 m` |
| `Garden-of-Eden` | `0` | `0.0%` | Every solved node has ≥ 1 incoming edge |

SCC sizes: `[2042, 6, 4, 2, 2, 2, 2, 2, 2, 2, ...]` (`2,944` total SCCs; viability kernel = `2,262`).

### Centroids over the `2,042`-Node Core SCC (`5,709` core edges)

| Definition | Winner | Metric | Avg Out / In | Worst-Case (Ecc) | Deg (out / in) |
|---|---|---:|---:|---:|---:|
| Out-Closeness Median | `Node #0` (`Birth #0`, `[0,0]`) | `9.94 s` (`4.2h`) | `9.94 s / 6.77 s` | `41.9 s` (`15h`) | `233 / 95` |
| Round-Trip Centroid | `Node #0` (`Birth #0`) | `8.36 s` | `9.94 s / 6.77 s` | `41.9 s` (`15h`) | `233 / 95` |
| Posture `ψ`-Medoid | `Node #0` (`Birth #0`) | `ψ = 2.850` | `9.94 s / 6.77 s` | `41.9 s` (`15h`) | `233 / 95` |
| In-Closeness Sink | `Node #5` (`head`, `[+0.03,−0.02]`) | `5.58 s` avg in | `12.51 s / 5.58 s` | `43.4 s` (`16h`) | `15 / 36` |
| **Minimax Graph Center** | **`Node #545`** (`head`, stand `CoM=0.54m`) | **`32.2 s` (`12h`)** | `12.18 s / 29.66 s` | **`32.2 s` (`12h`)** | `5 / 3` |
| `#2` Minimax Center | **`Node #601`** (`head`, stand `CoM=0.64m`) | **`32.7 s` (`13h`)** | `13.47 s / 19.85 s` | **`32.7 s` (`13h`)** | `6 / 3` |

*(Caveat: `Node #0`'s out-closeness lead is partly structural — it sits at `(0,0)` and served as Phase 1's branching root with `233` outgoing edges. Standing postures `#545` and `#601` win minimax worst-case reach by **`~10 s`** over the floor.)*

### Empowerment (`E_0` Blahut-Arimoto & `2s/4s/8s` Multi-Step Reach) by Posture Height

Overall at `σ = 0.00`: **`max E_0 = 7.870 bits @ #0`** (`reach4s = 8.12 b`), **`mean E_0(HOLD) = 1.676 bits`**, **`mean reach4s(HOLD) = 2.70 bits`**.

Excluding `Node #0` (`n = 2,261` `HOLD` nodes):

| Posture Band (`CoM_z`) | Nodes | 1-Step `E_0` mean | `R_2s` mean | `R_4s` mean | `R_8s` mean (max) |
|---|---:|---:|---:|---:|---:|
| Floor / Supine (`< 0.15 m`) | `1,082` | `1.790 b` | `1.34 b` | `2.97 b` | `6.12 b` (`9.67 b`) |
| Crawl / Kneel (`0.15–0.30 m`) | `767` | `1.542 b` | `1.05 b` | `2.51 b` | `5.43 b` (`9.61 b`) |
| **Crouch (`0.30–0.45 m`)** | `137` | **`1.460 b`** | **`0.76 b`** | **`2.07 b`** | **`4.50 b`** (`9.43 b`) |
| **Standing / Handstand (`> 0.45 m`)** | `275` | **`1.686 b`** | `0.94 b` | `2.45 b` | **`5.78 b`** (`9.45 b`) |

**Key insight:** The mid-squat crouch band (`0.30–0.45 m`) is an **empowerment valley** across every time horizon (`2s/4s/8s`). **Standing/handstand postures (`> 0.45 m`) rebound sharply above both Crouch and Crawl** at 1-step (`1.686 b`) and 8-second reach (`5.78 b`), while still trailing floor slightly because `E_0` is computed over the open-loop `node_a` edge graph where low postures stay passively stable and were denser in Phase 1/2 sampling.

---

## 5. 5-Level Noise & Gust Robustness Hierarchy (`σ = 0.00 → 0.55`)

| `σ` | Regime | Nodes `surv≥0.5` (`/2,262`) | Mean Node Surv | Edge `surv≥0.6` (`/4,000`) | Edge Mean `p` | Max `E` (bits) | Mean `E` (bits) | Mean Pain | Weighted Mean `z` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.00` | Zero noise | **`1,629`** (`72.0%`) | `0.706` | **`4,000`** | `1.000` | **`7.870`** | **`1.676`** | **`0.0175`** | **`0.386 m`** |
| `0.05` | Mild | `1,533` (`67.8%`) | `0.641` | `2,398` | `0.632` | `5.582` | `1.240` | `0.0235` | `0.370 m` |
| `0.15` | Moderate | `955` (`42.2%`) | `0.370` | `1,338` | `0.410` | `4.195` | `0.814` | `0.0869` | `0.294 m` |
| `0.30` | Heavy | `239` (`10.6%`) | `0.103` | `542` | `0.238` | `2.720` | `0.423` | `0.2575` | `0.227 m` |
| `0.55` | Storm | **`3`** (`0.1%`) | `0.011` | `294` | `0.141` | `1.720` | `0.241` | **`0.5377`** | **`0.208 m`** |

- **Strong empirical confirmation of the noise-hierarchy hypothesis:** As noise rises `0.00 → 0.55`, mean destructive pain jumps **31×** (`0.0175 → 0.5377`), survival-weighted altitude collapses **46%** (`0.386 → 0.208 m`), and feet/handstands collapse fastest (`0.40 m → 0.17 m`).
- **Only 3 nodes survive Storm (`σ = 0.55`) at `>= 50%`:** all flat-on-the-ground `r_foot` postures — **`#4006` (`CoM=0.07m`, `pain=0.230`)**, **`#4026` (`CoM=0.08m`, `pain=0.386`)**, and **`#4067` (`CoM=0.11m`, `pain=0.392`)**.
- **Important nuance at `σ = 0.00`:** Only `1,629 / 2,262` (`72%`) pass static open-loop `node_a` hold because ~633 dynamically balanced poses drift outside the `5 cm` sphere without closed-loop MPC feedback.

---

## 6. Cycles, Tricks & Visual / Physicality Audit

- **`549` directed cycles discovered:** `12` gait cycles, `12` cross-part trick cycles (up to `z = 0.91 m` across 3 parts, e.g., `#1388 → #3388 → #497`, `head/l_hand/l_foot`, `meanPain = 0.0023`), and `12` vertical cycles (up to `0.675 m` `z`-span). Highlight zero-pain overhead cycle: **`#2636 ↔ #2707` (`r_hand`, `z = 1.25 m`, `0.60 m` XY span, `meanPain = 0.00`)**.
- **Visual audit of all 5 rendered PNGs** (`atlas_5k/humanoid_neck/`):
  - `workspace_reachability_5parts.png`: clean 5-part reachability + non-monotonic altitude curves.
  - `transition_matrix_and_apsp.png`: clear block-diagonal + cross-part band structure (reflecting round-robin interleaving), smooth unimodal hop distribution peaking at 7 hops, visible time-vs-pain Pareto front, stark `7.5%` / `26.3%` 0-TP bars.
  - `empowerment_and_terminals_3d.png`: sharp separation of `CORE_SCC (2,042)`, `UNREACHABLE (1,927)`, `TOUCH_ONLY (812)`, `TERMINAL_TRAP (220)`; clean `E_0` and `4s` reach scatter plots.
  - `noise_robustness_5k.png`: monotonic node/edge/empowerment decay and 31× pain rise; slight minor note that `l_hand` (`0.275 m`) stays slightly higher than `head` (`0.215 m`) at `σ = 0.55` due to very low sample count (`n = 3` survivors ≥ 0.5).
  - `cycles_tricks_and_journeys_filmstrip.png` + CPU audit of `highlights_5k_showcase.npz` (`10` clips, `minZ = +0.013..+0.055 m`, zero floor tunneling, `pen = -0.8..-5.1 mm`, `maxV = 0.67–1.85 m/s`, `maxJV = 5.8–12.6 rad/s`):
    - **Rock-solid CPU replays:** `r_hand 1.29 m` (`finalE = 4.7 cm`), `l_foot handstand 1.13 m` (`finalE = 3.4 cm`), `head → l_hand 1.28 m` (`minE = 3.8 cm`), `l_hand → r_hand 1.27 m` (`minE = 2.5 cm`), `r_hand → l_hand 1.27 m` (`minE = 4.0 cm`).
    - **Open-loop `fp32 → fp64` CPU replay drift:** Unstable balances tip late when replayed open-loop (`head 1.15 m`: `minE = 6.1 cm → finalE = 26.1 cm`; `l_hand 1.36 m`: `10.4 → 60.4 cm`; `r_foot 1.13 m`: `12.7 → 137.0 cm`; `r_hand → l_hand #2735→#1735`: `finalE = 20.8 cm`).

---

## 7. Parameter Decisions, Honest Limitations & Next Steps

### First-Principles vs. Engineering Parameters
- **First-principles scales:** `L = 1.197 m`, `τ₀ = 0.349 s`, `v₀ = 3.427 m/s`, `pos_tol = 0.042 L = 5.03 cm`, `v_calm = 0.10 v₀`, `hold_ticks = 26` (`1.04 s ≈ 3 τ₀`), `τ_fat = 6 τ₀ = 2.10 s`.
- **Engineering caps (documented for cleanup):** `p2_cap_sec = 4500 s` (`6,043 / 30,256` candidate pairs tested), `ls_iterations = 50` (occasional solver warnings on unpenalized hard impacts), `action_smoothing = 0.55`, fixed `25 Hz` control bandwidth (`frame_skip = 10`), `S = 64–512` splines, `edge_n_tested = 4,000` in Phase 3 noise sweep.

### Key Limitations Found
1. **Task-space non-Markovianity (`7.5%` 0-TP chains):** `(part, x, y, z)` nodes do not uniquely specify full-body `(qpos, qvel)`, so chaining open-loop edges fails 92.5% of the time without waypoint re-planning.
2. **Unphysical whips when pain/effort/torque are ignored:** Phases 1–2 reach `7.9–12.6 rad/s` (`~720°/s`) limb whips, brief hop-reaches, and occasional `ls_iterations = 50` stiffness spikes.
3. **Open-loop `fp32 → fp64` drift:** Unstable bipedal/handstand `u_seq` replays diverge after `~1.5–2 s` without closed-loop MPC feedback.
4. **Fixed control bandwidth:** Even at `σ = 0.00`, we have not yet swept control authority (`50–100 Hz`, zero smoothing, larger `S`, or torque caps).

### Recommended Next Steps
1. **Fix 0-TP chaining:** Either canonicalize nodes in full-body posture space (merging `(part, xyz)` with posture clusters) or run fast online closed-loop Dial-MPC tracking along APSP waypoints.
2. **Regularize physicality:** Add joint-velocity/jerk and pain/effort costs (or sweep a Pareto axis from "no-limit acrobatic" to "gentle safe") and increase `ls_iterations` to `100`.
3. **Sweep control authority vs. noise:** Map empowerment on the 2D grid `(control bandwidth, noise σ)` so "high control, zero noise" is explicitly separated from fixed `25 Hz` control.

---

## 8. Playable Commands & Generated Files

```bash
# Full 5K showcase (10 clips: extreme holds, cross-part swaps, storm test)
.venv/bin/python watch.py --playable atlas_5k/humanoid_neck/highlights_5k_showcase.npz --chronological

# Zero-noise 56-hub empowerment showcase (16 clips, 0.0000 CPU replay err, no storm kicks)
.venv/bin/python watch.py --playable atlas_non_ml/humanoid_neck/showcase_no_noise_empowerment.npz --chronological

# Shortest-time hubs & 5K standing minimax centers (#545, #601)
.venv/bin/python watch.py --playable atlas_non_ml/humanoid_neck/showcase_fastest_hubs.npz --chronological
```

**Plots & Explorer:**
- [workspace_reachability_5parts.png](atlas_5k/humanoid_neck/workspace_reachability_5parts.png)
- [transition_matrix_and_apsp.png](atlas_5k/humanoid_neck/transition_matrix_and_apsp.png)
- [empowerment_and_terminals_3d.png](atlas_5k/humanoid_neck/empowerment_and_terminals_3d.png)
- [noise_robustness_5k.png](atlas_5k/humanoid_neck/noise_robustness_5k.png)
- [cycles_tricks_and_journeys_filmstrip.png](atlas_5k/humanoid_neck/cycles_tricks_and_journeys_filmstrip.png)
- [atlas_5k_explorer.html](atlas_5k/humanoid_neck/atlas_5k_explorer.html)
- [atlas_5k_summary.json](atlas_5k/humanoid_neck/atlas_5k_summary.json)
