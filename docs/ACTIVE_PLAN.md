# Active Execution Plan (`docs/ACTIVE_PLAN.md`)

> **Status:** `DRAFT — Awaiting User Alignment` (No solver cleanup or new training launched yet; previous untouched version committed & pushed to GitHub at `ac3f1ca`).
> **Protocol:** Update this file whenever we revise decisions during discussion. When the user says to execute, **print this entire file to the chat first**, then execute step by step.

---

## 0. Overall Goal & Why We Are Doing Each Piece

Our overarching goal is a **100% body- and world-general solver** where any robot `.xml` (and optional query) goes in and verified, `60 FPS` closed-loop physical capabilities come out — with **zero hardware-dependent math**, **zero body-part priors**, and **minimal, justifiable moving parts** so we always know *why* something succeeded or failed.

From our last three experiments, we learned three crisp facts:
1. **Pure first-principles task rewards work best when unpolluted:** `r = (max(0, v) / v_0) * gate` (`4.22 m/s` sprint) and pure telescoping jump progress `r_t = max(0, M_t - M_{t-1})` (`1.05 m` CoM leap, `0.915 m` hurdle clearance, `1.81 m` broad-jump chasm) require zero shaping constants.
2. **$1/f$ Pink motor exploration (`beta = 1`, equal variance per timescale octave) breaks multi-step action plateaus `30x` faster** (`Update 30` vs `Update 920` on `01_highest_point`), **but** our first modular draft wrapped it in `8` arbitrary thermostat magic numbers (`0.86`, `1.16`, `patience=6`, `0.6%`, `25%`, `rank^1.35`, `0.30+0.90c`) plus two flawed/inferior variants (`layer_craziness` and input-only `levy_quench`), and coupled batch memory directly to `N = K * M` (`1,344`).
3. **Unconstrained `max v` (`gate === 1.0`) exposed a one-way gravitational state-visitation sink:** an untrained upright body falls in `0.4 s` (`10 / 500` ticks), so `98%` of samples live on the floor (`z ~ 0.18 m`, where `DOMiNO` found `1.16 m/s` crab-scooting vs `0.04 m/s` greedy, but never practiced upright running).

---

## Step 1 — Clean Up the Modular Solver (One Change at a Time + Familiar Regression Gate)

*Git rule: `ac3f1ca` already preserves the untouched pre-cleanup code & results. Commit each clean sub-step below separately.*

### 1A. Hardware-Independent Execution (`queries/ppo_solver.py`)
- **What:** Decouple **algorithmic batch specs** (`K` branches, `M = 1024` rollouts/branch, `T = 64` steps, `minibatch_size = 1024`) completely from **physical GPU VRAM** (`max_phys_envs`).
- **How:** If `K * M > max_phys_envs`, run rollouts in physical chunks that fit in VRAM and use standard PyTorch `BatchSampler` / gradient accumulation for SGD updates.
- **Why:** The mathematical gradient update becomes bit-for-bit identical whether `K = 1` or `K = 192` and whether run on an 8 GB laptop or an 80 GB server; removes the `1,344 = 8192 // 6` leftover.

### 1B. Minimal, Magic-Free Exploration Primitives (`queries/exploration_strategies.py`)
- **What:**
  1. Remove `layer_craziness` and `levy_quench`.
  2. Replace the `8`-constant `StagnationThermostat` with a **parameter-free uniform spectrum + return-weighted self-adaptation**:
     - Across the `M` parallel worlds of branch `k`, assign a simple uniform ramp $r_m = \frac{m}{M - 1} \in [0, 1]$ (`m = 0` is exact test-time `c = 0`; `m = M - 1` is `c = T_k`), scaling base policy `std` as $\sigma_{\text{eff}} = \sigma_{\text{base}} \cdot (1 + c_{k,m})$ (Wait: at `c = 0`, $\sigma_{\text{eff}} = \sigma_{\text{base}}$ during stochastic rollouts and `0` at deterministic `fp64` eval — zero `0.30` or `0.90` magic numbers!).
     - Adapt $T_k$ directly from the batch's own empirical returns: let $c_k^*$ be the advantage-weighted mean of $c_{k,m}$ among positive-advantage worlds ($A_{k,m} > 0$). Under a neutral uniform spectrum on $[0, T_k]$, $\mathbb{E}[c] = 0.5\,T_k$; if higher-noise worlds outperform ($c_k^* > 0.5\,T_k$), $T_k$ naturally grows toward $2\,c_k^*$; if quieter worlds outperform ($c_k^* < 0.5\,T_k$), $T_k$ naturally shrinks toward $2\,c_k^*$.
  3. Keep only **3 clean, orthogonal options** so ablations stay unambiguous:
     - `white` : Standard PPO Gaussian noise ($\beta = 0$).
     - `pink`  : Equal-energy-per-octave $1/f$ Pink motor noise ($\beta = 1$) + self-adapting $c_{k,m} \in [0, T_k]$.
     - `domino`: `K` parallel reward-maximizing branches repelling in body-blind `10D` sensorimotor space + `pink` (with optional `--use-rnd` toggle only when testing flat-maze curiosity).

### 1C. Mandatory Familiar-Task Regression Gate (Before Any Scale-Up!)
- **Test 1 (Jump 01 Local-Minimum Escape, `250` updates):** Run cleaned `pink` on `humanoid_neck` `01_highest_point`.
  - **Pass criterion:** Must break `1.18 m` rapidly and reach **`>= 1.44 m`** on `fp64` CPU (matching or beating the `1.456 m` pre-cleanup result), verified visually via rendered filmstrip (confirming real airborne jump + overhead arm reach, zero glitches).
- **Test 2 (Upright `front_high` Sprinting, `600–800` updates):** Run cleaned `pink` on `humanoid_neck` `mode_1_upright_front_high`.
  - **Pass criterion:** Must reach **`>= 3.8–4.2 m/s`** clean alternating bipedal sprinting on `fp64` CPU free floor (matching our `3.81 m/s @ Upd 800` / `4.22 m/s @ Upd 1400` gold standard), verified visually via rendered filmstrip.
- **Stop & diagnose immediately** if either familiar test regresses or shows unnatural motion.

---

## Step 2 — Full `6`-Jump Pure-Physics Run With Cleaned `pink` (+ Cross-Body Check)

*(Executed only after Step 1C passes!)*
1. Run all `6` pure-physics jump objectives to `1,000` updates on `humanoid_neck` with cleaned `pink` to compare 1-to-1 against the `1,000`-update `white` baseline (`1.388 m` highest point, `1.045 m` CoM, `0.915 m` clearance, `0.672 s` air time, `1.680 m` air CoM, `1.811 m` contact chasm) — visually checking whether `01_highest_point` now discovers the `1.69+ m` plyometric squat-jump + overhead reach and whether `05/06` discover multi-step sprint run-ups.
2. Run a short cross-body verification (`scorpion_quad`, `triped_alien`, `rover_open`) with zero code edits to confirm body-blind jump generality (including honest behavior on a wheeled car).

---

## Step 3 — Zero-Human-Prior Locomotion via Self-Discovered `F_ext === 0` Equilibria

*(Executed after Step 2, or swapped with Step 2 if prioritized by user.)*
- **Why:** Fixes Acid Test B's `98%` floor gravity trap (`0.4 s` fall in a `20 s` episode) **without** human-named `SE(3)` boxes.
- **How:** Take the body's self-discovered `Hang-and-Stand` (`F_ext === 0`) balanced equilibria `(q_k*, R_k*, h_k*)`, anchor branch `k` to equilibrium `k`'s neighborhood (resetting if the body collapses out of `(R_k*, h_k*)`'s basin), and run `domino` / `pink` maximizing `r = max(0, v_par) / v_0`.
- **Verification:** Visually verify on `humanoid_neck` (does it automatically discover `4+ m/s` upright running alongside crawling/scooting without human `SE(3)` queries?) and `rover_open` (anchors only on upright 4-wheel equilibrium, never upside-down).
