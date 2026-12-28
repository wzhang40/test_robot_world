# Locomotion, Hard-Tube & `SE(3)` Warp-Islands Summary: What We Tried, What Worked, What Didn't & What Next

> **Living Summary (`2026-12-28`):** Authoritative executive record of our constant-velocity locomotion and diversity campaign on `humanoid_neck` ($L = 1.197\text{ m}$, $M = 20.5\text{ kg}$, $F_0 = 201.1\text{ N}$, $v_0 = \sqrt{gL} = 3.4268\text{ m/s}$, $\tau_0 = \sqrt{L/g} = 0.349\text{ s}$, Pain/Fatigue/Noise = `OFF` in Phase 1, `core/` 100% untouched). Cross-linked from [AGENTS.md](../../AGENTS.md), [PROJECT_OUTLINE.md](../PROJECT_OUTLINE.md), [IDEA_TREE.md](../IDEA_TREE.md), and [LESSONS_LEARNED.md](../LESSONS_LEARNED.md).

---

## 1. Progression Overview (From `0.25 m/s` Stagger to `4.25 m/s` Upright Bipedal Sprinting)

| Stage / Experiment | Method (`core/` Untouched) | Peak Verified `0`-Wall Speed (`fp64` CPU) | Emergent Gait & Key Takeaway |
| :--- | :--- | :--- | :--- |
| **1. Zero-Training Pretrained Baselines & 24-Grid Ready Steps** (`queries/eval_five_naive_baselines.py`, `eval_option2_ready_24grid.py`) | Reused `r16` policy + `MJPC` stop-and-go Ready CoM waypoints (`8 dirs × {L/8, L/4, L/2}`) | `0.25 – 0.54 m/s` (`z = 0.56 m`) | Upright stepping works without ML, but stopping at every waypoint wastes momentum ("zombie/drunk walk"). |
| **2. Quick 4-Heuristic `MJPC` Continuous Upright Shootout** (`queries/eval_four_upright_heuristics.py`) | `H1` Halfway-advancing Ready CoM (`0.43 m/s`), `H2` Moving CoM `c_0 + v*t` (`0.43 m/s`), `H3` `r_posture * r_vel` (`0.72 m/s`), `H4` `High * Fast` (`1.10 m/s`) | `1.10 m/s` (`+22.0 m / 20 s`, `z = 0.54 m`) | Proved `MJPC` finds `1.10 m/s` upright strides/vaults immediately when height is rewarded, and exposed the inside-rollout 50% goalpost-jump cliff paradox. |
| **3. Fixed `R = 3.0 L` (`3.59 m`) Never-Released Physical Hard Tube** (`queries/run_3L_hard_tube_mjpc_7speeds.py`, `train_3L_hard_tube_ppo.py`) | `250 Hz` Courant-stable solid inner wall across 7 dyadic speeds `{1/32..2.0} v_0`: `MJPC (argmax)` vs persistent `GPU-PPO` (`157M` steps) | `MJPC`: `0.86 m/s` (`4/7` speeds)<br>`GPU-PPO`: **`1.71 m/s`** (`5/7` speeds, `CoT_min = 0.605`) | Closed-loop `GPU-PPO` beat `1.28 s` myopic `MJPC` `2×` (`+52.3 m / 30 s`, `100%` 0-wall), but `3.43–6.85 m/s` crashed at `t < 0.25 s` because fixed `0.78 m` spawn clearance violated $l > \frac{v^2}{2a}$. |
| **4. Two-Zone Velocity-Scaled $R(v) = 2L + w_{\text{sig}}(v)$ Hard Tube + Center-Gated Speed Ratchet** (`--mode twozone_ratchet`, `283M` steps) | Zero-signal `2L` central arena + Newtonian $w_{\text{sig}}(v) > \frac{v^2}{2a} + v\tau_{\text{prep}}$ warning ramp + between-rollout speed ratchet | **`2.63 m/s`** (`3/4 v_0`, `+103.9 m / 40 s`, `100%` 0-wall, `CoT = 0.74`) | Eliminated high-speed launch crashes (`+54%` faster than fixed `3L`), **but unimodal PPO collapsed 100% onto ground barrel-rolling** because passive wall pushes on a `mu = 1.0` floor naturally seed rolling torque. |
| **5. `9D` Torso-Only `SE(3)` 8-Island Open-Front Warp Bubble** (`runs/humanoid_neck/warp_islands/`, `189M` steps) | `GroupedIslandActorCritic` (`torch.bmm`) + $C^1$ open-front stadium bubble + `9D` `[g_body, u_body, tanh(0.5*omega_b*tau_0)]` | `Island 0`: `1.30 m/s` seated crouch-gallop<br>`Island 7`: `1.37 m/s` `e_3` log-roll | `9D` torso `SE(3)` kept torso upright (`45°`) while folding legs to `z = 0.20 m` (discovering a fast seated row-gallop!) because `SO(3)` torso orientation alone leaves leg extension unconstrained. |
| **6. `10D SE(3) × (h/h*)` 6-Island Open-Front Warp Bubble + Persistent `MJPC` Ring Buffer** (`milestones/se3_warp_islands_v3/`, `206M` steps) | Added car-safe equilibrium-relative height $h(t)/h^*(q_{\text{seed}}) \ge 0.76$ + `2,048`-pair/island `MJPC` expert buffer + 3-update critic warmup | **`4.25 m/s`** (`1.24 v_0 = 15.3 km/h`, `+106.6 m / 26 s` bubble; **`3.99 m/s`, `+116.9 m / 30 s` pure `fp64` free floor `xfrc===0`**) | **Breakthrough:** Unlocked genuine alternating bipedal sprinting (**`+62%` faster than `2.63 m/s` barrel-rolling!**) plus `1.57 m/s` prone crawl, `1.82 m/s` supine crab-scoot, and `2.69 m/s` `e_1` roll — **zero limb names, zero `core/` edits**. |

---

## 2. What Worked (Verified First-Principles Mechanisms)

1. **`250 Hz` Courant-Scaled Physical Hard Wall (`kp_g, kd_g` from link mass `m_b`) + `1.28e-4` GPU/`fp64` Parity:** Never releasing the wall during training while verifying self-propulsion at `F_wall === 0` (`xfrc_applied === 0` on open floor) eliminates sim-to-free dynamics shift.
2. **Newtonian Spin-Up & Braking Runway $w_{\text{sig}}(v) > \frac{v^2}{2a_{\text{eff}}} + v\tau_{\text{prep}}$ ($a_{\text{eff}} = \mu g / s_f$):** Cancels $g$ cleanly in Froude units $(v/\sqrt{gL})^2 / (2\mu)$ and guarantees enough time/space to accelerate from rest at any speed $v$.
3. **$C^1$-Smooth Open-Front Alcubierre Warp Bubble (`d_clamp = d_h - max(0, d_h·u) u` + Surf-Sliding):** Removes the front wall completely so sprinting strides never slam into a front barrier, while rear semicircular + side-rail walls enforce minimum forward speed and straight heading.
4. **Per-Quantile / Per-Island Advantage & Critic Variance Normalization + Pre-Ratchet GAE Bootstrap:** Stops violent high-speed wall collisions from drowning out solvable-speed policy gradients and prevents Bellman value sandbagging when speed ratchets up.
5. **Independent `GroupedIslandActorCritic` (`torch.bmm`) + Equilibrium-Relative $h / h^*(q_{\text{seed}})$ + Persistent `MJPC` Ring Buffer:** Zero gradient interference across movement families; car-safe ($h_{\text{car}}^* = 0.14 L$ stays low while $h_{\text{ready}}^* = 0.56 L$ keeps legs extended); persistent `2,048`-pair expert co-training + 3-update critic warmup preserves `MJPC` multi-step balance discoveries.

---

## 3. What Didn't Work (And Exact Root Causes)

1. **Narrow `0.16 L` (`19 cm`) `xfrc = 0` "Ghost Tube" & `max_lag` Tube-Waiting (`Retired`):** Narrower than the robot's `0.95 m` shoulders and exerted zero physical force, allowing the robot to fall outside the drawn green tube.
2. **Short-Horizon (`1.0–1.28 s`) Unconstrained Speed Rewards & `MPPI` Soft-Averaging:** `1 s` horizons cash in $Mg\,\Delta z$ via tree-fall dives; `MPPI` averages left-foot and right-foot splines to zero (`10×` worse than `MJPC` greedy `argmax`).
3. **Open-Floor `H4` PPO With `-18` Fall Penalty (`0.05 m/s` Statue Freeze):** Without a moving physical rear wall penalizing standing still, heavy fall penalties teach rigid standing statues.
4. **Unimodal PPO Mode Collapse Onto Barrel-Rolling (`2.63 m/s` Local Minimum):** Passive rear-wall shoves against ground friction create immediate rolling angular momentum, so rolling dominates early returns and overwrites slower toddler stepping before running can emerge.
5. **One-Shot Round-0 `MJPC` Behavioral Cloning Without Critic Warmup:** Un-warmed value-function gradients in PPO Updates `1–3` immediately scrambled `45` steps of Round-0 `MJPC` BC weights until we added a 3-update critic warmup (`pg_coef = 0`) + persistent ring-buffer co-training.
6. **Hard `out_of_niche` (`0.40 s`) Resets Cutting Off Somersault Landings (`SPIN_E2_IMID`) & Stumble Recovery:** Terminating worlds after `10` ticks outside the Voronoi cone prevented upright sprinters from learning floor-to-sprint get-ups and cut off `SPIN_E2_IMID` mid-somersault and `SPIN_E3_IMIN` during rigid-body limb precession.
7. **Penalizing Only Action Smoothness `du_sq = ||a_t - a_{t-1}||^2` Without Torque/Power `CoT`:** Holding an unused limb statically outstretched (`a_t = const`, such as the right arm during `4.25 m/s` sprinting) incurs `du_sq === 0.0` penalty while acting as a static pitch counterweight.
8. **Replaying Warp-Bubble Fallback Clips in Generic `watch.py --playable`:** `watch.py` draws `tgt = x_bubble` (the bubble center `3.4 m` *ahead* of the backwall) as a green sphere without drawing the rear wall behind the robot — making failed `[LEARNING]` islands (`4, 5`) being pushed from behind by the invisible rear wall look as if the green sphere in front is dragging them. Use `play/watch_warp_islands.py` (which draws the U-shaped rear wall and has `T` for pure `xfrc === 0` free floor) or `milestones/se3_warp_islands_v3/free_floor_self_propelled_4modes.npz` (`100%` `xfrc === 0`).

---

## 4. What Next (Prioritized Research Queue)

1. **Immortal Stumble-Recovery + `CoT` Arm-Coordination Polish (`Branch 2.1d`):**
   - Remove `collapsed_niche` resets (`done = bad_env | tout` only; fallen states earn `0` positive speed reward via `niche_gate -> 0` while remaining free to push off the floor and stand back up), and add a mild dimensionless mechanical torque/power `CoT` penalty so the stiff right arm relaxes into natural reciprocal counter-swing and `SPIN_E2_IMID` / `SPIN_E3_IMIN` complete full roll cycles.
2. **Physical Speed Limit & "Weird Faster Gaits" Champion Tournament (`Branch 2.1e`):**
   - Seed a posture-free (`niche_gate === 1.0`) Open-Front Warp Bubble from *all* discovered islands + broader `MJPC` / evolutionary search so bipedal sprinting (`4.25 m/s`), 4-limb cheetah/handspring bounding, and diving vaults compete freely toward the body's true actuator power/joint-speed ceiling.
3. **Pruned `60 / 192` Discrete Chiral Kinematic Taxonomy (`Branch 4.1b`):**
   - Use fast `Hang-and-Stand` + short `MJPC` probes across the `24` zero-spin cube attitudes + `36` single-axis global spins (`60` clean modes; `96` with tucked/extended inertia; `192` with high/low elevation) to identify which discrete cells are physically viable for a given body before allocating deep RL compute, and auto-classify every discovered gait into its `1-of-192` cell.
4. **Phase-2 Local Pain/Fatigue/Noise (`Branch 2.2`) & Cross-Body Generality Proof (`Branch 5.1`: `rover`, `snake`, `scorpion_quad`).**
