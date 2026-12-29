# Universal Capability Taxonomy, Constraint Cheatsheet & North-Star Vision

> **Why This File Exists:** When we are deep inside solver math, contact kernels, or PPO hyperparameters, read Section 1 first so we never forget *why* we are building constrained specialists — and use Section 2 as our master 100% body-blind checklist of physical capabilities.

---

## 1. North-Star Vision: Why We Train Constrained Specialists First

Ideally, given only a robot `.xml` and a physics world, an open-ended learner would automatically explore and master every physical capability on its own as its competence grows. In practice, unconstrained RL / continuous diversity (`DOMiNO`) easily settles into small local variations inside the lowest-energy basin (e.g. 5 slightly different ways to inch on the floor) instead of crossing large gravitational and topological barriers (standing, sprinting, handstands, aerial flips).

Therefore, our roadmap follows **three deliberate stages**:

1. **Stage 1 — Systematic Mechanical Auxiliary Grid (*Proving Feasibility & Generating Expert Trajectories*):**
   - Partition **universal 3D multi-body mechanics** (initially on flat ground, with zero body-part names or humanoid assumptions) into distinct constrained auxiliary tasks.
   - An individual specialist mastering one constrained task **proves physical feasibility** for that body (or honestly prunes physically impossible cells, like an upside-down car) and produces **verified high-performance demonstration trajectories**.
2. **Stage 2 — Unified Multi-Skill Controller with Smooth, Robust Transitions (*Immortality*):**
   - Individual specialists are **not** the final product — they are teachers and building blocks.
   - Distill / compose all feasible skills and transitions (`Skill A <-> Ready <-> Skill B`, plus perturbation/fall recovery from any reachable state) into **one unified closed-loop controller** (`60 FPS`) that can execute every mastered skill and switch smoothly and robustly between tasks without dying.
3. **Stage 3 — Generalization & Invention of Unseen Skills (*True Goal*):**
   - Mastering this complete flat-ground mechanical basis gives the robot a rich motor representation (balance, momentum generation, aerial angular-momentum control, braking, directional impulse).
   - The ultimate payoff is **transfer and invention**: generalizing those learned primitives to **new environments** (stairs, uneven ground, slopes, obstacles, altered gravity) and **recombining / inventing new movements not explicitly trained on** — eventually replacing manual constraint grids with self-directed curriculum expansion.

---

## 2. What Rigid-Body `SE(3)` Covered vs. What Multi-Body Physics Adds

| Physical Layer | Dimensions (100% Body-Blind) | What It Separates |
| :--- | :--- | :--- |
| **A. Steady Rigid-Body `SE(3)` (`60` modes)** | `24` 3D cube attitudes relative to `(Travel u, Right r, Up -g)` (`ω = 0`) + `36` single-axis spins (`Roll, Pitch, Yaw` × `{CW, CCW}`) | Upright vs. prone vs. supine vs. sideways vs. inverted; barrel-roll vs. cartwheel/handspring vs. pirouette. |
| **B. Coarse Shape / Height Proxies (`60 -> 192` modes)** | CoM elevation `{High, Low}` within XML kinematic span + moment of inertia `{Extended High-I, Tucked Low-I}` | Tall upright sprint vs. low crouch/crawl; layout spin vs. tucked spin. |
| **C. Path & `v = 0` Geometry *(Added)*** | Zero-translation `v = 0, ω ≠ 0`; curved turning radius `κ = ω_up / v ≠ 0`; vertical/ballistic flight `v ∥ -g` | Stationary pirouettes/headspins/car-donuts; banked cornering; jumping. |
| **D. Contact & Flight Duty-Factor *(Added)*** | Grounded fraction `duty ∈ {100% grounded, periodic aerial 0 < duty < 100%, 0% pure flight}` + support footprint radius `/ L` | Grounded fast-walk/skate/slither vs. running vs. kangaroo hopping/bounding; narrow pinpoint balance vs. wide sprawl. |
| **E. Aerial Topological Winding *(Added)*** | Net airborne rotation integral $\Delta\theta_{\text{air}} = \int_{\text{air}} \boldsymbol{\omega}\cdot\hat{\mathbf{a}}\,dt \in \{0, \pm\pi, \pm 2\pi\}$ | Clean `0°` jump vs. `180°` Fosbury turn/dive-roll vs. `+360°` frontflip / `-360°` backflip / side-aerial / `360°` spin-jump. |
| **F. Dynamic Internal Deformation *(Added)*** | Radial pumping $\dot{r}_{\text{gyr}}$ (`crouch -> explode -> tuck`), in-phase vs. anti-phase actuator coordination, traveling waves | Two-leg hop / dolphin bound vs. alternating stride; peristaltic/S-wave slithering. |
| **G. Energetic & Impact Regime *(Added)*** | `Min CoT` (efficiency) vs. `Max v` (speed); peak contact force ceiling $\max F_c / (Mg)$ | Calm efficient walking vs. all-out sprinting in the *same* upright corridor; soft cat-like landings vs. crash dives. |

---

## 3. Master Capability Checklist & Constraint Cheatsheet

### Family 1 — Equilibria, Ready Hubs & In-Place Spins (`v ≈ 0`)
- [ ] **1.1 Zero-Force Static Equilibria (`Hang -> F_ext === 0, v = 0, ω = 0`):** Discover feasible rest postures across all `24` `SE(3)` attitudes × `{High, Low}` × `{Narrow, Wide support}`. *(Baseline `155+` postures discovered in `core/general_hang_rl_core.py`.)*
- [ ] **1.2 High-Empowerment Ready Hubs (`core/standby_empowerment.py`):** Filter/rank `1.1` equilibria by short-horizon (`~2 τ_0`) reachable 3D CoM + reach covariance $\frac{1}{2}\log_2\det\text{Cov}$ across calm vs. noisy/storm regimes (automatically rejects dead sinks like an upside-down car).
- [ ] **1.3 Pure In-Place Rotations (`v ≈ 0, ω ≠ 0`):** Stationary yaw turns/pirouettes (tall, crouched, inverted headspin/hand-spin, wheeled pivot/donut) with CoM drift bounded inside `r <= 0.25 L`.

---

### Family 2 — Steady Locomotion (`v ≠ 0`)
- [ ] **2.1 The `192` `SE(3) × {High, Low} × {High-I, Low-I}` Straight-Line Grid (`Max v`):**
  - Priority subset (`33/36` mastered in shaped baseline; `4.22 m/s` `upright_front_high` mastered in pure `max(0, v) * gate`; full re-benchmark queued in `Branch 2.1g`).
- [ ] **2.2 Efficiency-Optimal Gaits (`Min CoT` at Target Speeds `v*`):** Discover natural walking $\to$ trotting $\to$ running gait transitions inside the same `SE(3)` attitude by sweeping `v*` or `--cot-weight > 0`.
- [ ] **2.3 Contact / Flight Duty-Factor Split:**
  - *100% Grounded Race-Walk / Glide:* Require at least `1` active world contact at all times (`t_air == 0`).
  - *Periodic Aerial Hop / Kangaroo Bound:* Require periodic zero-contact flight pulses (`t_air >= 0.25 τ_0` per cycle).
- [ ] **2.4 Curved & Banked Steering (`κ = ω_up / v`):** Sustained turning at speed across tight (`R_turn = 1 L`), medium (`3 L`), and wide (`8 L`) radii, left and right.

---

### Family 3 — Ballistic Jumps & Aerial Acrobatics *(6 Objectives × 5 Constraint Axes)*

**Base Pure-Physics Jump Objectives** *(unconstrained `1,000`-update baseline `DONE` in `queries/minimal_physics_jumps.py`)*:
1. `01_highest_point` ($\max_t z_{\max}$)
2. `02_highest_com` ($\max_t z_{\text{CoM}}$)
3. `03_highest_lowest_point` ($\max_t z_{\min}$ full-body floor/hurdle clearance)
4. `04_longest_airborne_time` ($\max (t_{\text{land}} - t_{\text{to}})$)
5. `05_farthest_airborne_com` ($\max \|\mathbf{c}_h(t_{\text{land}}) - \mathbf{c}_h(t_{\text{to}})\|$)
6. `06_farthest_contact_gap` (true floor-chasm sandpit gap held for `1.3 τ_0` post-landing)

**5 Body-Blind Jump Constraint Axes (to prevent belly-flop collapse & unlock real athletics/acrobatics):**
- [ ] **3.1 Takeoff Preparation (`Standing-Box` vs. `Sprint Run-Up`):**
  - *Standing-Box:* Pre-takeoff CoM confined to $\|\mathbf{c}_h(t) - \mathbf{c}_h(0)\| \le 0.30\,L$ (pure standing vertical & standing broad jump).
  - *Running Takeoff:* Require horizontal takeoff speed $v_h(t_{\text{to}}) \ge 0.60\,v_0$ (forces multi-step sprint run-up $\to$ Olympic running long jump / running high jump).
- [ ] **3.2 Landing Viability (`Free Dive` vs. `Stick-the-Landing`):**
  - *Stick-the-Landing:* Within `1.5 τ_0` after touchdown, return to balanced pre-jump attitude & height ($R(t_{\text{end}}) \approx R(0)$, $h(t_{\text{end}}) \ge 0.75\,h(0)$, $v \approx 0$) with soft peak landing impact.
- [ ] **3.3 Aerial Topological Winding ($\Delta\theta_{\text{air}} = \int_{\text{air}} \boldsymbol{\omega}\cdot\hat{\mathbf{a}}\,dt$):**
  - *`0°` Clean Jump:* $\|\boldsymbol{\omega}_{\text{air}}\|\tau_0$ bounded, preserving upright/takeoff attitude.
  - *Pitch `+360°` / `-360°` (+ Stick-Landing):* True airborne **Frontflip** & **Backflip** landing cleanly on support limbs.
  - *Roll `±360°` (+ Stick-Landing):* Airborne **Side Aerial**.
  - *Yaw `±360°` / `±720°` (+ Stick-Landing):* Airborne **`360°`/`720°` Spin Jump**.
  - *`180°` Arch / Turn + `03_highest_lowest_point`:* **Fosbury-Flop** high-jump / dive-roll hurdle clearance.
- [ ] **3.4 Aerial Body Shape (`Tucked Low-I` vs. `Extended Layout High-I`):**
  - *Tuck:* Minimize airborne radius of gyration $r_{\text{gyr}}$ (fast cannonball flips).
  - *Layout / Swan:* Maximize airborne $r_{\text{gyr}}$ (layout backflip / full-extension leap).
- [ ] **3.5 Non-Tall Launch & Multi-Hop Chains:**
  - *Floor Kip-Up:* Start from supine/prone equilibrium $\to$ airborne flight $\to$ stick tall balanced landing.
  - *Consecutive Multi-Hop / Triple-Jump:* Maximize cumulative chasm / height across `3+` consecutive flights without pausing or falling.

---

### Family 4 — Agile Momentum Transitions & Immortal Recovery
- [ ] **4.1 Explosive Launch & Emergency Braking (`Sprint -> Stop`):** From full speed `v`, decelerate to a calm Ready stance (`v ≈ 0, ω ≈ 0`) within minimum stopping distance $\Delta x_{\text{stop}} / L$.
- [ ] **4.2 Sharp Pass-Through Cuts (`A -> pass M at speed -> B`):** Hit waypoint `M` above minimum speed $v_{\min}$ and redirect `90°` (sharp cut) or `180°` ( shuttle-run hairpin reversal) toward `B`.
- [ ] **4.3 Cross-Posture & Parkour Transitions (`Skill A -> Skill B`):** Smooth transitions across attitude basins (e.g. `Sprint -> Dive/Roll -> Sprint`, `Stand <-> Handstand`, `Crawl <-> Sprint`).
- [ ] **4.4 Immortal Perturbation & Fall Recovery (`Any Reachable State -> Ready`):** Return from arbitrary falls, mid-gait trips, and `0.5+ v_0` external impulse tackles back into the SCC's Ready hub(s).

---

### Family 5 — Distal Impulse, Striking & Object Interaction
- [ ] **5.1 Peak Surface Strike Velocity (`max_{g,t} v_g(t) · d` + Return to Ready):** Maximize peak directional speed or kinetic momentum of *any* body geom through a target point/direction while preserving or recovering balance (discovers kicks, punches, whip-tail strikes, ramming, etc., with zero limb names).
- [ ] **5.2 Dynamic Interception / Evasion (Future Stage 3):** Chase moving targets, dodge incoming projectiles/obstacles, and traverse 3D terrain (stairs, gaps, slopes) by composing Families `1–5`.
