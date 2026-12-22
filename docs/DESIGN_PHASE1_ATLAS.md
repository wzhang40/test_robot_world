# Phase-I System Design: Universal GPU Directed Funnel-HNSW Capabilities Atlas & "Fun" Trajectory Composer

## 1. Scope & Guiding Principles

**Goal of Phase I:** Given *any* articulated physical body and world (`MjSpec` / `BlindRobotEnv`: `humanoid_open`, `humanoid` with 4 toys & walls, `snake`, `rover`, or new bodies) and a realistic noise profile $(\sigma_{\text{motor}}, \sigma_{\text{sensor}})$, compute **as fast as possible on a single laptop GPU** (`RTX 4070`, `MJWarp` CUDA):
1. **Program 1 (`atlas_builder.py`):** An executable, multi-resolution **Directed Funnel-HNSW State-Space Map** $\mathcal{G}^*$ representing everything the body can reliably reach, actively stabilize (tipping points & limit cycles), and dynamically visit-and-recover-from (acrobatic excursions).
2. **Program 2 (`compose_trajectories.py`):** A fast (<50 ms) **Graph Trajectory & "Fun" Routine Composer** that queries $\mathcal{G}^*$ for shortest reliable transits, maximum-empowerment stances, or high-virtuosity acrobatic/dance/manipulation routines — and executes them closed-loop under real noise in `watch.py`.

### Non-Negotiable Generality & Fairness Constraints
- **Zero body- or world-specific heuristics:** No privileged `(x, y, z)` GPS, no hardcoded `"head_z"`, no `"upright"` reward, and no sensor-wire modality labels (`modality_slices=None`).
- **Cheat on search budget, never on run-time execution:** `atlas_builder.py` may clone and branch `2,048` parallel `MJWarp` simulator snapshots `(qpos, qvel, smoothed_act)` during map construction, **but** every node stabilizer and edge controller stored in $\mathcal{G}^*$ executes closed-loop using *only* the robot's noisy egocentric sensor stream $o_t$ and actual actuator limits.
- **Built-in noise robustness:** Every edge and funnel node in $\mathcal{G}^*$ must pass empirical parallel verification under real motor noise $\sigma_{\text{motor}}$, sensor noise $\sigma_{\text{sensor}}$, and initial capture-basin jitter $\sigma_{\text{init}}$.

---

## 2. System Architecture (Three Modular Files)

```mermaid
flowchart TD
    subgraph ENV["1. universal_gpu_env.py (UniversalMjWarpEnv)"]
        E1["Auto-wrap any BlindRobotEnv / MjSpec on CUDA (N = 2,048 worlds)"]
        E2["Full-body tactile skin + IMU + proprioception (exact CPU watch.py parity)"]
        E3["Batched snapshot branching + configurable motor & sensor noise"]
    end

    subgraph P1["2. atlas_builder.py (Program 1: Directed Funnel-HNSW Builder)"]
        A1["Stage A: Parallel Frontier & Hub Burst Expansion (sparse causal + CPG + CEM)"]
        A2["Stage B: Noisy Funnel-Dwell Test (Hubs/Limit Cycles) & Hub-Returnability Test (Acrobatics)"]
        A3["Stage C: Closed-Loop Goal Policy Distillation + All-Pairs Shortcut Verification"]
        A4["Stage D: Macro-Empowerment Ranking & Recursive tau_l HNSW Layer Promotion"]
        A1 --> A2 --> A3 --> A4 --> A1
    end

    subgraph P2["3. compose_trajectories.py (Program 2: Query & 'Fun' Composer)"]
        C1["Shortest Reliable Routing (Layer L -> ... -> Layer 0)"]
        C2["Max-Control Hub Seeking & Active Balance"]
        C3["Prize-Collecting High-Virtuosity ('Fun') Choreography Walk"]
        C4["Optional GPU Momentum-Stitching ('Coarticulation') -> Feeds New Landmarks Back to Atlas"]
    end

    ENV --> P1
    P1 -->|"Saves standalone atlas.pt"| P2
    C4 -.->|"New momentum-unlocked edges"| P1
```

---

## 3. Detailed Specification of Each Module

### Module 1: `universal_gpu_env.py` (`UniversalMjWarpEnv`)
Replaces the humanoid-only `gpu_env.py` with a **100% generic GPU wrapper** around `BlindRobotEnv`:
- Instantiates `BlindRobotEnv(robot=...)` once on CPU to reuse `inject_full_body_sensors(spec)` (auto-injected per-link tactile skin + root 6-axis IMU + actuator limits).
- Uploads `model` and `N = 2,048` parallel worlds to CUDA via `mujoco_warp.put_model` / `put_data` (verified finite and compatible across `humanoid_open`, `humanoid` 4-toy room, `snake`, and `rover`).
- Computes the **exact** $D_o$-dimensional blind egocentric vector `[vestibular, tactile_gate, tactile_load, proprio, smoothed_action]` entirely in PyTorch CUDA tensors (matching `BlindRobotEnv._read_modalities_clean()` to float32 precision so `atlas.pt` runs directly in CPU `watch.py`).
- **Snapshot branching without coordinate corruption:** `branch_from_snapshots(world_ids, snap_qpos, snap_qvel, snap_act, q_jitter=0.015)` restores exact full physics (preserving relative external toy positions and walls in multi-object rooms!) plus small initial perturbation to enforce finite-volume funnel capture.

---

### Module 2: `atlas_builder.py` (Directed Funnel-HNSW Data Structures & Algorithm)

#### A. Egocentric Belief & Quasimetric Quotient Space
- **Wire-Label-Free Belief Encoder:** `z_t = E_\theta(z_{t-1}, \text{symlog}(\tilde{o}_t), a_{t-1}) \in \mathbb{R}^{256}$ (`ChannelSlotEncoder` + `GRU` + `LayerNorm`).
  - Because $o_t$ is 100% egocentric, states on an open floor differing only by planar translation `(x, y)` or global yaw map automatically to the **same** $z_t$ (quotienting out redundant coordinates), while distinct velocities, angular momenta, postures, and relative external toy contacts map to **distinct** $z_t$.
- **Asymmetric Quasimetric Distance:** Metric Residual Network $d_{\text{quasi}}(z_A \to z_B) \ge 0$ trained online on all `2,048`-world parallel rollouts to estimate minimum closed-loop control steps, with symmetrized mutual distance:
  $$d_{\text{sym}}(z_A, z_B) = \max\!\big(d_{\text{quasi}}(z_A \to z_B), \, d_{\text{quasi}}(z_B \to z_A)\big)$$

#### B. Two Node Types in Layer 0 ($\mathcal{V}_0 = \mathcal{V}_{\text{funnel}} \cup \mathcal{V}_{\text{dyn}}$)
1. **Stabilizable Funnel Nodes ($u \in \mathcal{V}_{\text{funnel}}$):**
   - A finite capture neighborhood $\mathcal{B}_u = \{z : d_{\text{sym}}(z, z_u) \le r_0\}$ (default $r_0 = 3.0$ control steps) around either:
     - a **static/quasi-static tipping point or posture** (`Stand`, `Kneel`, `Quadruped`, `1-Hand Freeze`, `Poised-Near-Lever`), OR
     - a **feedback-stabilized periodic limit cycle** (`Running`, `3D Slithering`, `Spin Orbit`), represented by a compact orbital set $\{z_u^{(1)}, \dots, z_u^{(m)}\}$ where closed-loop control keeps $\min_k d_{\text{sym}}(z_t, z_u^{(k)}) \le r_0$.
   - **Admission test (`Stage B`):** Across $K_{\text{verify}} = 32$ noisy parallel GPU rollouts initialized with jitter inside $\mathcal{B}_u$, the closed-loop stabilizer $\pi_\phi(a_t \mid z_t, z_u)$ maintains $z_t \in \mathcal{B}_u$ for $H_{\text{dwell}} = 25$ steps (`1.0 s`) with survival probability $p_{\text{stay}}(u) \ge 0.75$.
2. **Dynamic Excursion Landmarks ($d \in \mathcal{V}_{\text{dyn}}$):**
   - Extreme transient states ($d_{\text{sym}}(d, \mathcal{V}_0) > 1.5\,r_0$) where $p_{\text{stay}}(d) < 0.75$ (e.g., `0G` inverted backflip apex, high-velocity kick whip, mid-air leap).
   - **Returnability admission test (`Stage B`):** Admitted to $\mathcal{G}^*$ **iff** $32$ noisy GPU recovery rollouts from $d$ targeting nearby hubs land cleanly inside some stabilized funnel $\mathcal{B}_v$ ($v \in \mathcal{V}_{\text{funnel}}$) with $p_{\text{recover}}(d \to v) \ge 0.75$. Stored as a **composite excursion edge** $e = (u_{\text{launch}} \xrightarrow{d} v_{\text{land}})$ indexed by landmark $d$ so shortest-path `u -> u (0 s)` never prunes it, while unrecoverable crashes are discarded.

#### C. Directed Noisy Edges & Universal Virtuosity Score
Every Layer-0 edge $e = (u \to v)$ is verified across $K_{\text{verify}} = 32$ noisy closed-loop rollouts **and** $32$ random/open-loop baseline rollouts from $\mathcal{B}_u$, recording:
- $p_\pi(e) \in [0, 1]$: closed-loop noisy arrival probability into $\mathcal{B}_v$ within horizon $H_{\max}$.
- $p_{\text{rand}}(e) \in [0, 1]$: passive/random arrival probability into $\mathcal{B}_v$ from $\mathcal{B}_u$.
- $T_{\text{eff}}(e) = \bar{T}(e) / \max(p_\pi(e), 0.05)$: expected noisy control time.
- **Control Virtuosity (nats):**
  $$\text{Virtuosity}(e) = \log \frac{p_\pi(e)}{p_{\text{rand}}(e) + 10^{-3}}$$

#### D. Noise-Robust Macro-Empowerment & Recursive HNSW Hub Promotion
- **Node Macro-Empowerment $\mathcal{E}(u)$ (`u in V_funnel`):** Measures the breadth and causal depth of distinct families reliably reachable from $u$ under noise:
  $$\mathcal{E}(u) = p_{\text{stay}}(u) \cdot \sum_{v \in \mathcal{N}_{\text{out}}(u),\, p_\pi(u\to v) \ge 0.75} p_\pi(u \to v) \cdot \log\!\Big(1 + \min_{s \in \mathcal{S}_{\text{sink}}} d_{\text{quasi}}(s \to v)\Big)$$
  where $\mathcal{S}_{\text{sink}}$ are passive low-energy sinks (nodes with maximum incoming passive drift $p_{\text{rand}}(\cdot \to s)$). Look at what this scores highest automatically: **feedback-stabilizable tipping points (`p_stay` high) with many reliable outgoing options (`sum p_pi` high) to high-effort/upstream families (`d_quasi(sink -> v)` high)**!
- **Deterministic Empowerment-First HNSW Pyramid ($\ell = 1 \dots L$):**
  - Scales $\tau_\ell = r_0 \cdot 3^\ell$ (`~0.36 s`, `~1.1 s`, `~3.2 s`, `~9.7 s`).
  - At Layer $\ell$, sort Layer-$(\ell-1)$ hubs in **descending order of $\mathcal{E}(u)$** and greedily promote $u$ to Layer $\ell$ whenever $\min_{h \in \mathcal{V}_\ell} \max(T_{\text{eff}}(u, h), T_{\text{eff}}(h, u)) > \tau_\ell$.
  - Connect Layer-$\ell$ hubs with highway edges representing shortest verified paths $T_{\text{eff}}(h_a \to h_b) \le 2.5\,\tau_\ell$, and spawn Layer $\ell+1$ automatically only while $|\mathcal{V}_\ell| \ge 4$ and graph diameter exceeds $\tau_{\ell+1}$.

#### E. Fast GPU Iteration Budget (~10–20 Minutes per `(body, world)` on RTX 4070)
Each atlas iteration runs `2,048` parallel `MJWarp` worlds (~`40,000` physics steps/sec):
1. **Frontier & Hub Burst (`32` steps x `2,048` worlds = `65k` steps, `~1.6 s`):** Branch from `64` UCB-selected parents (balancing under-probed frontier nodes and high-$\mathcal{E}$ hubs) using 4 action families: closed-loop policy extrapolations, sparse `LogUniform(1, A)` causal probes, multi-frequency sinusoidal CPG waves (limit cycles), and 3-knot countermovement impulses (acrobatic launches).
2. **Noisy Funnel & Returnability Verification (`30` steps x `2,048` worlds, `~1.5 s`):** Batch-verify up to `32` candidate funnels + `32` candidate ballistic recoveries under $(\sigma_{\text{motor}}, \sigma_{\text{sensor}})$.
3. **Closed-Loop Controller Update & Shortcut Verification (`30` steps x `2,048` worlds, `~2.0 s`):** Train $(E_\theta, d_{\text{quasi}}, \pi_\phi)$ on GPU replay buffer of successful transitions, then verify `32` candidate 1-hop shortcuts $(u \to w)$ alongside `32` random-actuation baselines $p_{\text{rand}}$.
4. **HNSW Pyramid Rebuild (`< 20 ms`):** Update $\mathcal{E}(u)$, promote Layers `1..L`, and run exact Dijkstra/Floyd-Warshall on highway layers.
- *Throughput:* `~12` full iterations per minute $\implies$ **`120–200` waves (`~25–40M` targeted branching steps) in 10–15 minutes of laptop time**!

---

### Module 3: `compose_trajectories.py` (Program 2 — Separate Trajectory & "Fun" Query Engine)

Operates directly on a saved `atlas.pt` (`\mathcal{G}^*` + closed-loop policy $\pi_\phi$) in `< 50 ms`:

1. **Hierarchical Shortest Reliable Transit (`--mode transit --goal <node_id>`):**
   - Routes top-down (`Layer L -> ... -> Layer 0`) minimizing expected noisy time $\sum T_{\text{eff}}(e)$, executing each hop closed-loop until $z_t \in \mathcal{B}_{\text{waypoint}}$.
2. **Maximum-Control Sentry (`--mode max-control`):**
   - Routes from any starting posture (e.g. supine) to $u^* = \arg\max_{u \in \mathcal{V}_{\text{funnel}}} \mathcal{E}(u)$ and runs $\pi_\phi(a_t \mid z_t, z_{u^*})$ continuously — actively recovering back to the tipping point whenever pushed by the user in `watch.py`!
3. **"Fun" / High-Virtuosity Routine Composer (`--mode fun --steps 6`):**
   - Runs prize-collecting beam search (`beam_width = 64`) over $\mathcal{G}^*$ (including dynamic excursion edges $u \xrightarrow{d} v$ and limit-cycle orbits) to maximize:
     $$\mathcal{J}_{\text{fun}}(\tau) = \sum_{k=1}^K \Big( \text{Virtuosity}(e_k) + 0.35 \, \min_{j < k} d_{\text{sym}}(v_k, v_j) + 0.25 \, \mathbf{1}_{e_k \in \mathcal{E}_{\text{dyn}}} \, d_{\text{quasi}}(\mathcal{S}_{\text{sink}} \to d_k) - 0.20 \, \text{JunctionMismatch}(e_{k-1}, e_k) \Big)$$
     subject to cumulative noisy reliability $\prod_{k=1}^K p_\pi(e_k) \ge P_{\min}$ (default `0.70` over a 6-skill routine) and ending in a top-quartile empowerment hub $\mathcal{E}(v_K)$.
4. **Optional Momentum-Stitching Feedback (`--coarticulate`):**
   - Sweeps the handoff switching radius and funnel settle steps across closed-loop noisy rollouts using pure egocentric hop completion, basin hold rate, and execution efficiency (`0` privileged coordinates) so the robot balances momentum flow against intermediate funnel damping.

---

## 4. Implementation Refinements & Empirical 4-Morphology Benchmarks

### A. Four Key Algorithmic Discoveries During Implementation
1. **Wire-Label-Free Von Holst Efference Subtraction (`AtlasBrain.update_exafference_weights`):**
   - Without modality labels, raw egocentric sensor distance is dominated by self-commanded joint servo echoes (`smoothed_action`, actuator torque, free-air limb angles), filling early atlases with supine limb poses (`median top_z = 0.083 m`).
   - Predicting `obs_sym` online via ridge regression from motor history `[1, a_t, a_{t-1}, a_t - a_{t-1}, a_mean_8]` and weighting each channel $i$ by $(1 - R_i^2)^{1.75}$ automatically downweights motor-echo wires (`smoothed_action ~ 0.05`, `proprio ~ 0.45`) and amplifies genuine world/gravity/contact exafference (`vestibular ~ 1.49`, `tactile ~ 1.77`) while remaining **100% invariant to arbitrary wire permutations**.
2. **Active-Equilibrium Action Search (`Stage B1`) Before Noisy Dwell Verification (`Stage B2`):**
   - Elevated postures reached mid-climb carry dynamic launch commands that overshoot if held constant. Searching `32` parallel static candidate commands around the arrival action for `14` steps (`0.56 s`) before running independent `32`-world noisy dwell verification (`24` steps = `0.96 s`, $p_{\text{stay}} \ge 0.65$) stabilizes elevated sparse-contact postures (`0.35–0.40 m`) at `92–100%` survival.
3. **Direct GPU Monte-Carlo Macro-Empowerment & Scale-Free 5-Layer HNSW Spacing (`Stage D`):**
   - Probing `16` deterministic options x `18` steps on GPU (`option 0` = active hold, `option 1` = passive neutral relaxation measuring potential drift $D_{\text{pot}}(u)$, `options 2..15` = diverse probes measuring pairwise exafferent future spread) takes `~25 ms/wave` and ranks active tipping points above passive floor sinks without coordinates.
   - Spacing HNSW thresholds geometrically between the 22nd-percentile nearest-neighbor distance $d_{\text{min}}$ and $0.86\,d_{\text{max}}$ consistently produces clean **5-layer HNSW highway pyramids** across all 4 morphologies.
4. **Dual Warp CUDA Graph Capture (`mjw.step` + `mjw.forward`):**
   - Capturing both the `frame_skip` substep loop and `mjw.forward` snapshot-branching pass as static CUDA Graphs in [universal_gpu_env.py](../universal_gpu_env.py) eliminates `80 MB` per-call convex EPA buffer churn on 8 GB laptop GPUs, delivering `76k–261k` raw RL steps/s (`36k–62k` end-to-end verified atlas steps/s).

### B. Quantitative Results Across All Four `(Body, World)` Testbeds (`RTX 4070 Laptop GPU`, `N = 1,024`, `noise = (0.03, 0.02)`)

| `--robot` | Build Time (`GPU Steps`) | Stabilized Funnels / Dynamic Landmarks | Verified Noisy Edges | 5-Layer HNSW Pyramid (`L0..L4`) | Graph Reachable from Birth `#0` | Continuous Forward Noisy Execution (`0` State-Teleports) |
| :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| `humanoid_open` | `197.4 s` (`7.56M`) | `324` funnels / `20` dynamic (`1,119` regimes, `maxZ = 0.403 m`) | `668` | `[324, 269, 111, 11, 3]` | `296 / 324` (`91.4%`) | **Max-Control (`Hub #87`):** `2/2` hops, **`100%` basin hold** (`0.153 m`, `7` contacts)<br>**Fun (`6` hops):** **`5/6` hops**, `peak_z = 0.195 m`, `xy = 0.23 m`, `4` airborne ticks |
| `humanoid` *(4-toy room)* | `258.6 s` (`6.42M`) | `316` funnels / `21` dynamic (`937` regimes, `maxZ = 0.381 m`, `maxObj = 1.28 m`) | `589` | `[316, 210, 63, 13, 4]` | `299 / 316` (`94.6%`) | **Max-Control (`Hub #168`):** inverted shoulder-kip (`peak_z = 0.304 m`) kicking ball & toppling pillar -> **`100%` basin hold**<br>**Fun (`6` hops):** **`4/6` hops**, **`80%` hold**, `xy = 0.50 m` onto spring-lever |
| `snake` *(8-DOF 3D)* | `112.1 s` (`6.96M`) | `232` funnels / `97` dynamic (`750` regimes, `maxZ = 0.231 m`) | `380` | `[232, 172, 74, 16, 3]` | `174 / 232` (`75.0%`) | **Max-Control (`Hub #123`):** **`0.194 m` vertical head-rear** (`>4x` radius), **`100%` basin hold**<br>**Fun (`6` hops):** **`6/6` hops (`100%`)**, **`100%` hold**, `xy = 0.28 m`, `32` sidewinding airborne ticks |
| `rover` *(4-toy room)* | `191.9 s` (`6.84M`) | `93` funnels / `207` dynamic (`19` regimes) | `421` | `[93, 63, 47, 13, 2]` | `93 / 93` (`100.0%`) | **Fun (`6` hops):** drives `xy = 0.73 m` across room and pushes front blade into hinged spring-lever (`2/6` strict wheel-phase hits) |

![Phase-I 4-Morphology Directed Funnel-HNSW Growth Curves](figures/phase1_atlas_curves.png)

![Phase-I Continuous Noisy Execution of Max-Control Tipping-Point Hubs (Zero State-Teleports)](figures/phase1_max_control_hubs.png)

![Phase-I Continuous Noisy Execution of High-Virtuosity ("Fun") Routines (Zero State-Teleports)](figures/phase1_fun_routines.png)

### C. Remaining Frontiers Isolated by Phase I
1. **Spline-Backed vs. Policy-Only Multi-Hop Chains:** Short (2–6 hop) spline-backed chains execute closed-loop from birth at `67–100%` hop completion, whereas 10–12 hop chains relying on `knots=None` policy-only shortcuts (`transit_actor`) still accumulate drift before reaching the `0.40 m` upper leaves of the humanoid graph (and full `>0.85 m` bipedal standing requires deeper multi-second climbing horizons beyond `65–80` waves). Distilling spline knots onto every verified shortcut edge will close this gap.
2. **Unbounded Cyclic Joint Phase (`rover` wheel `sin q, cos q`):** Two identical room states with different wheel rotation angles mod $2\pi$ appear distinct in raw wheel `sin/cos` channels until multi-second efference subtraction fully quotients out unbounded cyclic wheel phase.
3. **Virtuosity Saturation (`6.91 nats`):** Because uniform random splines in 8–16D rarely hit narrow target funnels ($p_{\text{rand}} = 0/32$), $\log(p_\pi / (p_{\text{rand}} + 10^{-3}))$ saturates at `6.91 nats` across many skilled edges, making exafferent jump + passive-sink escape + downstream excursion potential $\Phi(w)$ essential complements in [compose_trajectories.py](../compose_trajectories.py).

---

## 5. Phase I-B Upgrade (`ams_atlas.py`): Kinodynamic `PRM` Error-Ball Percolation & Commute `k`-Medoids

To remove origin-expansion bias and unify fixed points (`v ≈ 0`) with periodic gaits and momentum bridges (`v != 0`) inside a **single static Markovian graph**, [ams_atlas.py](../ams_atlas.py) (`--mode kinodynamic_prm`) implements:

1. **Unified Layer-0 Error Balls (`Stationary Funnels` $\cup$ `Moving Momentum Balls`):**
   - Stationary saddles/funnels ($p_{\text{stay}} \ge 0.62$) are stabilized directly from global non-penetrating seeds via parallel closed-loop reflex CEM (`cat_righting_contraction_and_verify`) and scored by 2-phase **Humpty-Dumpty Causal Irreversibility**.
   - Coherent moving balls ($\dot{q} \neq 0$, `tube_coherence >= 0.80`) are harvested from `8`-step dissipative manifold-collapse rollouts and indexed by **2-tick Takens delay coordinates** $(o_{t-2}, o_t)$ plus `6`-step forward momentum flow $o_{\text{flow}}$.
2. **GPU-Batched `k`-NN Directed Steering (`16 x 64 = 1,024` worlds) & Anti-Spoofing Tube Verification:**
   - Candidate neighbors are ranked by forward-flow kinodynamic distance $d_{\text{kino}}(u \to v) = \min(d(o_{\text{flow}}(u), o_v),\, 0.7\,d(o_{\text{flow}}(u), o_v) + 0.3\,d(o_u, o_v))$ across frontier-cut, local `k`-NN, and SCC return/cycle-closure quotas.
   - Stationary targets require **sustained 6-tick (`0.24 s`) closed-loop reflex capture**, and moving targets require **3-point causal-plus-flow tube matching** $(o_{t-2}, o_t, o_{t+4})$, eliminating 1-tick Einstein-Equivalence accelerometer spoofing.
3. **Mass-Conserving PAM Round-Trip Commute `k`-Medoids & Post-Hoc Cycle Queries:**
   - Recursive coarsening partitions the static ball graph by round-trip commute time $D(u \to v) + D(v \to u)$ while conserving Layer-0 cluster mass across layers, and queries closed directed cycles $u \to \dots \to v \to \dots \to u$ directly from APSP (`0` cycle-specific build code).
4. **3-Arm Soft Exploration–Exploitation Seed Ensemble (`sample_adaptive_seed_ensemble`):**
   - Automatically balances **Arm 1 (`w_global >= 0.25`)** isotropic $S^3$ global + tunneling exploration, **Arm 2 (`w_gap`)** Boltzmann/UCB geodesic `Beta(2, 2)` + $SO(3)$ SLERP interpolation across disconnected component cuts with **canonical SCC diode decay** $1 / \sqrt{1 + n_{\text{pair}} + 0.35\, n_{\text{comp}}}$, and **Arm 3 (`w_front = 0.25`)** near-miss rollout frontier particles, pre-screened at `t = 1` (`0.04 s`) before gravity collapses unstable saddles and filtered by a scale-free median-leverage threshold (`low_cut = min(2.2, max(0.35, 0.55 * med_lev))`).
   - Across matched GPU budgets (`snake` `8` rnds, `rover` `8` rnds, `humanoid_open` `18` rnds), adaptive seeding lifts `snake` Giant `WCC` `66.3% -> 78.0%` (`10/10`-hop noisy 2-lap cycles), multiplies `rover` verified edges **`4.64x` (`50 -> 232`)** and `Origin-Reach` **`4x` (`3.5% -> 14.1%`)** while automatically backing off the flat-floor roof diode, and triggers a **Round-14 Percolation Avalanche on `38D` `humanoid_open` (`WCC: 36% -> 65% -> 74.2%`, `368` verified edges)** with `7/7`-hop `100%`-hold closed-loop climbs to `z = 0.466 m`, `14/14`-hop `0.46 m` 2-lap cycles, and gap-seeded `0.55–0.744 m` 2-foot squats.

![Uniform vs. Soft Adaptive Exploration-Exploitation PRM Percolation Across 3 Morphologies](figures/kprm_adaptive_vs_uniform.png)

![Kinodynamic PRM Percolation Curves Across Snake, Rover, and 38D Humanoid](figures/kprm_percolation_curves.png)

---

## 6. 8-Hour Multi-Morphology Deep Exploration & Playable Hierarchy Suite (`run_8h_campaign.py` + `visualize_hierarchy_and_playable.py`)

For multi-hour deep exploration (`V = 600–1,500+` balls, `|E| = 3,300–7,500+` verified edges), [ams_atlas.py](../ams_atlas.py) and [visualize_hierarchy_and_playable.py](../visualize_hierarchy_and_playable.py) add:
- **Scale-Free Adaptive Mesh Refinement (`AMR`) + `+22%` Summit Reserve + Auto-Widened `k`-NN (`k: 14 -> 56`):** Maintains coarse sink compression on low-leverage floor basins while refining stepping-stone spacing inside high-leverage narrow passages and widening `k`-NN steering horizons (`up to 52 steps = 2.08 s`, `8` knots) on unbridged Recursive-Concept cuts.
- **6–7 Layer Recursive Commute `k`-Medoids Tree & Universal Top-10 State Importance:** Builds a full parent-child tree across all abstraction layers (`1437 -> 599 -> 250 -> 105 -> 44 -> 19 -> 10`) and ranks the **Top-10 Most Important States** by `Stability * sqrt((1 + InFunnel)*(1 + OutCone)) * (1 + ActiveLeverage) * log(2 + FamilySize)` alongside their verified directed macro-transition matrix.
- **Three Playable Modalities (`0` Teleports):**
  1. Interactive 3D MuJoCo live reflex/routing & poking (`watch.py --checkpoint <dir>/contraction_atlas.pt --concept <0..9>` or `--explore`),
  2. Recorded 3D MuJoCo trajectory bundle playback (`watch.py --playable <dir>/playable_trajectories.npz`),
  3. Self-contained H.264 `.mp4` videos (`<dir>/videos/*.mp4`) and interactive browser explorer (`atlas_8h_campaign/atlas_explorer.html`).

![8-Hour Campaign Top-10 Most Important States and Directed Transitions Across All Four Morphologies](figures/campaign_8h_top10_all_robots.png)

![8-Hour Campaign Learned 6-to-7-Layer Recursive Hierarchies and Ergodic Phase-Transition Curves](figures/campaign_8h_hierarchies_and_percolation.png)
