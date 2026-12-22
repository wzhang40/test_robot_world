# Research Journey & Scientific Lessons Learned

This document records the core problem formulation, theoretical breakthroughs, failed hypotheses, and empirical benchmarks from our autonomous embodied discovery experiments so the project can be resumed seamlessly on any machine or platform.

---

## 1. North-Star Goal & Two-Phase Scientific Decomposition

### Ultimate Goal
Discover a **natural, elegant, morphology- and world-agnostic algorithm** by which an embodied agent — given only unlabeled egocentric sensors and motor channels, zero external task rewards, and realistic noise/self-preservation bounds — maps and masters what its body can do in its world.

### The Two-Phase Decomposition
Trying to invent the *right mathematical representation of physical capabilities* while simultaneously constrained to *single-life sample-efficient online learning (~20 steps/sec)* confounds **"wrong objective/map structure"** with **"insufficient samples or world-model blur"**. We therefore split the research cleanly into two decoupled phases:

1. **Phase I — Universal Capabilities Atlas ("What can this body possibly do in this world?"):**
   - Given a `(body, world)` simulator on GPU (`MJWarp`) and a realistic noise level $\sigma$, use parallel GPU rollouts and snapshot branching to construct as fast as possible on a laptop the **ground-truth executable state-space map** (**Directed Funnel-HNSW**) plus a separate **Trajectory & "Fun" Routine Composer**.
   - **Fairness rule:** Phase I may cheat freely on *search compute and simulator state branching*, **never** on *run-time observability or actuation* — every node stabilizer and edge controller in the resulting map must execute closed-loop using only the robot's actual sensors $o_t$ and torque limits under noise $\sigma$.
2. **Phase II — Lifetime Sensorimotor Discovery ("How can an embodied learner approach that map?"):**
   - Using Phase I's atlas $\mathcal{G}^*$ as a quantitative ground-truth yardstick, measure how closely (and in how few real-world steps) a single zero-reset blind lifetime learner (`immortal_shout.py`) can discover $\mathcal{G}^*$'s families, tipping-point hubs, and transitions.

---

## 2. Chronological Summary of All 7 Generations Tested

| Gen | Script | Core Mechanism | Body / World Tested | Key Quantitative Outcome & Lesson Learned |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `train.py` | PPO + Plan2Explore (5-MLP ensemble disagreement) & RND; pain-only external penalty | 3-DOF `rover` (4 toys), 16-DOF `humanoid_open` | Worked on 3-DOF `rover` (`400k` steps); failed to lift 16-DOF supine humanoid because local 1-step prediction variance is easily satisfied by random floor twitching. |
| **2** | `metra.py` | SAC + METRA Wasserstein skill discovery (`skill_dim=4..12`) | `humanoid_open` (`400k–500k` steps) | Learned static lying-down "photo poses" and clumsy accidental rolls. Fixed skill codebooks lack open-ended growth and hierarchical composition. |
| **3** | `dreamer_bald.py` | `16x16` discrete latent RSSM + $K=8$ BALD 50/50 hypothesis splitting + skill archive | `humanoid_open` (`100k` steps) | Verified imagination-based hypothesis splitting, but flat `15`-step rollouts could not bridge multi-second posture transitions. |
| **4** | `empowerment_dp.py` | GPU `MJWarp` (`1,024` parallel CUDA humanoids) + 1-step raw-sensor empowerment + DP option value + frontier archive | `humanoid_open` (`2M+` GPU steps in ~1 min) | Converged cleanly to a **supine hip-bridge**! **Crucial lesson:** over a `0.04 s` (1-step) horizon in raw `obs` space, lifting hips so all 4 limbs wiggle freely maximizes raw-wire variance. Proved that (a) empowerment *must* be measured over abstract macro-families rather than raw wires, and (b) millions of fast GPU steps expose objective flaws immediately rather than hiding them. |
| **5** | `open_ended_mpc.py` | 100% blind egocentric sensors (IMU + auto-injected 19-link tactile skin + proprioception), `symlog` + `bfloat16` GPU-MPC, sparse `LogUniform(1, A)` causal probes, Floyd-Warshall skill graph | `humanoid_open` (`160k` clean; `2,000,000` steps with `noise=0.03, pain=6.0`) | Discovered `27` floor skills early, then plateaued (`<= 0.27 m` height) from `200k -> 2M`. **Four root causes diagnosed:** (1) normalized sensor cosine distance (`~1.43 ≈ sqrt(2)`) treats `0.1 s` velocity sign flips as orthogonal; (2) `400`-step resets erased multi-minute posture progressions; (3) replay buffer wasn't saved across `--resume`; (4) noise + pain before dynamics mastery suppressed bold posture transitions. |
| **6** | `immortal_shout.py` (`v4`, `v5`) | **Single immortal body (`0` resets)** + VM physics hibernation (`mjSTATE_FULLPHYSICS`), cross-channel slot attention, recursive shout levels (`L0..L4`), precursor flashbacks, **Metric Residual Network (`MRN`) quasimetric control time** $d_{\text{quasi}}(A \to B)$, 100% imagination-trained closed-loop actor, `InfoValueCritic` | `humanoid_open` (`285,000` continuous steps), `rover` | Breakthrough past the floor barrier: `1,307` physical regimes, `5` grown recursive levels, `0.21x` 6-step WM error, **full straight-arm hands-and-knees crawling** (`pelvis_z = 0.450 m, head_z = 0.571 m`), and `31.9 m` travel per `80 s`. **Lesson from `v5`:** online short-streak weight cloning of ensemble heads caused local-regime catastrophic forgetting (`Level 4` reset `61` times). |
| **7** | `immortal_shout.py` (`v6`) | **100% wire-label-free & permutation-invariant** (`mean + top-k` pooling, `modality_slices=None`), per-level chronological `EventRingBuffer`s, event-latched subgoal commitment, self-calibration gate $\alpha_{\text{cal}} = \text{clamp}(1 - \text{os6\_ratio})$, and **Quasimetric Frontier Distance** $D_{\text{cov}}(\hat{z}) = \min_{c \in \mathcal{C}} d_{\text{quasi}}(c, \hat{z})$ | `humanoid_open` (`282k`), `flat_shout` ablation (`50k`), `humanoid` + 4 toys (`100k`), 8-DOF limbless `snake` (`60k`), `rover` + 4 toys normal & **shuffled wires** (`50k` + `50k`) | **`8.64x` posture-voxel sample-efficiency speedup** vs. flat-shout ablation at `50k` (`5,779` vs `669`, identical `seed=42`); **`< 1%` delta under 100% shuffled sensor & motor wires** (`1,485` vs `1,497` configs; `897` vs `890` toy states); `0.86 m` vertical rearing & `0.80 m/s` 3D slithering on limbless `snake`; `1,840` multi-object states on blind 4-toy `humanoid`; `1,359` physical regimes & `0.587 m` peak (`5.36 s` sustained `>0.45 m` crawl) on `humanoid_open`. |
| **8 (Phase I-A)** | `universal_gpu_env.py` + `atlas_builder.py` + `compose_trajectories.py` | **Fast GPU Ground-Truth Capabilities Atlas (`1,024` parallel CUDA `MJWarp` worlds, dual CUDA Graphs)** + **Von Holst Efference-Subtracted Exafferent Metric** + **Active-Equilibrium Funnel Search** + **Direct GPU Monte-Carlo Macro-Empowerment** + **5-Layer Scale-Free Directed Funnel-HNSW** + **Zero-Teleport Noisy Closed-Loop Composer** | `humanoid_open` (`80` waves, `197 s`), `humanoid` + 4 toys (`65` waves, `259 s`), `snake` (`65` waves, `112 s`), `rover` (`65` waves, `192 s`) | Built **5-layer HNSW atlases in `2–4 min` per morphology on a single laptop RTX 4070** (`93–324` stabilized funnels, `20–207` dynamic excursion landmarks, `380–668` verified noisy edges, `75–100%` reachability from birth `#0`). Verified **continuous forward noisy execution (`0` state-teleports)**: `6/6` fun hops & `0.194 m` head-rear (`100%` basin hold) on `snake`; `5/6` fun hops & `100%` `Hub #87` hold on `humanoid_open`; `0.304 m` inverted shoulder-kip toppling pillar & kicking ball (`100%` hold) on blind 4-toy `humanoid`; `0.73 m` room transit & spring-lever push on `rover`. |
| **9 (Phase I-B)** | `ams_atlas.py` (`--mode ams`, `global_hybrid`, `kinodynamic_prm`) | **Scale-Free Unified Static Markovian Error-Ball Graph (`Kinodynamic PRM` + `Markov State Model`)**: retains both stationary funnels (`v ≈ 0`) and moving momentum balls (`v != 0`) via **2-tick Takens delay coordinates `(o_{t-2}, o_t)`**, **Humpty-Dumpty Causal Irreversibility**, **sustained 6-tick funnel / 3-point tube anti-spoofing verification**, **GPU-batched `16x64` `k`-NN local steering percolation**, and **Mass-Conserving PAM Round-Trip Commute `k`-Medoids Hierarchy** | `snake` (`8` rnds, `91 s`), `rover` + 4 toys (`8` rnds, `147 s`), `humanoid_open` (`8` & `18` rnds, `138–285 s`) | Confirmed **continuum percolation across `<k> = 1.0`** (`WCC = 66%` on `22D` `snake`, `WCC = 57%` & `SCC = 29%` on `38D` `humanoid_open`), **emergent 2-lap locomotion cycles from pure static-graph queries** (`0` cycle-specific build code: `8/8` hops & `0.39 m` slither on `snake`; `9/9` hops & `0.20 m` crawl on `humanoid_open`), **closed-loop noisy graph climb from supine `#0` to `0.38–0.42 m` (`100%` hold)**, and Round-1 discovery of `1.04–1.05 m` Full Upright Standing (`p_stay = 88–100%`), while isolating **Einstein-Equivalence 1-tick IMU spoofing** and the **`0.425 m -> 1.04 m` narrow-passage bottleneck** at `V = 192` balls. |

![Six-Experiment v6 Campaign Coverage & Wire-Invariance Curves](figures/v6_campaign_curves.png)

![Four-Morphology & Multi-World Visual Discoveries (Humanoid Open, Blind Humanoid in 4-Toy Room, 8-DOF Limbless 3D Snake, Shuffled-Wire Rover)](figures/v6_campaign_filmstrip.png)

---

## 3. Core Theoretical Principles Distilled

### A. Four Minimal Physical Priors That Break No-Free-Lunch Without Body/World Assumptions
1. **Unordered Wire Equivariance:** Sensors $o_t \in \mathbb{R}^{D_o}$ and actuators $a_t \in [-1, 1]^{D_a}$ are treated as unordered token sets; `mean + top-k` surprise pooling detects sparse contact/IMU events without modality labels.
2. **Piecewise-Smooth Hybrid Dynamics:** Smooth regimes go silent (`shout = 0`); contact/slip/tipping boundaries emit sparse shouts that segment time into causal events across timescales.
3. **Sparse Causal Actuation (`LogUniform(1, D_a)`):** Moving 1 or a few actuators isolates local causal effects in $O(\log D_a)$ experiments.
4. **Asymmetric Quasimetric Reachability ($d_{\text{quasi}}(A \to B) \neq d_{\text{quasi}}(B \to A)$):** Minimum control time obeys the directed triangle inequality $d(A, C) \le d(A, B) + d(B, C)$, respecting gravity and irreversible actions while collapsing trivial floor-wiggling permutations into small balls.

### B. Dynamical State Space vs. Phase Space
- **Dynamical (Markov) state space** is the accurate general concept: it includes mechanical phase space $(q, \dot{q})$ (orientations, linear & angular velocities, freefall) **plus** actuator filter memory (`smoothed_action`), discrete world/object states, and (in multi-agent settings) other agents' internal states. Never reduce state space to static pose photographs $q$.

### C. Noise-Robust Control (Closed-Loop Empowerment) = Feedback-Stabilizable Tipping Points
$$\mathcal{E}_H(z) = \max_{p(\pi)} I(\Pi; Z_H \mid Z_0 = z) = H(Z_H \mid z) - H(Z_H \mid z, \Pi)$$
- **Deep floor sinks** have low noise sensitivity ($H(Z_H \mid z, \Pi) \approx 0$) but tiny outgoing reachability $H(Z_H \mid z)$.
- **Uncontrolled mid-air tumbles** have high entropy $H(Z_H \mid z)$ but zero control authority ($H(Z_H \mid z) \approx H(Z_H \mid z, \Pi) \implies \mathcal{E}_H \approx 0$).
- **Feedback-stabilizable saddles / tipping points** (e.g., an upright athletic stance retaining ground contact authority, or a manipulator poised over interactive mechanisms) sit on **watershed boundaries** nearest in *outgoing* control steps $d_{\text{quasi}}(z^* \to F_j)$ to many distinct state families (**out-hubs**, whereas the floor is an **in-hub sink**), while closed-loop feedback cancels perturbations to stay balanced on the ridge.

### D. Directed Funnel-HNSW & Where Acrobatics / Dance / "Fun" Live
- **Why HNSW fits:** High-dimensional continuous state spaces cannot be gridded ($k^{114}$), but inhabited states form a navigable multi-layer graph pyramid where upper-layer highway hubs are promoted **by high noise-robust macro-empowerment** rather than random coin flips.
- **Three physical adaptations over static vector HNSW:**
  1. **Capture Basins ("Funnels"), not 0-volume points:** Each hub node $B$ is a neighborhood $\mathcal{B}_B$ with a local closed-loop stabilizer $\pi_B$ (either around a **static/quasi-static tipping point** like a stance/handstand freeze, or around a **periodic limit cycle** like running or breakdance spins) that absorbs arrival noise before launching outgoing edges.
  2. **Directed empirically verified edges:** Edge $(A \to B)$ requires closed-loop arrival probability $p_\pi(A \to B) \ge p_{\min}$ under real sensor + motor noise.
  3. **Acrobatics & kicks as Hub-Recoverable Phase-Space Excursions (`Hub -> D_extreme -> Hub'`):** Moves like backflips and roundhouse kicks are indexed by the **extreme dynamical state landmark $D$** they visit (`0G` inverted spin, high-speed leg whip) *subject to reliable landing back inside a stabilized hub funnel* — preventing shortest-path `Stand -> Stand (0 s)` from pruning them while rejecting uncontrolled crashes.
- **Universal Information-Theoretic "Virtuosity / Fun" Metric:**
  $$\text{Virtuosity}(u \to v) = \log \frac{p_\pi(u \to v)}{p_{\text{rand}}(u \to v) + \epsilon}$$
  Passive flops onto the floor have $p_\pi \approx p_{\text{rand}} \implies \approx 0$ nats, whereas flips, freezes, kip-ups, and precision object strikes have $p_\pi \gg p_{\text{rand}}$ (`6–9+` nats of true closed-loop control leverage).

---

## 4. High-Dimensional Error-Ball Percolation (`Kinodynamic PRM` + `Commute k-Medoids`)

To test whether a static Markovian graph of finite-volume error balls can map global capabilities via random seeding + local expansion (**Random Geometric Graph / Kinodynamic `PRM` continuum percolation**) without any cycle-specific or body-specific machinery, we implemented `--mode kinodynamic_prm` in `ams_atlas.py` and benchmarked it identically across `snake` (`22D` phase space), `rover` (`19D` + 4 toys), and `humanoid_open` (`38D` phase space).

![Kinodynamic PRM Percolation Curves, Stepwise 38D Narrow-Passage Jumps, and Error-Ball Composition](figures/kprm_percolation_curves.png)

![Multi-Body Static-Graph Cycles, Closed-Loop Graph Climb, and Discovered Error-Ball Spectrum](figures/kprm_multibody_showcase.png)

### Five Empirical Lessons from High-Dimensional Ball-Graph Percolation

1. **Static Ball Graphs Unify Fixed Points (`1`-Cycles) and Periodic Gaits (`k`-Cycles) Without Cycle Detectors:**
   - Dropping the stationary-only node filter and admitting coherent **Moving Error Balls (`velocity != 0`)** alongside stationary funnel balls — disambiguated causally by **2-tick Takens delay coordinates** $(o_{t-2}, o_t)$ and forward momentum flow $o_{\text{flow}} = o_{t+6}$ — lets periodic locomotion emerge purely as closed directed cycles $A \to B \to \dots \to A$ in the static graph.
   - Executing discovered static cycles continuously under noise (`0` teleports, `0` braking ticks when coarticulating through moving balls, `3` reflex-settle ticks at stationary funnels) produced `8/8`-hop (`0.39 m`) 3D S-wave slithering on `snake` and `9/9`-hop (`0.20–0.33 m`) cyclic crawling on `humanoid_open`.
2. **Einstein-Equivalence 1-Tick Blind Sensor Spoofing (Crucial Physical Catch):**
   - By Einstein's Equivalence Principle, a blind accelerometer measures proper acceleration $\mathbf{f} = \mathbf{a}_{\text{kin}} - \mathbf{g}$. In `v2`, checking single-tick ball entry (`d(o_t, o_dst) <= r`) allowed a supine robot slamming its heels on the floor (`z = 0.145 m`) to briefly generate $+1g$ longitudinal jerk and foot contact for `0.04 s` — spoofing entry into Full Upright Standing (`z = 1.052 m`) with `p_skill = 1.0`!
   - Requiring **sustained 6-tick (`0.24 s`) closed-loop funnel capture** for stationary balls and **3-point causal-plus-flow tube verification** $(o_{t-2}, o_t, o_{t+4})$ for moving balls eliminated 1-tick spoofing completely (`100%` physical parity in `v3/v4`).
3. **Open-Loop Manifold Collapse Destroys Unstable Saddles ($\lambda_{\max} > 0$) Unless Paired with Closed-Loop Catch:**
   - Evolving random valid configurations under `0.48 s` (`12` steps) of open-loop smooth actions (`v1`) collapses trajectories onto the low-dimensional viable manifold for moving states, **but** gravity drops unstable upright saddles ($\Delta z = \frac{1}{2}g t^2 \approx 1.1\text{ m}$ over `0.48 s`) below `z = 0.55 m` before profiling. Applying closed-loop "Falling-Cat" reflex contraction directly to zero-velocity seeds (`1A`) while harvesting moving balls from short `8`-step rollouts (`1B`) immediately recovers `z = 1.04–1.05 m` Full Upright Standing (`88–100%` hold) in Round 1 (`25 s`).
4. **Mass-Conserving Multilevel Commute `k`-Medoids (`PAM`):**
   - Recursive coarsening on round-trip commute time $D(u \to v) + D(v \to u)$ must propagate conserved cluster mass $W_\ell(m) = \sum_{u \in C(m)} W_{\ell-1}(u)$ up each layer; otherwise singleton disconnected islands ($D_{\text{comm}} = \infty$) outvote a `100`-node strongly connected continent at upper layers.
5. **Honest Verdict on High-Dimensional Percolation (`22D` vs. `38D`):**
   - **What percolates fast (`2–5 min` on a laptop GPU):** As mean verified out-degree crosses $\langle k \rangle \approx 1.0$, local neighborhoods merge into a giant connected component (`WCC = 66%` on `22D` `snake`; `WCC = 57%`, `SCC = 29%`, `Origin-Reach = 35%` on `38D` `humanoid_open`), climbing in discrete narrow-passage jumps from supine `#0` (`0.08 m -> 0.18 m -> 0.25 m -> 0.37 m -> 0.425 m`, executing `#0 -> #156` at `z = 0.38 m` with `100%` noisy hold).
   - **Where uniform global seeding still bottlenecks in `38D`:** At `V = 192` balls (`285 s`), the narrow passage between `0.425 m` seated/kneeling postures and the discovered `0.51 m` high-kneel / `1.043 m` upright-standing islands remains unbridged because uniform random configurations rarely fall *inside* the thin underactuated sit-to-stand transition tube. Bridging across major continents in `38D+` requires **adaptive narrow-passage resampling** (concentrating new seeds along the minimum-$D_{\text{kino}}$ frontier cut between disconnected continents rather than drawing uniformly across the whole space).
