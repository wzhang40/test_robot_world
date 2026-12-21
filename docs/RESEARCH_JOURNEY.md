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
| **8 (Phase I)** | `universal_gpu_env.py` + `atlas_builder.py` + `compose_trajectories.py` | **Fast GPU Ground-Truth Capabilities Atlas (`1,024` parallel CUDA `MJWarp` worlds, dual CUDA Graphs)** + **Von Holst Efference-Subtracted Exafferent Metric** + **Active-Equilibrium Funnel Search** + **Direct GPU Monte-Carlo Macro-Empowerment** + **5-Layer Scale-Free Directed Funnel-HNSW** + **Zero-Teleport Noisy Closed-Loop Composer** | `humanoid_open` (`80` waves, `197 s`), `humanoid` + 4 toys (`65` waves, `259 s`), `snake` (`65` waves, `112 s`), `rover` (`65` waves, `192 s`) | Built **5-layer HNSW atlases in `2–4 min` per morphology on a single laptop RTX 4070** (`93–324` stabilized funnels, `20–207` dynamic excursion landmarks, `380–668` verified noisy edges, `75–100%` reachability from birth `#0`). Verified **continuous forward noisy execution (`0` state-teleports)**: `6/6` fun hops & `0.194 m` head-rear (`100%` basin hold) on `snake`; `5/6` fun hops & `100%` `Hub #87` hold on `humanoid_open`; `0.304 m` inverted shoulder-kip toppling pillar & kicking ball (`100%` hold) on blind 4-toy `humanoid`; `0.73 m` room transit & spring-lever push on `rover`. |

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
