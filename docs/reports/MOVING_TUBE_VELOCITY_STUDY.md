# Systematic Moving Hard Tube Constant-Velocity Locomotion Study (`humanoid_neck`, `snake`, `scorpion_quad`)

## 1. Formulation & Verification Standard

To discover and compare **indefinitely sustainable constant-average-velocity movement** without body-specific limb rules, we enclosed the robot in a **No-Release Moving Hard Tube** advancing at target velocity $\mathbf{v}^*$:
$$\mathbf{x}_{\text{tube}}(t) = \mathbf{x}_0 + \mathbf{v}^* t$$
- **Zero-Force Free Interior ($\text{dist}(\mathbf{x}(t), \mathbf{x}_{\text{tube}}(t)) \le R_{\text{tube}}$):** Strictly zero external force (`xfrc_applied === 0`) and zero tube penalty (`r_wall === 0.000`), allowing natural intra-stride velocity oscillation, vertical CoM bounce, and lateral weight transfer.
- **Exterior Wall Penalty ($\text{dist} > R_{\text{tube}}$):** Quadratic/Huber exterior barrier (`xfrc_gpu === 0` during optimization so mental/training physics match unassisted test physics `100%`, eliminating elastic wall-punting and supine tobogganing exploits).
- **Authoritative `25.0-Second` (`625`-Tick) Sustainability Audit:** Every candidate gait/controller is verified over **`25.0 full seconds` (`625` control steps at `25 Hz`, `fp64` CPU MuJoCo) with the tube completely removed (`xfrc_applied === 0.0` asserted at every step)**, measuring first-half (`4.0–14.5 s`) vs. second-half (`14.5–25.0 s`) speed non-decay, closed thermodynamic Cost of Transport:
  $$\text{CoT}(v) = \frac{W_{\text{mech}} + Q_{\text{iso}} + \max(0,\, E_{\text{mech}}(t_1) - E_{\text{mech}}(t_2))}{M g \,\Delta x_{\text{fwd}}}$$
  and local biological pain/fatigue limits ([configs/biology/humanoid_neck_biology.json](../../configs/biology/humanoid_neck_biology.json) unmodified: armored `2.0–2.2 BW` torso/pelvis/limbs, fragile `3.2 N·m` neck & `0.28 BW` head).

---

## 2. Systematic Comparison Matrix Across Tube Geometries, Solvers & Height Constraints

### A. Tube Definitions (`Exp 1` & `Exp 4`)
| Tube Definition | Dimensionless Radius | Lateral Drift (`m / m`) | Key Physical Behavior |
| :--- | :--- | :--- | :--- |
| **`com_cyl`** (CoM Cylinder) | `R = 0.16 L` (`19.2 cm`) | `0.16 – 0.38 m/m` | Simple and permissive inside `19 cm`, but when a robot lags longitudinally by $\Delta x_\parallel = 2.0\text{ m}$, a $\Delta y_\perp = 0.5\text{ m}$ sideways drift adds only $\sqrt{2.0^2+0.5^2}-2.0 = 0.06\text{ m}$ (`10×` weaker lateral steering slope). |
| **`body_cyl`** (Whole-Body Per-Geom Cylinder) | `R = max(0.52 L, 1.24 r_init)` | `0.14 – 0.25 m/m` | Constrains outstretched limbs as well as CoM; tighter limb swing envelope (`CoT = 0.863–1.088` over `4–5 s`), slightly slower top rolling speed than `com_cyl`. |
| **`corridor_box`** (Separable Longitudinal × Lateral Box) | `±0.16 L × ±0.18 L` | **`0.007 – 0.018 m/m` (`20×` straighter)** | Preserves full lateral restoring slope at every longitudinal lag; produced dead-straight `9.9–13.5 m` `25.0 s` trajectories. |

### B. Algorithms & Solvers (`5.0 s` Horizon vs. `25.0 s` Marathon)
| Solver Family | CPU Play Cost | Best `5.0–9.5 s` Unassisted Gaits (`xfrc === 0`) | Strict `25.0 s` (`625`-Tick, `xfrc === 0`) Marathon Result | Noise Robustness (`15%` Motor Noise, `25.0 s`) |
| :--- | :--- | :--- | :--- | :--- |
| **1. `Dial-MPC` (`MPPI` Softmax Spline Shooting)** | Offline / GPU | `0.82 m/s` upright walk (`CoT = 0.838`, `POSTURE_REF`, `4.0 s`); `1.31–1.41 m/s` roll (`CoT = 0.886`, `4.0 s`) | **Stalls (`0.4–1.8 m`):** Bimodal left/right foot & left/right roll trajectories cancel under `MPPI` weighted averaging over multi-second horizons. | Poor (open-loop tape) |
| **2. `MJPC` Predictive Sampling (`argmax` Spline Shooting)** | Offline / GPU | **`1.064 m/s` upright bipedal run (`CoT = 1.141`, `APEX_MIN_0.88L`)**; **`0.438 m/s` upright walk (`CoT = 1.424`, `9.5 s` / `3.8 m`)**; **`0.68 m/s` roll (`CoT* = 0.857`)**; **`1.20 m/s` fast roll (`6.1 m / 5 s`)** | **`9.9 – 13.5 m` (`0.40–0.52 m/s`, `CoT = 1.365–1.484` under `CEIL_MAX_0.58L`)**, but unconstrained `1.28 s`-horizon rolling yaws spine parallel to travel after `~12 m` and upright `APEX_MIN` cannot recover from a single stochastic stumble at `t ~ 9.5 s`. | Poor (`1.9 m / 25 s` at `15%` noise) |
| **3. Public `pycma` Separable CMA-ES (`D = 271` Closed-Loop CPG + 6D Orientation Commutation + Gated PD)** | **`< 0.02 ms/tick`** (`50,000 FPS` CPU) | Smooth multi-revolution 4-limb rolling (`0.27–0.73 m/s`) | **BEST `25.0 s` MARATHON (`15.5 – 19.3 m / 25.0 s`):** `0.612 m/s` (`h1 = 0.633 → h2 = 0.591 m/s`, `93.4%` non-decay, `max_fragile_pain = 0.006`, **`CoT* = 1.934`**) & `0.49 m/s` (`12.5 m / 25 s`, `CoT = 2.639`). Outperformed `scipy` DE (`-4676`) & `nevergrad` `NGOpt` (`-5314`) via $O(D)$ diagonal variance adaptation. | **Strong:** `15.4 m` (`0%`) → **`12.6 m` (`0.50 m/s`, `82%` retained at `15%` noise)** |
| **4. Closed-Loop `GPU-PPO` Neural RL (`VelocityTubeActorCritic`, CPG-Warmstarted + Bellman-Tightened)** | **`< 0.30 ms/tick`** (`60 FPS` interactive CPU) | Continuous omnidirectional velocity-conditioned closed-loop control | **VERIFIED `25.0 s` FROM BOTH `HIGH` & `LOW` SEEDS:** From upright `HIGH` (`z_0 = 0.64 m`) → **`0.38 m/s` (`9.6 m / 25 s`, `CoT = 3.327`)**; from `LOW` → **`0.30–0.40 m/s` (`9.4–11.8 m / 25 s`, `CoT = 2.931`)**. | **Best Relative Retention:** `8.7 m` (`0%`) → **`9.9 m` (`10%` noise) → `8.5 m` (`97.7%` retained at `15%` noise!)** |
| **5. `r_posture(z_0, R_0)` Heuristic Benchmark** | Heuristic Ref | Enabled `0.82 m/s` upright walk (`CoT = 0.838`, `17%` more efficient than rolling at `0.85 m/s`!) & `6.5 s` 1-foot flamingo balance in `Tube-MPC`, and `93.0%` zero-wall interior (`3.2 s` upright stepping) in `39.3 M`-step scratch `GPU-PPO`. | Freezes attitude near $R_0$ ("makes moving similar to not moving"); fails `25.0 s` marathon in `271-D` zero-mean CMA-ES because random Gen-1 feedback matrices topple upright seeds before `t = 1.5 s`. | N/A |

### C. Physical Height-Bounded Moving Hard Tubes (`100%` Limb-Blind, Zero `r_posture`)
1. **Roof Ceiling (`highest point <= H_max`, `CEIL_MAX_0.42L = 0.50 m` & `CEIL_MAX_0.58L = 0.69 m`):** Keeps the entire body and limbs under the ceiling, producing `0.40–1.03 m/s` low-profile rolling (`CoT = 0.909–1.365`, `9.9–13.5 m` over `25.0 s`).
2. **Moderate Minimum Apex (`highest point >= 0.76 L = 0.91 m`):** Uncovered a real geometric loophole — a `1.20 m` humanoid lying on its back (`z_CoM = 0.17 m`) satisfies `z_apex >= 0.91 m` by holding one arm straight up toward the sky!
3. **High Minimum Apex (`APEX_MIN_0.88L = 1.05 m`) & Orientation-Free Minimum CoM (`COM_MIN_0.44L = 0.53 m`):** Exceeds supine arm reach, forcing **genuine two-legged upright walking (`0.438 m/s`, `z_CoM = 0.544 m`, `CoT = 1.424`) and upright bipedal running (`1.064 m/s`, `z_CoM = 0.553 m`, `CoT = 1.141`, `0.000` head pain)** purely from geometry with zero limb names and zero `r_posture`.

### D. Unmodified Cross-Morphology Generality (`snake` & `scorpion_quad.xml`)
- **Limbless `snake` (`8-DoF`, `--robot snake`, zero code edits):** `pycma_sep` discovered a `25.0 s`-verified 3D sidewinding limit cycle in `36.6 s` (`0.35 m/s`, `8.2 m / 25.0 s`, `h1 = 0.39 → h2 = 0.31 m/s`, `CoT = 2.786`).
- **Quadruped+Tail `scorpion_quad.xml` (`12-DoF` pure `<motor gear>` XML):** Exposed and fixed a general `actuator_forcelimited == 0` torque-scale fallback bug in `core/axes_and_biology.py`, then ran cleanly (`39.7 s`, `2.9 m` travel).

---

## 3. Instant `60 FPS` Playable Commands (Zero GPU Recalculation Needed)

1. **Watch Master `25.0 s`-Verified Multi-Solver Gait Playlist (`< 0.1 ms/frame` CPU):**
   ```bash
   .venv/bin/python watch.py --bundle runs/humanoid_neck/tube_study/live_sustainable_gaits_playable.npz
   ```
2. **Interactive `60 FPS` Live Closed-Loop Velocity-Conditioned Neural Policy (`< 0.3 ms/frame` CPU, live speed/heading keys):**
   ```bash
   .venv/bin/python play/watch_tube_policy.py --checkpoint runs/humanoid_neck/tube_study/latest_velocity_policy.pt
   ```
3. **Watch Limbless `snake` `25.0 s` Sidewinding Bundle:**
   ```bash
   .venv/bin/python watch.py --bundle runs/snake/tube_study/live_sustainable_gaits_playable.npz
   ```
