# Workarounds & Magic Numbers Debt Ledger

Every numerical constant or temporary heuristic in the active codebase must belong to one of three categories:
1. **First-Principles Dimensionless (`KEEP`):** Exact dimensional scaling via body span $L$, total mass $M$, effective gravity $g_{\text{eff}}$, pendulum time $\tau_0 = \sqrt{L / g_{\text{eff}}}$ (or $\sqrt{I_{\max}/\sum\tau_{\max}}$ when $g_{\text{eff}} \to 0$), Froude speed $v_0 = L / \tau_0$, angular rate $\omega_0 = 1 / \tau_0$, and weight $F_0 = M g_{\text{eff}}$.
2. **Hardware / Numerical Discretization (`HARDWARE`):** Batch sizes (`N = 8,192`, `S = 512`) or integrator timestep (`dt_sub = 0.004 s`).
3. **Temporary Heuristic / Magic Number (`DEBT — TO DERIVE OR CLEAN UP`):** Constants chosen pragmatically to keep research moving; documented explicitly here so none are hidden.

---

## 1. Active Debt Ledger (Temporary Constants & Workarounds)

| Location | Constant / Workaround | Current Value | Why Used Right Now | First-Principles Cleanup Path |
| :--- | :--- | :--- | :--- | :--- |
| `core/kinematics.py` & `core/hang_mpc_core.py` | Predictive horizon `H_mpc` & spline knots `K_knots` | `H = clip(round(3.3 * tau_0 / dt), 20, 36)`, `K = 7` | `~3.3 tau_0` covers one full inverted-pendulum fall + foot-placement recovery cycle; `7` linear knots give `~0.5 tau_0` bandwidth per knot. | Derive `K` automatically from actuator bandwidth / `tau_0` (`K = ceil(2.2 * H * dt / tau_0)`) and remove `[20, 36]` tick clamp by adapting `frame_skip` so `dt ≈ 0.11 tau_0` across Ant-to-Elephant scales! |
| `core/kinematics.py` | Fixed control `frame_skip = 10` (`dt = 0.04 s` at `0.004 s` substep) | `dt = 0.04 s` | Matches `humanoid_neck` (`tau_0 = 0.35 s` $\implies dt \approx 0.114\,\tau_0`), `snake`, `rover`, `scorpion`. | **Critical for extreme Ant (`L = 1 cm`, `tau_0 = 0.032 s`) vs. Elephant (`L = 4 m`, `tau_0 = 0.64 s`) scaling:** scale physics substep & control `dt` proportionally to `tau_0` (`dt ≈ 0.10 * tau_0`) so an Ant doesn't alias in a single `0.04 s` step! |
| `core/kinematics.py` & `core/general_hang_rl_core.py` | Hold position tolerance `pos_tol` & calm velocity thresholds | `pos_tol = 0.042 * L`, `v_calm = 0.10 * v_0` (plus legacy SI `V_CALM_STRICT = 0.20 m/s` in `general_hang_rl_core.py`) | `4.2%` of body span (`~5 cm` on `1.2 m` humanoid) defines tight spatial hold without fighting contact compliance. | Replace the remaining legacy SI `V_CALM_STRICT = 0.20` / `V_BODY_CALM_STRICT = 0.22` in `core/general_hang_rl_core.py` with purely dimensionless `0.06 * v_0` so speed stillness scales automatically with $\sqrt{gL}$. |
| `core/general_hang_rl_core.py` & `core/natural_discovery_engine.py` | Virtual hanger spring-damper `kp, kd` & cosine schedule `anneal_ticks = 62, zero_ticks = 56` | `kp = 21 * F_0 / L`, `anneal = 62` (`~7 tau_0`), `zero = 56` (`~6.4 tau_0`) | Stiff enough to suspend `1 BW` with `< 0.05 L` sag; `~7 tau_0` cosine decay + `~6.4 tau_0` zero-force hold verifies true equilibrium. | Express `anneal_ticks = round(7.0 * tau_0 / dt)` and `zero_ticks = round(6.5 * tau_0 / dt)` in `tau_0` units instead of fixed tick counts `62, 56`. |
| `core/hang_mpc_core.py` | MPPI softmax temperature & multi-sigma schedule | `temp = 0.08 * std_valid`, `sigmas = (0.80..0.08)` | Empirically sharpens weight onto top `~2–5%` valid splines out of `S = 512` without premature collapse. | Replace fixed `0.08` with information-theoretic ESS target (binary-search `temp` per batch so Effective Sample Size `ESS = 1 / sum(w^2) == 0.03 * S`). |
| `core/natural_discovery_engine.py` | Action EMA smoothing `action_smoothing` | `0.35` (arena/viewer) / `0.55` (discovery RL) | Low-pass filters bang-bang joint chattering on position/torque actuators (`cutoff ~ 4–7 Hz`). | Derive `alpha = 1 - exp(-dt / (0.12 * tau_0))` so actuator low-pass bandwidth scales with `1 / tau_0`. |
| `core/natural_discovery_engine.py` | PPO discount `gamma = 0.985`, rollout `T_roll = 48`, clip `0.20`, `log_std <= -1.45` | Standard on-policy PPO constants | `gamma = 0.985` gives `67`-tick (`~7.6 tau_0`) effective value horizon; `log_std <= -1.45` prevents Gaussian exploration noise from shaking balanced stances apart. | Express effective discount horizon in pendulum units: `gamma = exp(-dt / (7.5 * tau_0))`. |
| `configs/biology/humanoid_neck_biology.json` & `core/axes_and_biology.py` | Default biological endurance & pain constants | `endurance_effort_ratio = 0.30`, `fatigue_exhaust_tau0 = 8.5`, `head safe_force_bw = 0.28` | Models human ~30% MVC aerobic endurance threshold and weak-neck (`3.2 N·m`) cranial fragility (`56 N < 1 BW` skull load). | Properly isolated inside `configs/biology/humanoid_neck_biology.json` (body-specific hardware spec!). Keep XML-only fallback derived strictly from `tau_max / (r_lever * F_0)`. |

---

## 2. Retired / Fixed Workarounds (Do Not Re-Introduce)

1. **`max(0.34, home_span + ...)` Minimum Body Span Clamp:** Removed in `core/axes_and_biology.py` (`measure_characteristic_span_cpu`) because a `0.34 m` clamp breaks `1 cm` Ant-scale bodies (`34×` error).
2. **Hardcoded `I_min == World +Z` ("Upright") & `h >= 0.20 L` Filter:** Retired (`train_se3_foundation_mastery.py` archived to `archive/legacy_experiments/`). Local principal-inertia frame `(e_1, e_2, e_3)` is strictly a coordinate basis; viable postures and their attitudes relative to gravity are discovered from `F_ext === 0` equilibria.
3. **`torso_acc` Proper-Acceleration Penalized as `head_pain`:** Retired; foot push-offs create legitimate `2–4 G` transient torso acceleration. Cranial/fragile pain comes strictly from config-specified local touch overload + high-speed fragile joint-stop whiplash.
