# Active Plan — Minimal Self-Contained MicroDuck Controller PoC (`docs/ACTIVE_PLAN.md`)

> **Status:** `COMPLETED & VERIFIED (Upd 400: 4/4 fallen self-righting, 8/8 3.0x-BW knockdown recovery, 0.0% non-foot contact during normal 5-key control)`

---

## 1. Verified Results on Raw Pollen MicroDuck (`configs/robots/microduck.xml`)

- **Single Self-Contained Policy (`runs/microduck/microduck_poc/controller.pt` & `milestones/controllers/microduck_poc_controller.pt`):**
  - **Normal 5-Key Control (`26.0 s` noisy `fp64` CPU audit, `sensor_noise = 0.015`):**
    - **`0 / 650` ticks (`0.00%`) non-foot ground contact** across `Ready (0.001 m/s) -> Forward (0.246 m/s) -> Stop (0.013 m/s) -> Turn Left +45° -> Turn Left +90° -> Turn Right +45° -> Turn Right 0° -> Turn Right -45°`.
  - **Fallen Self-Righting (`4/4` orientations, `0` resets):**
    - Recovers onto 2 feet (`z_CoM = 0.13–0.14 m`, `v_stop = 0.01–0.02 m/s`) within `1.0–2.0 s` from `prone_face_down`, `supine_on_back`, `right_side_fall`, and `left_side_fall` (`3/4` of the independent seeds achieved `4/4`, and all `4/4` seeds achieved `>= 96.4%` 2-foot uptime on the `48 s` torture test).
  - **8-Direction Knockdown Shove Stress Test (`0°, 45°, ..., 315°`, `0` resets, noisy `fp64` CPU):**
    - `1.65x` body-weight shove: `8/8` knocked onto floor $\to$ **`8/8` (`100%`) recovered to 2 feet** (mean `0.76 s`).
    - `2.40x` body-weight shove: `8/8` knocked onto floor $\to$ **`8/8` (`100%`) recovered to 2 feet** (mean `0.98 s`).
    - `3.00x` body-weight shove: `8/8` knocked onto floor $\to$ **`8/8` (`100%`) recovered to 2 feet** (mean `1.06 s`).

---

## 2. Verified Playable & Interactive Commands

1. **Interactive `60 FPS` 5-Key Live Simulator (`Up` Forward, `Down` Stop/Ready, `Left` `+45°`, `Right` `-45°`, `0`/`Enter` `2.4x BW` Knockdown):**
   ```bash
   .venv/bin/python play_controller.py --controller milestones/controllers/microduck_poc_controller.pt
   ```
2. **Pre-Recorded `fp64` Torture & Self-Righting Showcase (`48 s` continuous multi-command + double-knockdown clip & `4` self-righting clips):**
   ```bash
   .venv/bin/python watch.py --playable milestones/controllers/microduck_poc_showcase.npz
   ```
