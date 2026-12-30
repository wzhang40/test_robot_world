# Immutable Reference Snapshots (`milestones/references/`)

> **Rule:** Every subfolder in `milestones/references/` is a **frozen, write-once snapshot** containing the exact solver code, viewer code, JSON spec, trained `controller.pt`, `fp64` trajectory bundle `.npz`, report `.json`, and visual audit `.png`/`.mp4` for a working method. Once created, files inside a reference subfolder are **never modified**.

| Reference Folder | Method Summary | Key `fp64` CPU Results | Live Command |
| :--- | :--- | :--- | :--- |
| `ref01_microduck_trunk_poc_v1/` | Trunk-frame (`trunk_base`) 5-key zero-reset controller + soft non-foot contact cost (`0.35 + 0.25 F/Mg`) | `3/4` seeds `4/4` self-righting; best seed `97.2%` foot-only, `v_walk = 0.253 m/s`, `v_stop = 0.026 m/s`, `8/8` `3.0x BW` knockdown recovery | `.venv/bin/python play_controller.py --controller milestones/references/ref01_microduck_trunk_poc_v1/microduck_poc_controller.pt` |
| `ref02_microduck_headcam_shaped_v2/` | Head-visor camera (`jaw_soft`, `h_cam0 = 0.223 m`) Option-B controller (`s_rise + g_cam * r_cmd`, soft non-foot contact cost, stillness + smoothness terms) | **`4/4` seeds `4/4` self-righting** (`< 1.0 s`); `96.7%–97.4%` foot-only (`nonFoot = 0.8%–0.9%`), `camHerr = 0.96–1.00 cm`, `v_walk = 0.19 m/s` | `.venv/bin/python play_controller.py --controller milestones/references/ref02_microduck_headcam_shaped_v2/controller.pt` |
