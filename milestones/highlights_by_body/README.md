# Master Discovered Movement Highlights (One Playable Bundle + Compact `.mp4` Per Body / World)

All clips are `100%` `fp64` CPU MuJoCo verified (`xfrc_applied === 0`, zero failed/unmastered `[LEARNING]` clips, best-per-task deduplicated while retaining working proof-of-concept skills from earlier loss functions).

### Compact `.mp4` Videos (`512×288`, `25 FPS`, `CRF 30`, `18 MB` total) + Web Chapter Player (`index.html`)
- **Interactive Chapter & Grid Player:** Open `milestones/highlights_by_body/index.html` locally in any browser, or via GitHub Pages (`https://wzhang40.github.io/test_robot_world/milestones/highlights_by_body/` when *Settings $\to$ Pages $\to$ `main` / `/ (root)`* is enabled). Supports clicking any of the `181` clip chapters and keyboard navigation (`[`/`Left`, `]`/`Right`, `1..9,0`, `P`, `R`).
- Each clip plays once for **at most `10 s`** (`min(raw_duration, 10.0 s)`, except continuous multi-skill `immortal_continuous_show` collections which play in full):

| Body / World | Clips | Video Duration | Video File (`videos/`) | Size | Playable Bundle |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `humanoid_neck` | `58` | `8m 28s` (`507.8s`) | `videos/humanoid_neck_highlights.mp4` | `8.1 MB` | `humanoid_neck_highlights.npz` |
| `unitree_h1` | `10` | `1m 36s` (`96.5s`) | `videos/unitree_h1_highlights.mp4` | `904 KB` | `unitree_h1_highlights.npz` |
| `microduck` | `10` | `1m 35s` (`94.7s`) | `videos/microduck_highlights.mp4` | `1.08 MB` | `microduck_highlights.npz` |
| `microduck_5key_controller` | `5` | `1m 14s` (`74.0s`) | `videos/microduck_5key_controller_highlights.mp4` | `762 KB` | `microduck_5key_controller_highlights.npz` |
| `snake` | `16` | `1m 57s` (`116.5s`) | `videos/snake_highlights.mp4` | `1.4 MB` | `snake_highlights.npz` |
| `humanoid_parkour_steps` | `16` | `1m 28s` (`87.5s`) | `videos/humanoid_parkour_steps_highlights.mp4` | `1.1 MB` | `humanoid_parkour_steps_highlights.npz` |
| `triped_alien` | `15` | `1m 51s` (`111.3s`) | `videos/triped_alien_highlights.mp4` | `1.2 MB` | `triped_alien_highlights.npz` |
| `scorpion_quad` | `15` | `1m 40s` (`100.1s`) | `videos/scorpion_quad_highlights.mp4` | `1.1 MB` | `scorpion_quad_highlights.npz` |
| `humanoid_lunar_lowg` | `14` | `1m 43s` (`103.2s`) | `videos/humanoid_lunar_lowg_highlights.mp4` | `1.7 MB` | `humanoid_lunar_lowg_highlights.npz` |
| `humanoid_slope15` | `14` | `1m 16s` (`75.9s`) | `videos/humanoid_slope15_highlights.mp4` | `983 KB` | `humanoid_slope15_highlights.npz` |
| `humanoid_zero_g` | `5` | `36.3s` | `videos/humanoid_zero_g_highlights.mp4` | `267 KB` | `humanoid_zero_g_highlights.npz` |
| `humanoid_titan_4m` | `4` | `40.0s` | `videos/humanoid_titan_4m_highlights.mp4` | `690 KB` | `humanoid_titan_4m_highlights.npz` |
| `rover_open` | `3` | `30.0s` | `videos/rover_open_highlights.mp4` | `126 KB` | `rover_open_highlights.npz` |
| `humanoid_mini_24cm` | `1` | `10.0s` | `videos/humanoid_mini_24cm_highlights.mp4` | `176 KB` | `humanoid_mini_24cm_highlights.npz` |

### Simulator Controls (`watch.py`)
- **`[` or `Left-Arrow` (or `,`)** : Previous clip
- **`]` or `Right-Arrow` (or `.`)** : Next clip
- **`1 .. 9, 0`** : Jump directly to clips `1 .. 10`
- **`P`** : Pause / resume playback
- **`R`** : Restart current clip

---
## `humanoid_neck_highlights.npz` (58 verified highlights | `humanoid_neck`)
```bash
.venv/bin/python watch.py --playable milestones/highlights_by_body/humanoid_neck_highlights.npz
```
- **#01** (`00_up_e3p_fwd_e1p_high`, `30.0s`): [01/58] [00 00_up_e3p_fwd_e1p_high | spin=none h=high] v=4.20m/s (+122.8m/30s) [MASTERED_FROM_REST]
- **#02** (`b00_01_highest_point`, `8.0s`): [02/58] [00 b00_01_highest_point | pink_adaptive] peak=1.454 m (at t=0.28s)
- **#03** (`02_highest_com`, `8.0s`): [03/58] [01 02_highest_com] peak=1.045 m (at t=1.16s)
- **#04** (`03_highest_lowest_point`, `8.0s`): [04/58] [02 03_highest_lowest_point] peak=0.915 m (at t=0.88s)
- **#05** (`04_longest_airborne_time`, `8.0s`): [05/58] [03 04_longest_airborne_time] peak=0.672 s (at t=0.84s)
- **#06** (`05_farthest_airborne_com`, `8.0s`): [06/58] [04 05_farthest_airborne_com] peak=1.680 m (at t=1.04s)
- **#07** (`06_farthest_contact_gap`, `8.0s`): [07/58] [05 06_farthest_contact_gap] peak=1.811 m (at t=0.88s)
- **#08** (`e1_principal_roll`, `20.0s`): [08/58] [PURE FREE FLOOR xfrc===0] Island 3 SPIN_E1_IMAX | v_steady=2.67m/s (+52.5m/20s)
- **#09** (`dorsal_supine_crab_scoot`, `20.0s`): [09/58] [PURE FREE FLOOR xfrc===0] Island 2 ATT_DORSAL_FWD | v_steady=1.85m/s (+35.9m/20s)
- **#10** (`02_nospin_side_high`, `30.0s`): [10/58] [01 02_nospin_side_high | spin=none h=high] v=1.23m/s (+36.6m/30s) [MASTERED_FROM_REST]
- **#11** (`03_nospin_back_high`, `30.0s`): [11/58] [02 03_nospin_back_high | spin=none h=high] v=1.68m/s (+49.5m/30s) [MASTERED_FROM_REST]
- **#12** (`04_nospin_inv_front_high`, `30.0s`): [12/58] [03 04_nospin_inv_front_high | spin=none h=high] v=1.27m/s (+36.8m/30s) [MASTERED_FROM_REST]
- **#13** (`05_nospin_inv_side_high`, `30.0s`): [13/58] [04 05_nospin_inv_side_high | spin=none h=high] v=0.73m/s (+21.7m/30s) [MASTERED_FROM_REST]
- **#14** (`06_nospin_inv_back_high`, `30.0s`): [14/58] [05 06_nospin_inv_back_high | spin=none h=high] v=0.16m/s (+4.7m/30s) [MASTERED_FROM_REST]
- **#15** (`07_rightspin_side_high_cartwheel`, `30.0s`): [15/58] [06 07_rightspin_side_high_cartwheel | spin=right_fwd h=high] v=2.15m/s (+63.4m/30s) [MASTERED_FROM_REST]
- **#16** (`08_rightspin_front_high_handspring`, `30.0s`): [16/58] [07 08_rightspin_front_high_handspring | spin=right_fwd h=high] v=2.03m/s (+59.6m/30s) [MASTERED_FROM_REST]
- **#17** (`09_rightspin_front_low_somersault`, `30.0s`): [17/58] [08 09_rightspin_front_low_somersault | spin=right_fwd h=low] v=1.08m/s (+32.0m/30s) [MASTERED_FROM_REST]
- **#18** (`10_rightspin_back_high_handspring`, `30.0s`): [18/58] [09 10_rightspin_back_high_handspring | spin=right_fwd h=high] v=1.07m/s (+31.6m/30s) [MASTERED_FROM_REST]
- **#19** (`11_rightspin_back_low_backroll`, `30.0s`): [19/58] [10 11_rightspin_back_low_backroll | spin=right_fwd h=low] v=1.33m/s (+39.4m/30s) [MASTERED_FROM_REST]
- **#20** (`12_upspin_head_up_pirouette`, `30.0s`): [20/58] [11 12_upspin_head_up_pirouette | spin=up_ccw h=high] v=1.40m/s (+40.6m/30s) [MASTERED_FROM_REST]
- **#21** (`13_upspin_head_down_headspin`, `30.0s`): [21/58] [12 13_upspin_head_down_headspin | spin=up_ccw h=any] v=0.67m/s (+19.4m/30s) [MASTERED_FROM_REST]
- **#22** (`14_frontspin_corkscrew_torpedo`, `30.0s`): [22/58] [13 14_frontspin_corkscrew_torpedo | spin=front_ccw h=low] v=0.95m/s (+28.2m/30s) [MASTERED_FROM_REST]
- **#23** (`16_nospin_crab_bridge_high`, `30.0s`): [23/58] [15 16_nospin_crab_bridge_high | spin=none h=high] v=1.28m/s (+37.9m/30s) [MASTERED_FROM_REST]
- **#24** (`17_nospin_cheetah_bound_high`, `30.0s`): [24/58] [16 17_nospin_cheetah_bound_high | spin=none h=high] v=1.40m/s (+41.6m/30s) [MASTERED_FROM_REST]
- **#25** (`18_nospin_duck_squat_low`, `30.0s`): [25/58] [17 18_nospin_duck_squat_low | spin=none h=low] v=2.05m/s (+60.2m/30s) [MASTERED_FROM_REST]
- **#26** (`01_nospin_side_low`, `30.0s`): [26/58] [00 01_nospin_side_low | spin=none h=low] v=1.75m/s (+51.7m/30s) [MASTERED_FROM_REST]
- **#27** (`02_nospin_back_low`, `30.0s`): [27/58] [01 02_nospin_back_low | spin=none h=low] v=1.66m/s (+48.8m/30s) [MASTERED_FROM_REST]
- **#28** (`03_nospin_prone_headfirst_low`, `30.0s`): [28/58] [02 03_nospin_prone_headfirst_low | spin=none h=low] v=1.77m/s (+52.4m/30s) [MASTERED_FROM_REST]
- **#29** (`04_nospin_prone_feetfirst_low`, `30.0s`): [29/58] [03 04_nospin_prone_feetfirst_low | spin=none h=low] v=1.68m/s (+49.7m/30s) [MASTERED_FROM_REST]
- **#30** (`05_nospin_supine_feetfirst_crab_high`, `30.0s`): [30/58] [04 05_nospin_supine_feetfirst_crab_high | spin=none h=high] v=1.54m/s (+45.5m/30s) [MASTERED_CYCLIC]
- **#31** (`06_nospin_sidelying_headfirst_low`, `30.0s`): [31/58] [05 06_nospin_sidelying_headfirst_low | spin=none h=low] v=1.61m/s (+47.6m/30s) [MASTERED_FROM_REST]
- **#32** (`10_rightspin_prone_barrel_roll_high`, `30.0s`): [32/58] [09 10_rightspin_prone_barrel_roll_high | spin=right_fwd h=high] v=1.49m/s (+44.1m/30s) [MASTERED_FROM_REST]
- **#33** (`11_upspin_head_up_cw_pirouette`, `30.0s`): [33/58] [10 11_upspin_head_up_cw_pirouette | spin=up_cw h=high] v=1.08m/s (+32.2m/30s) [MASTERED_FROM_REST]
- **#34** (`12_upspin_prone_breakdance_windmill`, `30.0s`): [34/58] [11 12_upspin_prone_breakdance_windmill | spin=up_ccw h=low] v=0.99m/s (+29.7m/30s) [MASTERED_FROM_REST]
- **#35** (`13_upspin_supine_backspin_turtle`, `30.0s`): [35/58] [12 13_upspin_supine_backspin_turtle | spin=up_ccw h=low] v=0.73m/s (+21.2m/30s) [MASTERED_FROM_REST]
- **#36** (`14_upspin_supine_crab_tornado_high`, `30.0s`): [36/58] [13 14_upspin_supine_crab_tornado_high | spin=up_ccw h=high] v=1.16m/s (+35.5m/30s) [MASTERED_CYCLIC]
- **#37** (`15_upspin_cheetah_tornado_high`, `30.0s`): [37/58] [14 15_upspin_cheetah_tornado_high | spin=up_ccw h=high] v=0.28m/s (+9.1m/30s) [MASTERED_FROM_REST]
- **#38** (`16_nospin_inv_front_low_frogwalk`, `30.0s`): [38/58] [15 16_nospin_inv_front_low_frogwalk | spin=none h=low] v=1.36m/s (+40.2m/30s) [MASTERED_FROM_REST]
- **#39** (`17_frontspin_supine_corkscrew_low`, `30.0s`): [39/58] [16 17_frontspin_supine_corkscrew_low | spin=front_ccw h=low] v=0.75m/s (+21.9m/30s) [MASTERED_CYCLIC]
- **#40** (`18_nospin_sidelying_high_plank`, `30.0s`): [40/58] [17 18_nospin_sidelying_high_plank | spin=none h=high] v=1.14m/s (+32.7m/30s) [MASTERED_FROM_REST]
- **#41** (`01_nospin_supine_headfirst_low`, `30.0s`): [41/58] [00 01_nospin_supine_headfirst_low | spin=none h=low] v=1.00m/s (+29.5m/30s) [MASTERED_FROM_REST]
- **#42** (`03_nospin_prone_sideways_low`, `30.0s`): [42/58] [02 03_nospin_prone_sideways_low | spin=none h=low] v=0.78m/s (+23.4m/30s) [MASTERED_FROM_REST]
- **#43** (`06_nospin_sidelying_feetfirst_low`, `30.0s`): [43/58] [05 06_nospin_sidelying_feetfirst_low | spin=none h=low] v=0.62m/s (+18.6m/30s) [MASTERED_FROM_REST]
- **#44** (`immortal_continuous_show`, `25.6s`): [44/58] [IMMORTAL CONTINUOUS ARENA] 25.6s Zero-Teleport Show (StandBy->Chase->Catch->Strike->Jump->Rise->Spin->Sprint)
- **#45** (`calm_precision`, `2.28s`): [45/58] [CALM_PRECISION STANDBY #1] bodyElev=0.65m con=3 | 3DDome=28.1% Burst=0.33L Emp=6.52b Stab=1.00 Pain=0.00
- **#46** (`violent_storm_malfunction`, `1.68s`): [46/58] [VIOLENT_STORM_MALFUNCTION STANDBY #1] bodyElev=0.17m con=4 | 3DDome=18.8% Burst=0.11L Emp=0.04b Stab=0.96 Pain=0.30
- **#47** (`high_pirouette_spin`, `4.04s`): [47/58] [HIGH_PIROUETTE_SPIN] HighPirouette spin=1908deg meanElev=0.51m endCoM=0.47m tailSpd=0.31m/s
- **#48** (`fast_spin_tumble`, `4.04s`): [48/58] [FAST_SPIN_TUMBLE] FastSpinVault dist=5.32m rot=903deg apexCoM=0.68m
- **#49** (`acrobatic_spin_or_flip`, `4.28s`): [49/58] [ACROBATIC_SPIN_OR_FLIP] AcrobaticRotation axis=1 rot=1185deg tailSpd=0.08m/s
- **#50** (`standing_upright_pirouette`, `4.04s`): [50/58] [STANDING_UPRIGHT_PIROUETTE] StandingPirouette spin=1031deg meanElev=0.53m endCoM=0.62m tailSpd=0.18m/s
- **#51** (`aerial_flip_or_cartwheel`, `4.04s`): [51/58] [AERIAL_FLIP_OR_CARTWHEEL] FlipOrCartwheel flip=810deg airClear=42.6cm endCoM=0.21m
- **#52** (`martial_strike`, `4.04s`): [52/58] [MARTIAL_STRIKE] MartialStrike[r_foot] impactSpd=4.93m/s err=1.0cm endCoM=0.65m
- **#53** (`ballistic_catch`, `4.04s`): [53/58] [BALLISTIC_CATCH] BallisticCatch[head] interceptErr=0.7cm holdErr=4.3cm endCoM=0.61m
- **#54** (`extreme_stand_or_invert`, `4.28s`): [54/58] [EXTREME_STAND_OR_INVERT] UnassistedRise[r_farm] part=0.17->1.24m top=1.33m CoM=0.67m (F=0)
- **#55** (`point_transition`, `4.28s`): [55/58] [POINT_TRANSITION] TransitionHold[l_foot] -> (-0.28,+0.24,+0.89m) in 4.24s
- **#56** (`hang_and_stand`, `2.28s`): [56/58] [HANG_AND_STAND] Hang&Stand[head] partElev=1.03m bodyElev=0.65m (2.2s F=0)
- **#57** (`MOST_EFFICIENT`, `6.28s`): [57/58] [14 MOST_EFFICIENT] DiagBackL_1.5L -> C(-116deg) | tB=4.00s, tABC=5.84s, CoT=0.895 (552J), z@B=0.14m, errB=0.18m, errC=0.01m, fragPain=0.00, fat=0.11
- **#58** (`dir_045deg`, `20.0s`): [58/58] [#05 Dir 045deg (+e1+e2) | ds=L/2 (0.500L)=0.60m] s=+10.86m (v=0.54m/s) | 18 stands | minZ=0.43m [UPRIGHT_20s]

## `triped_alien_highlights.npz` (15 verified highlights | `configs/robots/triped_alien.xml`)
```bash
.venv/bin/python watch.py --playable milestones/highlights_by_body/triped_alien_highlights.npz
```
- **#01** (`01_forward_upright`, `24.0s`): [01/15] [00 01_forward_upright | spin=none h=any] v=1.10m/s (+25.7m/24s) [MASTERED_FROM_REST]
- **#02** (`02_backward_upright`, `24.0s`): [02/15] [01 02_backward_upright | spin=none h=any] v=0.68m/s (+15.8m/24s) [MASTERED_FROM_REST]
- **#03** (`03_sideways_crab_sidewind`, `24.0s`): [03/15] [02 03_sideways_crab_sidewind | spin=none h=any] v=0.70m/s (+15.9m/24s) [MASTERED_FROM_REST]
- **#04** (`04_upside_down_inverted`, `24.0s`): [04/15] [03 04_upside_down_inverted | spin=none h=any] v=1.01m/s (+24.0m/24s) [MASTERED_FROM_REST]
- **#05** (`05_forward_somersault_roll`, `24.0s`): [05/15] [04 05_forward_somersault_roll | spin=right_fwd h=any] v=1.70m/s (+40.8m/24s) [MASTERED_FROM_REST]
- **#06** (`06_tornado_pirouette_spin`, `24.0s`): [06/15] [05 06_tornado_pirouette_spin | spin=up_ccw h=any] v=1.10m/s (+23.3m/24s) [MASTERED_FROM_REST]
- **#07** (`immortal_continuous_show`, `20.8s`): [07/15] [IMMORTAL CONTINUOUS ARENA] 20.8s Zero-Teleport Show (StandBy->Chase->Catch->Strike->Jump->Rise->Spin->Sprint)
- **#08** (`calm_precision`, `1.6s`): [08/15] [CALM_PRECISION STANDBY #1] bodyElev=0.31m con=3 | 3DDome=64.1% Burst=0.82L Emp=9.88b Stab=1.00 Pain=0.06
- **#09** (`acrobatic_spin_or_flip`, `4.28s`): [09/15] [ACROBATIC_SPIN_OR_FLIP] AcrobaticRotation axis=2 rot=2071deg tailSpd=0.00m/s
- **#10** (`ballistic_catch`, `4.04s`): [10/15] [BALLISTIC_CATCH] BallisticCatch[legA_foot] interceptErr=1.8cm holdErr=3.3cm endCoM=0.29m
- **#11** (`strange_exotic_freeze`, `4.04s`): [11/15] [STRANGE_EXOTIC_FREEZE] ExoticFreeze con=2 novelty=0.85(>=0.28) endCoM=0.42m tailSpd=0.05m/s
- **#12** (`martial_strike`, `4.04s`): [12/15] [MARTIAL_STRIKE] MartialStrike[legB_foot] impactSpd=2.14m/s err=0.6cm endCoM=0.47m
- **#13** (`extreme_stand_or_invert`, `4.28s`): [13/15] [EXTREME_STAND_OR_INVERT] UnassistedRise[legB_foot] part=0.11->0.89m top=0.89m CoM=0.53m (F=0)
- **#14** (`point_transition`, `4.28s`): [14/15] [POINT_TRANSITION] TransitionHold[core_spire] -> (-0.27,+0.18,+0.63m) in 4.24s
- **#15** (`hang_and_stand`, `2.0s`): [15/15] [HANG_AND_STAND] Hang&Stand[core_spire] partElev=0.62m bodyElev=0.36m (2.0s F=0)

## `scorpion_quad_highlights.npz` (15 verified highlights | `configs/robots/scorpion_quad.xml`)
```bash
.venv/bin/python watch.py --playable milestones/highlights_by_body/scorpion_quad_highlights.npz
```
- **#01** (`01_forward_high`, `24.0s`): [01/15] [00 01_forward_high | spin=none h=high] v=0.75m/s (+18.7m/24s) [MASTERED_CYCLIC]
- **#02** (`04_upside_down_inverted`, `24.0s`): [02/15] [03 04_upside_down_inverted | spin=none h=any] v=1.41m/s (+33.6m/24s) [MASTERED_FROM_REST]
- **#03** (`05_forward_somersault_roll`, `24.0s`): [03/15] [04 05_forward_somersault_roll | spin=right_fwd h=any] v=2.19m/s (+52.3m/24s) [MASTERED_FROM_REST]
- **#04** (`06_tornado_pirouette_spin`, `24.0s`): [04/15] [05 06_tornado_pirouette_spin | spin=up_ccw h=high] v=2.35m/s (+52.7m/24s) [MASTERED_FROM_REST]
- **#05** (`immortal_continuous_show`, `20.8s`): [05/15] [IMMORTAL CONTINUOUS ARENA] 20.8s Zero-Teleport Show (StandBy->Chase->Catch->Strike->Jump->Rise->Spin->Sprint)
- **#06** (`calm_precision`, `1.6s`): [06/15] [CALM_PRECISION STANDBY #1] bodyElev=0.27m con=3 | 3DDome=51.6% Burst=0.65L Emp=7.01b Stab=1.00 Pain=0.33
- **#07** (`high_pirouette_spin`, `4.04s`): [07/15] [HIGH_PIROUETTE_SPIN] HighPirouette spin=2088deg meanElev=0.60m endCoM=0.37m tailSpd=0.11m/s
- **#08** (`acrobatic_spin_or_flip`, `4.28s`): [08/15] [ACROBATIC_SPIN_OR_FLIP] AcrobaticRotation axis=1 rot=1976deg tailSpd=0.01m/s
- **#09** (`standing_upright_pirouette`, `4.04s`): [09/15] [STANDING_UPRIGHT_PIROUETTE] StandingPirouette spin=1838deg meanElev=0.62m endCoM=0.59m tailSpd=0.11m/s
- **#10** (`strange_exotic_freeze`, `4.04s`): [10/15] [STRANGE_EXOTIC_FREEZE] ExoticFreeze con=2 novelty=1.15 endCoM=0.40m tailSpd=0.10m/s
- **#11** (`ballistic_catch`, `4.04s`): [11/15] [BALLISTIC_CATCH] BallisticCatch[hl_shin] interceptErr=2.4cm holdErr=3.2cm endCoM=0.58m
- **#12** (`martial_strike`, `4.04s`): [12/15] [MARTIAL_STRIKE] MartialStrike[tail_seg2] impactSpd=3.29m/s err=1.2cm endCoM=0.58m
- **#13** (`extreme_stand_or_invert`, `4.28s`): [13/15] [EXTREME_STAND_OR_INVERT] UnassistedRise[tail_seg2] part=0.04->1.05m top=1.19m CoM=0.61m (F=0)
- **#14** (`point_transition`, `4.28s`): [14/15] [POINT_TRANSITION] TransitionHold[tail_seg2] -> (-0.28,+0.07,+0.54m) in 4.24s
- **#15** (`hang_and_stand`, `2.28s`): [15/15] [HANG_AND_STAND] Hang&Stand[stinger_tip] partElev=0.81m bodyElev=0.30m (2.2s F=0)

## `snake_highlights.npz` (16 verified highlights | `snake`)
```bash
.venv/bin/python watch.py --playable milestones/highlights_by_body/snake_highlights.npz
```
- **#01** (`01_forward_upright`, `24.0s`): [01/16] [00 01_forward_upright | spin=none h=any] v=0.89m/s (+21.3m/24s) [MASTERED_FROM_REST]
- **#02** (`02_backward_upright`, `24.0s`): [02/16] [01 02_backward_upright | spin=none h=any] v=1.25m/s (+29.4m/24s) [MASTERED_FROM_REST]
- **#03** (`03_sideways_crab_sidewind`, `24.0s`): [03/16] [02 03_sideways_crab_sidewind | spin=none h=any] v=0.81m/s (+19.4m/24s) [MASTERED_FROM_REST]
- **#04** (`04_upside_down_inverted`, `24.0s`): [04/16] [03 04_upside_down_inverted | spin=none h=any] v=0.95m/s (+22.5m/24s) [MASTERED_FROM_REST]
- **#05** (`05_forward_somersault_roll`, `24.0s`): [05/16] [04 05_forward_somersault_roll | spin=right_fwd h=any] v=0.42m/s (+10.0m/24s) [MASTERED_FROM_REST]
- **#06** (`06_tornado_pirouette_spin`, `24.0s`): [06/16] [05 06_tornado_pirouette_spin | spin=up_ccw h=any] v=0.30m/s (+7.2m/24s) [MASTERED_FROM_REST]
- **#07** (`immortal_continuous_show`, `20.8s`): [07/16] [IMMORTAL CONTINUOUS ARENA] 20.8s Zero-Teleport Show (StandBy->Chase->Catch->Strike->Jump->Rise->Spin->Sprint)
- **#08** (`calm_precision`, `2.28s`): [08/16] [CALM_PRECISION STANDBY #1] bodyElev=0.16m con=2 | 3DDome=20.3% Burst=0.41L Emp=5.71b Stab=1.00 Pain=0.28
- **#09** (`standing_upright_pirouette`, `4.04s`): [09/16] [STANDING_UPRIGHT_PIROUETTE] StandingPirouette spin=1847deg meanElev=0.41m endCoM=0.39m tailSpd=0.27m/s
- **#10** (`acrobatic_spin_or_flip`, `4.28s`): [10/16] [ACROBATIC_SPIN_OR_FLIP] AcrobaticRotation axis=0 rot=1852deg tailSpd=0.07m/s
- **#11** (`fast_spin_tumble`, `4.04s`): [11/16] [FAST_SPIN_TUMBLE] FastSpinVault dist=1.98m rot=1925deg apexCoM=0.43m
- **#12** (`martial_strike`, `4.04s`): [12/16] [MARTIAL_STRIKE] MartialStrike[snake_8] impactSpd=3.85m/s err=1.8cm endCoM=0.43m
- **#13** (`ballistic_catch`, `4.04s`): [13/16] [BALLISTIC_CATCH] BallisticCatch[snake_5] interceptErr=2.6cm holdErr=3.2cm endCoM=0.34m
- **#14** (`extreme_stand_or_invert`, `4.28s`): [14/16] [EXTREME_STAND_OR_INVERT] UnassistedRise[snake_1] part=0.04->0.77m top=0.89m CoM=0.56m (F=0)
- **#15** (`point_transition`, `4.28s`): [15/16] [POINT_TRANSITION] TransitionHold[snake_head] -> (+0.35,-0.00,+0.05m) in 4.24s
- **#16** (`hang_and_stand`, `2.28s`): [16/16] [HANG_AND_STAND] Hang&Stand[snake_5] partElev=0.37m bodyElev=0.30m (2.2s F=0)

## `rover_open_highlights.npz` (3 verified highlights | `configs/robots/rover_open.xml`)
```bash
.venv/bin/python watch.py --playable milestones/highlights_by_body/rover_open_highlights.npz
```
- **#01** (`01_forward_upright`, `24.0s`): [01/03] [00 01_forward_upright | spin=none h=any] v=0.23m/s (+5.5m/24s) [MASTERED_FROM_REST]
- **#02** (`02_backward_upright`, `24.0s`): [02/03] [01 02_backward_upright | spin=none h=any] v=0.22m/s (+5.4m/24s) [MASTERED_FROM_REST]
- **#03** (`03_sideways_crab_sidewind`, `24.0s`): [03/03] [02 03_sideways_crab_sidewind | spin=none h=any] v=0.17m/s (+4.0m/24s) [MASTERED_FROM_REST]

## `humanoid_titan_4m_highlights.npz` (4 verified highlights | `configs/robots/humanoid_titan_4m.xml`)
```bash
.venv/bin/python watch.py --playable milestones/highlights_by_body/humanoid_titan_4m_highlights.npz
```
- **#01** (`01_upright_front_sprint`, `24.0s`): [01/04] [00 01_upright_front_sprint | spin=none h=high] v=2.63m/s (+115.1m/44s) [MASTERED_FROM_REST]
- **#02** (`04_front_handspring`, `24.0s`): [02/04] [03 04_front_handspring | spin=right_fwd h=high] v=3.14m/s (+131.7m/44s) [MASTERED_FROM_REST]
- **#03** (`05_upright_pirouette_run`, `24.0s`): [03/04] [04 05_upright_pirouette_run | spin=up_ccw h=high] v=1.48m/s (+64.7m/44s) [MASTERED_FROM_REST]
- **#04** (`06_breakdance_headspin`, `24.0s`): [04/04] [05 06_breakdance_headspin | spin=up_ccw h=any] v=1.14m/s (+49.2m/44s) [MASTERED_FROM_REST]

## `humanoid_mini_24cm_highlights.npz` (1 verified highlights | `configs/robots/humanoid_mini_24cm.xml`)
```bash
.venv/bin/python watch.py --playable milestones/highlights_by_body/humanoid_mini_24cm_highlights.npz
```
- **#01** (`01_upright_front_sprint`, `30.0s`): [01/01] [00 01_upright_front_sprint | spin=none h=high] v=0.39m/s (+5.2m/13s) [MASTERED_FROM_REST]

## `humanoid_lunar_lowg_highlights.npz` (14 verified highlights | `configs/robots/humanoid_lunar_lowg.xml`)
```bash
.venv/bin/python watch.py --playable milestones/highlights_by_body/humanoid_lunar_lowg_highlights.npz
```
- **#01** (`01_lunar_bound_front_high`, `30.0s`): [01/14] [00 01_lunar_bound_front_high | spin=none h=high] v=2.44m/s (+68.5m/30s) [MASTERED_FROM_REST]
- **#02** (`02_lunar_handstand_bound_high`, `30.0s`): [02/14] [01 02_lunar_handstand_bound_high | spin=none h=high] v=1.67m/s (+46.3m/30s) [MASTERED_FROM_REST]
- **#03** (`03_lunar_cartwheel_high`, `30.0s`): [03/14] [02 03_lunar_cartwheel_high | spin=right_fwd h=high] v=2.72m/s (+74.0m/30s) [MASTERED_FROM_REST]
- **#04** (`04_lunar_front_handspring_high`, `30.0s`): [04/14] [03 04_lunar_front_handspring_high | spin=right_fwd h=high] v=2.15m/s (+59.5m/30s) [MASTERED_FROM_REST]
- **#05** (`06_lunar_tornado_pirouette_high`, `30.0s`): [05/14] [05 06_lunar_tornado_pirouette_high | spin=up_ccw h=high] v=2.34m/s (+65.1m/30s) [MASTERED_FROM_REST]
- **#06** (`immortal_continuous_show`, `20.8s`): [06/14] [IMMORTAL CONTINUOUS ARENA] 20.8s Zero-Teleport Show (StandBy->Chase->Catch->Strike->Jump->Rise->Spin->Sprint)
- **#07** (`acrobatic_spin_or_flip`, `4.28s`): [07/14] [ACROBATIC_SPIN_OR_FLIP] AcrobaticRotation axis=2 rot=1997deg tailSpd=0.31m/s
- **#08** (`high_bounding_stride`, `4.04s`): [08/14] [HIGH_BOUNDING_STRIDE] HighBoundingRun dist=6.08m (1.52m/s) airTicks=89 endCoM=0.36m
- **#09** (`high_pirouette_spin`, `4.04s`): [09/14] [HIGH_PIROUETTE_SPIN] HighPirouette spin=1578deg meanElev=0.52m endCoM=0.46m tailSpd=0.31m/s
- **#10** (`fast_spin_tumble`, `4.04s`): [10/14] [FAST_SPIN_TUMBLE] FastSpinVault dist=3.78m rot=1982deg apexCoM=0.96m
- **#11** (`airborne_leap`, `4.28s`): [11/14] [AIRBORNE_LEAP] AirborneLeap air=2.36s clear=147.7cm apexCoM=1.82m endCoM=1.82m
- **#12** (`ballistic_catch`, `4.04s`): [12/14] [BALLISTIC_CATCH] BallisticCatch[r_foot] interceptErr=2.1cm holdErr=4.8cm endCoM=0.48m
- **#13** (`point_transition`, `3.48s`): [13/14] [POINT_TRANSITION] TransitionHold[l_hand] -> (+1.00,+0.04,+0.85m) in 3.44s
- **#14** (`hang_and_stand`, `2.28s`): [14/14] [HANG_AND_STAND] Hang&Stand[l_shin] partElev=0.59m bodyElev=0.26m (2.2s F=0)

## `humanoid_parkour_steps_highlights.npz` (16 verified highlights | `configs/robots/humanoid_parkour_steps.xml`)
```bash
.venv/bin/python watch.py --playable milestones/highlights_by_body/humanoid_parkour_steps_highlights.npz
```
- **#01** (`immortal_continuous_show`, `25.6s`): [01/16] [IMMORTAL CONTINUOUS ARENA] 25.6s Zero-Teleport Show (StandBy->Chase->Catch->Strike->Jump->Rise->Spin->Sprint)
- **#02** (`calm_precision`, `2.28s`): [02/16] [CALM_PRECISION STANDBY #1] bodyElev=0.55m con=5 | 3DDome=34.4% Burst=0.28L Emp=5.71b Stab=1.00 Pain=0.01
- **#03** (`high_pirouette_spin`, `4.04s`): [03/16] [HIGH_PIROUETTE_SPIN] HighPirouette spin=1445deg meanElev=0.49m endCoM=0.45m tailSpd=0.33m/s
- **#04** (`fast_spin_tumble`, `4.04s`): [04/16] [FAST_SPIN_TUMBLE] FastSpinVault dist=5.19m rot=871deg apexCoM=0.52m
- **#05** (`standing_upright_pirouette`, `4.04s`): [05/16] [STANDING_UPRIGHT_PIROUETTE] StandingPirouette spin=1005deg meanElev=0.54m endCoM=0.60m tailSpd=0.16m/s
- **#06** (`acrobatic_spin_or_flip`, `4.28s`): [06/16] [ACROBATIC_SPIN_OR_FLIP] AcrobaticRotation axis=2 rot=1112deg tailSpd=0.21m/s
- **#07** (`fast_locomotion`, `4.28s`): [07/16] [FAST_LOCOMOTION] FastLocomotion dist=6.73m (1.59m/s, endCoM=0.20m, F=0)
- **#08** (`aerial_flip_or_cartwheel`, `4.04s`): [08/16] [AERIAL_FLIP_OR_CARTWHEEL] FlipOrCartwheel flip=859deg airClear=24.4cm endCoM=0.16m
- **#09** (`high_bounding_stride`, `4.04s`): [09/16] [HIGH_BOUNDING_STRIDE] HighBoundingRun dist=4.19m (1.05m/s) airTicks=24 endCoM=0.42m
- **#10** (`ballistic_catch`, `4.04s`): [10/16] [BALLISTIC_CATCH] BallisticCatch[r_foot] interceptErr=0.2cm holdErr=1.0cm endCoM=0.56m
- **#11** (`strange_exotic_freeze`, `4.04s`): [11/16] [STRANGE_EXOTIC_FREEZE] ExoticFreeze con=3 novelty=1.03(>=0.32) endCoM=0.58m tailSpd=0.15m/s
- **#12** (`airborne_leap`, `4.28s`): [12/16] [AIRBORNE_LEAP] AirborneLeap air=0.44s clear=44.4cm apexCoM=0.74m endCoM=0.59m
- **#13** (`martial_strike`, `4.04s`): [13/16] [MARTIAL_STRIKE] MartialStrike[r_foot] impactSpd=2.43m/s err=0.4cm endCoM=0.51m
- **#14** (`extreme_stand_or_invert`, `4.28s`): [14/16] [EXTREME_STAND_OR_INVERT] UnassistedRise[head] part=0.04->1.27m top=1.27m CoM=0.85m (F=0)
- **#15** (`hang_and_stand`, `2.28s`): [15/16] [HANG_AND_STAND] Hang&Stand[r_shin] partElev=1.00m bodyElev=0.70m (2.2s F=0)
- **#16** (`point_transition`, `4.28s`): [16/16] [POINT_TRANSITION] TransitionHold[r_farm] -> (+0.37,+0.60,+0.81m) in 4.24s

## `humanoid_slope15_highlights.npz` (14 verified highlights | `configs/robots/humanoid_slope15.xml`)
```bash
.venv/bin/python watch.py --playable milestones/highlights_by_body/humanoid_slope15_highlights.npz
```
- **#01** (`immortal_continuous_show`, `20.8s`): [01/14] [IMMORTAL CONTINUOUS ARENA] 20.8s Zero-Teleport Show (StandBy->Chase->Catch->Strike->Jump->Rise->Spin->Sprint)
- **#02** (`fast_spin_tumble`, `4.04s`): [02/14] [FAST_SPIN_TUMBLE] FastSpinVault dist=7.83m rot=871deg apexCoM=0.49m
- **#03** (`high_bounding_stride`, `4.04s`): [03/14] [HIGH_BOUNDING_STRIDE] HighBoundingRun dist=7.52m (1.88m/s) airTicks=39 endCoM=0.68m
- **#04** (`high_pirouette_spin`, `4.04s`): [04/14] [HIGH_PIROUETTE_SPIN] HighPirouette spin=1369deg meanElev=0.48m endCoM=0.48m tailSpd=0.32m/s
- **#05** (`standing_upright_pirouette`, `4.04s`): [05/14] [STANDING_UPRIGHT_PIROUETTE] StandingPirouette spin=1075deg meanElev=0.55m endCoM=0.56m tailSpd=0.23m/s
- **#06** (`fast_locomotion`, `4.28s`): [06/14] [FAST_LOCOMOTION] FastLocomotion dist=7.88m (1.86m/s, endCoM=0.25m, F=0)
- **#07** (`aerial_flip_or_cartwheel`, `4.04s`): [07/14] [AERIAL_FLIP_OR_CARTWHEEL] FlipOrCartwheel flip=834deg airClear=25.6cm endCoM=0.44m
- **#08** (`acrobatic_spin_or_flip`, `4.28s`): [08/14] [ACROBATIC_SPIN_OR_FLIP] AcrobaticRotation axis=2 rot=946deg tailSpd=0.09m/s
- **#09** (`ballistic_catch`, `4.04s`): [09/14] [BALLISTIC_CATCH] BallisticCatch[head] interceptErr=1.8cm holdErr=4.8cm endCoM=0.52m
- **#10** (`airborne_leap`, `4.28s`): [10/14] [AIRBORNE_LEAP] AirborneLeap air=0.48s clear=49.0cm apexCoM=0.80m endCoM=0.46m
- **#11** (`martial_strike`, `4.04s`): [11/14] [MARTIAL_STRIKE] MartialStrike[r_shin] impactSpd=2.21m/s err=1.7cm endCoM=0.49m
- **#12** (`extreme_stand_or_invert`, `4.28s`): [12/14] [EXTREME_STAND_OR_INVERT] UnassistedRise[l_thigh] part=0.12->0.68m top=1.07m CoM=0.49m (F=0)
- **#13** (`point_transition`, `4.28s`): [13/14] [POINT_TRANSITION] TransitionHold[l_shin] -> (+0.69,+0.30,+0.44m) in 4.24s
- **#14** (`hang_and_stand`, `2.28s`): [14/14] [HANG_AND_STAND] Hang&Stand[r_foot] partElev=0.91m bodyElev=0.38m (2.2s F=0)

## `humanoid_zero_g_highlights.npz` (5 verified highlights | `configs/robots/humanoid_zero_g.xml`)
```bash
.venv/bin/python watch.py --playable milestones/highlights_by_body/humanoid_zero_g_highlights.npz
```
- **#01** (`immortal_continuous_show`, `20.8s`): [01/05] [IMMORTAL CONTINUOUS ARENA] 20.8s Zero-Teleport Show (StandBy->Chase->Catch->Strike->Jump->Rise->Spin->Sprint)
- **#02** (`airborne_leap`, `4.28s`): [02/05] [AIRBORNE_LEAP] AirborneLeap air=4.24s clear=36.3cm apexCoM=0.49m endCoM=0.48m
- **#03** (`strange_exotic_freeze`, `4.04s`): [03/05] [STRANGE_EXOTIC_FREEZE] ExoticFreeze con=0 novelty=1.24(>=0.18) endCoM=0.48m tailSpd=0.07m/s
- **#04** (`acrobatic_spin_or_flip`, `4.28s`): [04/05] [ACROBATIC_SPIN_OR_FLIP] AcrobaticRotation axis=2 rot=402deg tailSpd=0.23m/s
- **#05** (`hang_and_stand`, `2.28s`): [05/05] [HANG_AND_STAND] Hang&Stand[torso] partElev=0.39m bodyElev=0.52m (2.2s F=0)

## `unitree_h1_highlights.npz` (10 verified highlights | `configs/robots/unitree_h1.xml`)
```bash
.venv/bin/python watch.py --playable milestones/highlights_by_body/unitree_h1_highlights.npz
```
- **#01** (`01_upright_front_high`, `30.0s`): [01/10] [01_upright_front_high | spin=none h=high] v=5.55m/s (+161.5m/30s) [MASTERED_FROM_REST]
- **#02** (`02_upright_back_high`, `30.0s`): [02/10] [02_upright_back_high | spin=none h=high] v=2.98m/s (+87.9m/30s) [MASTERED_FROM_REST]
- **#03** (`03_upright_left_high`, `30.0s`): [03/10] [03_upright_left_high | spin=none h=high] v=2.82m/s (+82.6m/30s) [MASTERED_FROM_REST]
- **#04** (`04_upright_right_high`, `30.0s`): [04/10] [04_upright_right_high | spin=none h=high] v=3.64m/s (+106.6m/30s) [MASTERED_FROM_REST]
- **#05** (`05_up_axis_pure_spin`, `30.0s`): [05/10] [05_up_axis_pure_spin | spin=up_ccw h=high] omega=14.62rad/s (+69.1 revs/30s) [MASTERED_FROM_REST]
- **#06** (`06_up_axis_spin_walk`, `30.0s`): [06/10] [06_up_axis_spin_walk | spin=up_ccw h=high] v=2.36m/s (+68.0m/30s) | 6.94rad/s (+32.1 revs) [MASTERED_FROM_REST]
- **#07** (`07_right_axis_logroll`, `30.0s`): [07/10] [07_right_axis_logroll | spin=right_fwd h=any] v=1.24m/s (+36.6m/30s) | 5.77rad/s (+27.0 revs) [MASTERED_FROM_REST]
- **#08** (`08_right_axis_somersault`, `30.0s`): [08/10] [08_right_axis_somersault | spin=right_fwd h=any] v=1.12m/s (+33.0m/30s) | 1.62rad/s (+3.7 somersaults) [MASTERED_FROM_REST]
- **#09** (`09_jump_highest_point`, `8.0s`): [09/10] [01_highest_point] peak=2.416 m (+0.620 m above stand, at t=0.36s)
- **#10** (`10_jump_highest_com`, `8.0s`): [10/10] [02_highest_com] peak=1.510 m (+0.502 m CoM leap, 1.227 m clearance, at t=0.48s)

## `microduck_highlights.npz` (10 verified highlights | `configs/robots/microduck.xml`)
```bash
.venv/bin/python watch.py --playable milestones/highlights_by_body/microduck_highlights.npz
```
- **#01** (`01_upright_front_high`, `30.0s`): [01/10] [01_upright_front_high | spin=none h=high] v=0.28m/s (+8.5m/30s) [MASTERED_FROM_REST]
- **#02** (`02_upright_left_high`, `30.0s`): [02/10] [02_upright_left_high | spin=none h=high] v=0.72m/s (+21.3m/30s) [MASTERED_FROM_REST]
- **#03** (`03_upright_right_high`, `30.0s`): [03/10] [03_upright_right_high | spin=none h=high] v=0.74m/s (+22.0m/30s) [MASTERED_FROM_REST]
- **#04** (`04_upside_down_front_low`, `30.0s`): [04/10] [04_upside_down_front_low | spin=none h=low] v=0.36m/s (+10.8m/30s) [MASTERED_FROM_REST]
- **#05** (`05_up_axis_pure_spin`, `30.0s`): [05/10] [05_up_axis_pure_spin | spin=up_ccw h=high] omega=7.80rad/s (+37.3 revs/30s) [MASTERED_FROM_REST]
- **#06** (`06_up_axis_spin_walk`, `30.0s`): [06/10] [06_up_axis_spin_walk | spin=up_ccw h=high] v=0.72m/s (+21.4m/30s) | 9.50rad/s (+45.1 revs) [MASTERED_FROM_REST]
- **#07** (`07_right_axis_logroll`, `30.0s`): [07/10] [07_right_axis_logroll | spin=right_fwd h=any] v=0.45m/s (+13.5m/30s) | 6.87rad/s (+32.6 revs) [MASTERED_FROM_REST]
- **#08** (`08_jump_lowest_point`, `8.0s`): [08/10] [03_highest_lowest_point] peak=0.070 m airborne clearance (t_air=0.136s, at t=0.32s)
- **#09** (`09_jump_highest_point`, `8.0s`): [09/10] [01_highest_point] peak=0.339 m (+7.2 cm above stand, at t=0.24s)
- **#10** (`10_jump_highest_com`, `8.0s`): [10/10] [02_highest_com] peak=0.187 m (+5.5 cm CoM rise, at t=0.40s)

## `microduck_5key_controller_highlights.npz` (5 verified zero-reset controller demos | `configs/robots/microduck.xml`)
```bash
# Interactive live 5-key controller (Up=Fwd, Down=Stop/Ready, Left=+45 deg, Right=-45 deg, 0=Knockdown):
.venv/bin/python play_controller.py --controller milestones/controllers/microduck_poc_controller.pt
# Or replay recorded showcase clips:
.venv/bin/python watch.py --playable milestones/highlights_by_body/microduck_5key_controller_highlights.npz
```
- **#01** (`01_continuous_5key_and_knockdowns`, `46.0s`): [01/05 46s ZERO-RESET 5-KEY + 2x 2.4xBW KNOCKDOWNS] footOnly=95.7% | v_walk=0.25m/s | v_stop=0.03m/s
- **#02** (`02_self_right_prone_face_down`, `7.0s`): [02/05 SELF-RIGHT prone_face_down] [RECOVERED_TO_2_FEET] footOnly=93.7% | v_stop=0.02m/s
- **#03** (`03_self_right_supine_on_back`, `7.0s`): [03/05 SELF-RIGHT supine_on_back] [RECOVERED_TO_2_FEET] footOnly=85.1% | v_stop=0.02m/s
- **#04** (`04_self_right_right_side_fall`, `7.0s`): [04/05 SELF-RIGHT right_side_fall] [RECOVERED_TO_2_FEET] footOnly=91.4% | v_stop=0.01m/s
- **#05** (`05_self_right_left_side_fall`, `7.0s`): [05/05 SELF-RIGHT left_side_fall] [RECOVERED_TO_2_FEET] footOnly=92.0% | v_stop=0.02m/s
