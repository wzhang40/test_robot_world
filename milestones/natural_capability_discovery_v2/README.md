# Milestone: Natural Capability Discovery & Immortal Closed-Loop Control (v2 — Unified 14-Category Engine)

Full architecture, pain/fatigue/noise study, information-theoretic Stand-By empowerment analysis across 3 morphologies, arbitrary `.xml` morphology support, and plain-English explanation:
see [`../../NATURAL_CAPABILITY_DISCOVERY.md`](../../NATURAL_CAPABILITY_DISCOVERY.md).

## Play Out of the Box

```bash
# 1) Immortal Zero-Reset Live 3D Arena — Humanoid R16 (407M steps, 358 skills, 41/75=54.7% elev 3s balance!) or Custom Scorpion (AUTO-DIRECTOR [0] + keyboard [1..9, K, M, N])
.venv/bin/python play_immortal_arena.py --checkpoint milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt
.venv/bin/python play_immortal_arena.py --checkpoint milestones/natural_capability_discovery_v2/scorpion_quad_policy.pt

# 2) Recorded Continuous Zero-Reset Immortal Arena & External Attack-Recovery Showcases (4 mm hand catch + headspring; 4/4 recoveries up to 3.8 m/s tackle!)
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/immortal_arena_showcase.npz
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/attack_recovery_showcase.npz
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/immortal_arena_r11_showcase.npz
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/scorpion_immortal_arena_showcase.npz

# 3) Unified 14/14-Category Pain+Fatigue+Noise Hardened Humanoid R16 Policy & 358 Skills (1306 deg standing pirouette, 806 deg 46cm flip, 77.8 cm handspring, 4.93 m/s flying kick, 41/75 elev 3.0s balance)
.venv/bin/python watch_hang_rl.py --checkpoint milestones/natural_capability_discovery_v2/humanoid_neck_r16_policy.pt
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/humanoid_r16_discovered_skills.npz
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/humanoid_r16_live_policy.npz
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/combinatorial_tricks_playable.npz

# 4) Natural Stand-By / Empowerment Posture Hierarchies (Humanoid, Custom Quadruped-Scorpion & Limbless Snake)
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/standby_empowerment_playable.npz
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/scorpion_standby_empowerment_playable.npz
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/snake_standby_empowerment_playable.npz

# 5) Custom User .xml Robot #1 at NAIVE_FULL (custom_robots/scorpion_quad.xml: 3.29 m/s stinger tail strike, 2088 deg pirouette, 1.19 m claw handstand!)
.venv/bin/python watch_hang_rl.py --checkpoint milestones/natural_capability_discovery_v2/scorpion_quad_policy.pt
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/scorpion_discovered_skills.npz

# 6) Custom User .xml Robot #2 at NAIVE_FULL (custom_robots/triped_alien.xml: C3 radial alien triped — 1-leg 112% L stand, 11 mm mid-air catch, 74 cm pogo jump!)
.venv/bin/python play_immortal_arena.py --checkpoint milestones/natural_capability_discovery_v2/triped_alien_policy.pt
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/triped_immortal_arena_showcase.npz
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/triped_discovered_skills.npz
# 7) Limbless Snake (Unified 14-Category Round 5: 3.85 m/s viper strike, 1847 deg cobra pirouette, 2.4 cm catch & Zero-Reset Immortal Arena!)
.venv/bin/python play_immortal_arena.py --checkpoint milestones/natural_capability_discovery_v2/snake_r5_policy.pt
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/snake_immortal_arena_showcase.npz
# 8) World Generality — Lunar 1/6g Moon Gravity (2.36s 1.48m Lunar flight, 7.99m Apollo bounding!) & 15-deg Mountain Slope (1075 deg slope pirouette, 1.3cm uphill hand catch!)
.venv/bin/python play_immortal_arena.py --checkpoint milestones/natural_capability_discovery_v2/humanoid_lunar_policy.pt
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/lunar_discovered_skills.npz
.venv/bin/python play_immortal_arena.py --checkpoint milestones/natural_capability_discovery_v2/humanoid_slope15_policy.pt
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/slope15_discovered_skills.npz

# 9) Deep-Space 0-g Weightlessness (Falling-Cat 402 deg zero-angular-momentum self-rotation & 3.1 cm 0-g projectile catch!)
.venv/bin/python play_immortal_arena.py --checkpoint milestones/natural_capability_discovery_v2/humanoid_zerog_policy.pt
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/zerog_discovered_skills.npz

# 10) 3D Stepped Parkour / Bouldering Pedestal World at NAIVE_FULL (supine-to-staircase climb CoM=0.85m, staircase headstands, inverted foot-juggle catch, storm wall shelter!)
.venv/bin/python play_immortal_arena.py --checkpoint milestones/natural_capability_discovery_v2/humanoid_parkour_r8_policy.pt
.venv/bin/python watch_hang_rl.py --checkpoint milestones/natural_capability_discovery_v2/humanoid_parkour_r8_policy.pt
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/parkour_discovered_skills.npz
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/parkour_standby_empowerment_playable.npz
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/parkour_immortal_arena_showcase.npz
```
