# Milestone: Natural Capability Discovery & Immortal Closed-Loop Control (v2)

Full architecture, pain/fatigue/noise study, information-theoretic Stand-By empowerment analysis, arbitrary `.xml` morphology support, and plain-English explanation:
see [`../../NATURAL_CAPABILITY_DISCOVERY.md`](../../NATURAL_CAPABILITY_DISCOVERY.md).

## Play Out of the Box

```bash
# 1) Immortal Zero-Reset Live 3D Arena (AUTO-DIRECTOR [0] + interactive keyboard [1..9, M, N])
.venv/bin/python play_immortal_arena.py --checkpoint milestones/natural_capability_discovery_v2/humanoid_neck_r8_policy.pt

# 2) Recorded 25s continuous zero-reset Immortal Arena showcase (4 mm ballistic catch + airborne headspring to 0.65 m 2-foot stand!)
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/immortal_arena_showcase.npz

# 3) Pain+Fatigue+Noise Hardened Closed-Loop Policy on humanoid_neck (Round 8: 1.96 cm fp64 median error, 10/27 elevated 3.0s balance)
.venv/bin/python watch_hang_rl.py --checkpoint milestones/natural_capability_discovery_v2/humanoid_neck_r8_policy.pt
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/humanoid_r8_discovered_skills.npz
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/humanoid_r8_live_policy.npz

# 4) Combinatorial Multi-Axis Tricks (1283 deg breakdance headspin -> vertical headstand, 777 deg flips, 5.32 m FastSpinVault, HighBoundingRun)
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/combinatorial_tricks_playable.npz

# 5) Natural Stand-By / Empowerment Posture Hierarchy (Calm 2-foot Ready -> Noisy 3-point Sprinter Crouch -> Storm 4/5-point Braced)
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/standby_empowerment_playable.npz

# 6) Arbitrary User .xml Robot Generality: Custom 4-Legged Scorpion + 3-Segment Tail (1.19 m front-claw vertical handstands!)
.venv/bin/python watch_hang_rl.py --checkpoint milestones/natural_capability_discovery_v2/scorpion_quad_policy.pt
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v2/scorpion_discovered_skills.npz
```
