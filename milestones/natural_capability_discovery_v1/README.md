# Milestone: Natural Capability Discovery & Closed-Loop SE(3) Control (v1)

Full technical design, parameter derivations, thermodynamic work-energy verification, and visual audit notes:
see [`../../NATURAL_CAPABILITY_DISCOVERY.md`](../../NATURAL_CAPABILITY_DISCOVERY.md).

## Play Out of the Box

```bash
# 1) Live closed-loop SE(3) neural policy on humanoid_neck (15 geoms, NAIVE_FULL)
.venv/bin/python watch_hang_rl.py --checkpoint milestones/natural_capability_discovery_v1/humanoid_neck_policy.pt

# 2) Discovered unassisted (xfrc_applied === 0) extreme moves on humanoid_neck
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v1/humanoid_discovered_skills.npz

# 3) Closed-loop neural policy evaluation clips on humanoid_neck (fp64 CPU, F_ext = 0)
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v1/humanoid_live_policy.npz

# 4) Unmodified cross-morphology verification on snake (9 geoms, vertical head-tip & tail-tip balances)
.venv/bin/python watch_hang_rl.py --checkpoint milestones/natural_capability_discovery_v1/snake_policy.pt
.venv/bin/python watch.py --playable milestones/natural_capability_discovery_v1/snake_discovered_skills.npz
```
