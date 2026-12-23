# Milestone `v5-weak-neck-bipedal-stand`

Frozen, immediately playable snapshot of the **240M-step 18-DOF Weak-Neck + Universal Normal-Pain + Continuous-Precision Excitement Tutor (`v5`)** experiment (`0` body-name string heuristics, `0` episode resets, trained 100% from scratch in `67.0 min`).

## Replay & Live Interaction Commands (Works Out-of-the-Box After `git clone`)

```bash
# 1. Interact live in 3D MuJoCo with the trained 18-DOF weak-neck robot & Tutor AI (push/trip with Ctrl+Right-drag!):
.venv/bin/python watch.py --checkpoint milestones/v5_weak_neck_bipedal_stand/policy_v5.pt
.venv/bin/python watch.py --checkpoint milestones/v5_weak_neck_bipedal_stand/policy_v5.pt --explore

# 2. Replay all 44 automatically archived 3D training highlights (Birth #0 -> 1.00m Upright Bipedal Stand, 0N head load):
.venv/bin/python watch.py --playable milestones/v5_weak_neck_bipedal_stand/highlights.npz --chronological

# 3. Replay the 4 deterministic 0-teleport evaluation trajectories from flat supine Birth #0:
.venv/bin/python watch.py --playable milestones/v5_weak_neck_bipedal_stand/playable_trajectories.npz
```
