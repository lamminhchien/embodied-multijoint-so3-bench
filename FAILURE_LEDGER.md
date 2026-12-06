# Failure Ledger (Verified Physics & Infrastructure Incidents)

1. **Dense Reward Shaping Fling Trap**: Dense velocity/proximity shaping induced high-frequency joint oscillation and ballistic flinging (`clearance_y > 6.0`). *Fix*: Removed dense shaping; switched to sparse event-driven progress with hard-landing and jerk penalties.
2. **Six-Limb Load Imbalance on Rubble**: Policies converged to dragging 2-3 legs while lifting others, yielding low `active_legs_mean`. *Fix*: Added explicit `leg_duty_min_pct` monitoring and contact-balance constraints.
3. **CPU-GPU Sync Bottleneck at 60 Hz**: Calling `.any()` or `.item()` inside inner physics substeps stalled CUDA streams. *Fix*: Kept all substep math in pure GPU tensors and wrapped rollout evaluation in `torch.inference_mode()`.
4. **Checkpoint Resume State Drift**: Resuming rollouts without restoring exact PRNG/pose buffers caused non-zero trajectory divergence. *Fix*: Enforced `test_seed_reproducibility` (`drift <= 1e-6`) before long-horizon runs.
5. **Non-Zero Severed-Limb Torque Clamp**: Clamping motor torque without masking disabled joints allowed residual torque (`> 0`) on severed limbs. *Fix*: Applied `joint_enabled` mask directly to both torque caps and final `tau_motor`, verified by `test_limb_severance_torque_zero`.
