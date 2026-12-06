# Benchmark Protocol (26-DOF SO(3) Embodied Physics)

## 1. Morphological & State Specification
- **Kinematics**: 6 legs x 4 DOFs (`roll`, `psi` yaw, `alpha` femur pitch, `beta` tibia pitch) + 2 spine yaw DOFs = **26 DOFs**.
- **Observation Space**:
  - `body_tok` (`28D`): body-frame gravity, linear/angular velocity, normalized terrain clearance, goal unit vector, gait phase `(sin, cos)`, energy, nearest-target distance, and angular momentum buffer.
  - `seg_tok` (`26 x 24D`): per-segment relative position/velocity, local forward/up axes, `sin/cos(theta)`, joint velocity, limit ratio, PD load, power, contact flag, local contact normal, and normalized chain position.
- **Physics Integration**: `dt = 1/60 s` (`substeps = 2`, `sub_dt = 1/120 s`), Coulomb friction (`mu = 2.0` foot tips, `1.65` belly), Gram-Schmidt orthonormalized `SO(3)` rotation.

## 2. Procedural Seamless Terrain
- `env/terrain_gen.py` generates a `321 x 321` heightfield (`4 x 4` chunks, `80` segments/chunk) with multi-frequency hills, rotated rubble blocks, Laplacian smoothing, and global-grid boundary averaging (`seam_err == 0.0`).
- `StaticMapSO3Env.query_heightfield` performs `O(1)` bilinear interpolation and finite-difference normal computation with 0 transcendental operations.

## 3. Evaluation Metrics & Invariants
- `nan_count`: Total steps with non-finite state (`== 0` required).
- `fling_air_pct`: Percentage of env-steps with `clearance_y > 6.0`.
- `active_legs_mean` & `leg_duty_min_pct`: Mean simultaneous foot contacts and minimum per-leg duty cycle.
- `limb_severance_recovery_pct`: Upright survival rate after severing leg 0 (`tau_motor == 0.0` enforced).
- `mirror_parity_err`: Max action discrepancy under sagittal (`YZ`) reflection (`<= 1e-6` required).
