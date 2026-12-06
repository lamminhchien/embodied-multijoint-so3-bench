"""GPU-accelerated 26-DOF Multi-Joint SO(3) Rigid-Body + OBB/Heightfield Environment.

Features:
- Pure Coulomb friction and normal contact forces (no artificial propulsion).
- 26-DOF hexapod morphology (6 legs x 4 joints + 2 spine yaw joints).
- O(1) bilinear heightfield lookup with finite-difference surface normals.
- Gram-Schmidt orthonormalized SO(3) rotation integration at dt = 1/60 s.
- Limb-severance torque-zeroing support for morphological fault-tolerance benchmarks.
"""
from __future__ import annotations

import json
import math
import os

import torch

DEFAULT_ARENA_BOXES = [
    {"name": "ArenaBridge", "center": [0.0, 0.0, -70.0], "size": [18.0, 2.0, 20.0], "right": [1.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "look": [0.0, 0.0, 1.0], "friction": 0.7},
    {"name": "ArenaFloor", "center": [0.0, 0.0, -140.0], "size": [100.0, 2.0, 120.0], "right": [1.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "look": [0.0, 0.0, 1.0], "friction": 0.85},
    {"name": "LowStep_06", "center": [0.0, 1.3, -130.0], "size": [28.0, 0.6, 5.0], "right": [1.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "look": [0.0, 0.0, 1.0], "friction": 0.85},
    {"name": "MediumStep_12", "center": [0.0, 1.6, -146.0], "size": [28.0, 1.2, 6.0], "right": [1.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0], "look": [0.0, 0.0, 1.0], "friction": 0.85},
    {"name": "WallClimbRamp_45", "center": [-26.0, 6.8, -135.0], "size": [12.0, 1.2, 18.0], "right": [1.0, 0.0, 0.0], "up": [0.0, 0.7071, -0.7071], "look": [0.0, 0.7071, 0.7071], "friction": 0.9},
]

MORPHOLOGY_PRESETS: dict[str, dict[str, float]] = {
    "heavy": {"coxa_len": 1.10, "femur_len": 2.20, "tibia_len": 2.70, "mass_scale": 1.35, "torque_scale": 1.40},
    "long_limb": {"coxa_len": 1.50, "femur_len": 4.00, "tibia_len": 5.00, "mass_scale": 0.80, "torque_scale": 1.05},
    "compact": {"coxa_len": 0.90, "femur_len": 1.80, "tibia_len": 2.20, "mass_scale": 1.00, "torque_scale": 1.15},
}


class StaticMapSO3Env:
    def __init__(
        self,
        num_envs: int = 128,
        dt: float = 1.0 / 60.0,
        substeps: int = 2,
        snapshot_path: str | None = None,
        device: torch.device | str = "cuda",
        use_morphological_physics: bool = True,
        obs_body_dim: int = 28,
        conserve_flywheel: bool = True,
        randomize_yaw: bool = False,
        spawn_standing_pose: bool = True,
        torque_scale: float = 1.0,
        domain_rand: bool = False,
        morphology: str = "default",
        heightfield_path: str | None = None,
        heightfield_data: dict | None = None,
        auto_reset: bool = True,
    ):
        self.num_envs = num_envs
        self.dt = float(dt)
        self.substeps = max(1, int(substeps))
        self.sub_dt = self.dt / self.substeps
        self.device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.use_morphological_physics = use_morphological_physics
        self.obs_body_dim = obs_body_dim
        self.conserve_flywheel = conserve_flywheel
        self.randomize_yaw = randomize_yaw
        self.spawn_standing_pose = spawn_standing_pose
        self.torque_scale = float(torque_scale)
        self.domain_rand = bool(domain_rand)
        self.auto_reset = bool(auto_reset)

        self.hf_grid: torch.Tensor | None = None
        self.hf_seam_err: float = 0.0
        if heightfield_data is not None:
            self.load_heightfield_dict(heightfield_data)
        elif heightfield_path is not None:
            with open(heightfield_path, "r", encoding="utf-8") as f_hf:
                self.load_heightfield_dict(json.load(f_hf))

        self.num_legs = 6
        self.num_joints = 26
        self.morphology = morphology
        if morphology in MORPHOLOGY_PRESETS:
            preset = MORPHOLOGY_PRESETS[morphology]
            self.coxa_len = float(preset["coxa_len"])
            self.femur_len = float(preset["femur_len"])
            self.tibia_len = float(preset["tibia_len"])
            self.mass_scale = float(preset["mass_scale"])
            self.torque_scale *= float(preset["torque_scale"])
            self.dp_norm = self.coxa_len + self.femur_len + self.tibia_len
        else:
            self.coxa_len = 1.4
            self.femur_len = 3.2
            self.tibia_len = 4.0
            self.mass_scale = 1.0
            self.dp_norm = 4.0
        self.gravity = 196.2

        anchors = [
            [-2.1, -0.2, -2.0], [2.1, -0.2, -2.0],
            [-2.1, -0.2, 0.0],  [2.1, -0.2, 0.0],
            [-2.1, -0.2, 2.0],  [2.1, -0.2, 2.0],
        ]
        self.leg_anchors = torch.tensor(anchors, dtype=torch.float32, device=self.device)
        self.side_signs = torch.tensor([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0], dtype=torch.float32, device=self.device)

        min_degs, max_degs, s_norms, g_ids = [], [], [], []
        for l in range(6):
            min_degs.extend([-85.0, -95.0, -95.0, -140.0])
            max_degs.extend([85.0, 95.0, 95.0, 65.0])
            s_norms.extend([0.0, 0.33, 0.66, 1.0])
            g_ids.extend([l] * 4)
        min_degs.extend([-45.0, -45.0])
        max_degs.extend([45.0, 45.0])
        s_norms.extend([0.0, 1.0])
        g_ids.extend([6, 7])

        self.joint_min = torch.tensor(min_degs, dtype=torch.float32, device=self.device)
        self.joint_max = torch.tensor(max_degs, dtype=torch.float32, device=self.device)
        self.s_norm = torch.tensor(s_norms, dtype=torch.float32, device=self.device)
        self.ganglion_ids = torch.tensor(g_ids, dtype=torch.long, device=self.device)
        self.role_ids = torch.tensor([0, 1, 2, 3] * 6 + [4, 4], dtype=torch.long, device=self.device)

        self.box_center = torch.zeros((1, 3), device=self.device)
        self.box_half = torch.ones((1, 3), device=self.device)
        self.box_axes = torch.eye(3, device=self.device).unsqueeze(0)
        self.box_friction = torch.tensor([0.85], device=self.device)
        self.star_bounds = {"min_x": -56.0, "max_x": 56.0, "min_z": -355.0, "max_z": -92.0}
        self.load_map_snapshot(snapshot_path)

        b = num_envs
        self.pos = torch.zeros((b, 3), device=self.device)
        self.vel = torch.zeros((b, 3), device=self.device)
        self.rot = torch.eye(3, device=self.device).unsqueeze(0).expand(b, 3, 3).clone()
        self.ang_vel = torch.zeros((b, 3), device=self.device)

        self.joint_angles = torch.zeros((b, self.num_joints), device=self.device)
        self.joint_vels = torch.zeros((b, self.num_joints), device=self.device)
        self.last_targets = torch.zeros((b, self.num_joints), device=self.device)
        self.prev_cmd_vel = torch.zeros((b, self.num_joints), device=self.device)
        self.joint_enabled = torch.ones((b, self.num_joints), dtype=torch.float32, device=self.device)
        self.last_tau_motor = torch.zeros((b, self.num_joints), dtype=torch.float32, device=self.device)

        self.seg_contacts = torch.zeros((b, self.num_joints), device=self.device)
        self.seg_normals_world = torch.zeros((b, self.num_joints, 3), device=self.device)
        self.seg_normals_world[:, :, 1] = 1.0
        self.seg_pos_world = torch.zeros((b, self.num_joints, 3), device=self.device)
        self.seg_vel_world = torch.zeros((b, self.num_joints, 3), device=self.device)

        self.star_count = 12
        self.star_radius = 1.65
        self.min_spawn_to_star = 18.0
        self.max_spawn_to_star = 240.0
        self.gyro_mode = "PA1_Vestibular360"
        self.stars_pos = torch.zeros((b, self.star_count, 3), device=self.device)
        self.stars_active = torch.ones((b, self.star_count), dtype=torch.bool, device=self.device)
        self.energy = torch.full((b,), 100.0, device=self.device)
        self.prev_star_dist = torch.zeros(b, device=self.device)
        self.best_star_dist = torch.zeros(b, device=self.device)
        self.stuck_timer = torch.zeros(b, device=self.device)
        self.stuck_anchor = torch.zeros((b, 3), device=self.device)
        self.phase = torch.zeros(b, device=self.device)
        self._seg_pts_valid = False
        self.wheel_L = torch.zeros((b, 3), device=self.device)
        self.wheel_L_max = 35.0

        seg_m_list = [1.1473, 0.3630, 0.3630, 0.9420] * 6 + [2.7327, 3.5066]
        self._seg_masses = torch.tensor(seg_m_list, dtype=torch.float32, device=self.device)
        self._body_mass = 13.5828
        self._total_mass = self._body_mass + float(self._seg_masses.sum().item())
        self._body_inertia_diag = torch.tensor([51.52, 69.27, 22.18], dtype=torch.float32, device=self.device)
        self._base_inertia = 55.0

        cap_list = [2600.0, 6500.0, 22000.0, 18000.0] * 6 + [6000.0, 6000.0]
        self._joint_torque_caps = torch.tensor(cap_list, dtype=torch.float32, device=self.device) * self.torque_scale
        arm_list = [2.4, 4.5, 7.5, 4.8] * 6 + [6.5, 7.5]
        self._joint_inertia = torch.tensor(arm_list, dtype=torch.float32, device=self.device)
        self._pd_kp_deg = 0.28 * (180.0 / math.pi)
        self._pd_kd_deg = 0.003 * (180.0 / math.pi)
        self._pd_max_deg_s = 12.0 * (180.0 / math.pi)

        spawn_pose_list = [
            0.0, -32.0, 35.72, -118.51,
            0.0,  32.0, 35.72, -118.51,
            0.0,   0.0, 35.72, -118.51,
            0.0,   0.0, 35.72, -118.51,
            0.0,  32.0, 35.72, -118.51,
            0.0, -32.0, 35.72, -118.51,
            0.0,   0.0,
        ]
        self._spawn_pose = torch.tensor(spawn_pose_list, dtype=torch.float32, device=self.device)

        body_pts_local = [[0.0, 0.0, 0.0]]
        for sx in (-1.90, 1.90):
            for sy in (-0.50, 0.50):
                for sz in (-3.10, 3.10):
                    body_pts_local.append([sx, sy, sz])
        self._body_pts_local = torch.tensor(body_pts_local, dtype=torch.float32, device=self.device)

        mu_35 = torch.full((self.num_joints + 9,), 0.35, device=self.device)
        kt_35 = torch.full((self.num_joints + 9,), 420.0, device=self.device)
        mu_35[3:24:4] = 2.00
        kt_35[3:24:4] = 720.0
        mu_35[24:] = 1.65
        kt_35[24:] = 580.0
        self._mu_35 = mu_35
        self._kt_35 = kt_35
        is_foot_35 = torch.zeros((self.num_joints + 9,), dtype=torch.bool, device=self.device)
        is_foot_35[3:24:4] = True
        self._is_foot_35 = is_foot_35
        self._is_belly_35 = torch.zeros((self.num_joints + 9,), dtype=torch.bool, device=self.device)
        self._is_belly_35[24:] = True

        seg_r = torch.full((self.num_joints,), 0.36, device=self.device)
        seg_r[3:24:4] = 0.45
        seg_r[24:] = 0.62
        body_r = torch.tensor([0.70] + [0.20] * 8, dtype=torch.float32, device=self.device)
        self._all_radii_35 = torch.cat([seg_r, body_r], dim=0)
        self._pa3_min = torch.tensor([-85.0, -65.0, -85.0], device=self.device)
        self._pa3_max = torch.tensor([85.0, 65.0, 85.0], device=self.device)
        self._g_world_down = torch.tensor([[0.0, -1.0, 0.0]], device=self.device).expand(b, 3).unsqueeze(-1)
        self._ones_k = torch.ones((b, self.num_joints), device=self.device)
        self._zeros_cmg = torch.zeros((b, 3), device=self.device)
        self._dr_fric_scale = torch.ones((b, 1), device=self.device)
        self._dr_torque_scale = torch.ones((b, 1), device=self.device)

    def load_heightfield_dict(self, hf_data: dict) -> None:
        nx, ny = int(hf_data["grid"][0]), int(hf_data["grid"][1])
        w_w, w_h = float(hf_data["world_size"][0]), float(hf_data["world_size"][1])
        self.hf_nx = nx
        self.hf_ny = ny
        self.hf_world_w = w_w
        self.hf_world_h = w_h
        self.hf_dx = w_w / float(nx - 1)
        self.hf_dz = w_h / float(ny - 1)
        self.hf_seam_err = float(hf_data.get("seam_err", 0.0))
        self.hf_grid = torch.tensor(hf_data["heights"], dtype=torch.float32, device=self.device).view(ny, nx)

    def set_severed_legs(self, leg_indices: list[int], env_mask: torch.Tensor | None = None) -> None:
        """Disable motor torques on specified leg indices (0..5) by zeroing joint_enabled."""
        if env_mask is None:
            for l in leg_indices:
                self.joint_enabled[:, 4 * l : 4 * l + 4] = 0.0
        else:
            for l in leg_indices:
                self.joint_enabled[env_mask, 4 * l : 4 * l + 4] = 0.0

    def load_map_snapshot(self, snapshot_path: str | None = None) -> int:
        boxes = DEFAULT_ARENA_BOXES
        if snapshot_path and os.path.exists(snapshot_path):
            try:
                with open(snapshot_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data.get("boxes"), list) and len(data["boxes"]) > 0:
                    boxes = data["boxes"]
                if isinstance(data.get("arena_bounds"), dict):
                    ab = data["arena_bounds"]
                    self.star_bounds = {
                        "min_x": min(float(ab.get("min_x", -56.0)), -56.0),
                        "max_x": max(float(ab.get("max_x", 56.0)), 56.0),
                        "min_z": min(float(ab.get("min_z", -355.0)), -355.0),
                        "max_z": max(float(ab.get("max_z", -92.0)), -92.0),
                    }
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                print(f"[StaticMapSO3Env] Snapshot fallback: {exc}")

        centers, halves, axes, frics = [], [], [], []
        for bx in boxes:
            centers.append(bx["center"])
            sz = bx["size"]
            halves.append([max(0.05, sz[0] * 0.5), max(0.05, sz[1] * 0.5), max(0.05, sz[2] * 0.5)])
            r = torch.tensor(bx["right"], dtype=torch.float32)
            u = torch.tensor(bx["up"], dtype=torch.float32)
            l = torch.tensor(bx["look"], dtype=torch.float32)
            mat = torch.stack([r / r.norm().clamp(min=1e-5), u / u.norm().clamp(min=1e-5), l / l.norm().clamp(min=1e-5)], dim=-1)
            axes.append(mat)
            frics.append(float(bx.get("friction", 0.8)))

        self.box_center = torch.tensor(centers, dtype=torch.float32, device=self.device)
        self.box_half = torch.tensor(halves, dtype=torch.float32, device=self.device)
        self.box_axes = torch.stack(axes, dim=0).to(self.device)
        self.box_friction = torch.tensor(frics, dtype=torch.float32, device=self.device)
        return len(boxes)

    def _estimate_surface_y(self, xs: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        probes = torch.stack([xs, torch.full_like(xs, 1.0), zs], dim=-1)
        rel_xz = probes.unsqueeze(2) - self.box_center.view(1, 1, -1, 3)
        box_y_top = self.box_center[:, 1] + self.box_half[:, 1]
        valid_floor = (box_y_top <= 20.0).view(1, 1, -1)
        in_x = torch.abs(rel_xz[:, :, :, 0]) <= (self.box_half[:, 0].view(1, 1, -1) + 1.0)
        in_z = torch.abs(rel_xz[:, :, :, 2]) <= (self.box_half[:, 2].view(1, 1, -1) + 1.0)
        hit = valid_floor & in_x & in_z
        cand_y = torch.where(hit, box_y_top.view(1, 1, -1), torch.full_like(rel_xz[:, :, :, 1], 1.0))
        return cand_y.max(dim=-1).values

    def _spawn_stars(self, mask: torch.Tensor) -> None:
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        n = idx.numel()
        if n == 0:
            return
        bx = self.star_bounds
        xs = torch.empty((n, self.star_count), device=self.device)
        zs = torch.empty((n, self.star_count), device=self.device)
        tier_z = [
            (max(bx["min_z"], -182.0), bx["max_z"]),
            (max(bx["min_z"], -275.0), min(bx["max_z"], -175.0)),
            (bx["min_z"], min(bx["max_z"], -265.0)),
        ]
        spawn_xz = self.pos[idx][:, [0, 2]]
        for s_i in range(self.star_count):
            z_lo, z_hi = tier_z[min(2, s_i // 4)]
            cx = bx["min_x"] + (bx["max_x"] - bx["min_x"]) * torch.rand(n, device=self.device)
            cz = z_lo + (z_hi - z_lo) * torch.rand(n, device=self.device)
            dx = cx - spawn_xz[:, 0]
            dz = cz - spawn_xz[:, 1]
            r = torch.sqrt(dx * dx + dz * dz + 1e-6)
            too_near = r < self.min_spawn_to_star
            too_far = r > self.max_spawn_to_star
            target_r = torch.where(too_near, self.min_spawn_to_star + 1.5, torch.where(too_far, self.max_spawn_to_star, r))
            scale = target_r / r
            cx = (spawn_xz[:, 0] + dx * scale).clamp(bx["min_x"], bx["max_x"])
            cz = (spawn_xz[:, 1] + dz * scale).clamp(bx["min_z"], bx["max_z"])
            xs[:, s_i] = cx
            zs[:, s_i] = cz

        surf_y = self._estimate_surface_y(xs, zs)
        ys = surf_y + 1.0 + 2.2 * torch.rand((n, self.star_count), device=self.device)
        self.stars_pos[idx] = torch.stack([xs, ys, zs], dim=-1)
        self.stars_active[idx] = True

    def reset_envs(self, mask: torch.Tensor | None = None, randomize_spawn: bool = True) -> None:
        if mask is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        n = idx.numel()
        if n == 0:
            return

        if randomize_spawn:
            sx = -16.0 + 32.0 * torch.rand(n, device=self.device)
            sz = -126.0 + 28.0 * torch.rand(n, device=self.device)
            sy = self._estimate_surface_y(sx.unsqueeze(1), sz.unsqueeze(1)).squeeze(1) + 2.85
            self.pos[idx, 0] = sx
            self.pos[idx, 1] = sy
            self.pos[idx, 2] = sz
        else:
            self.pos[idx] = torch.tensor([0.0, 3.85, -110.0], device=self.device)
        if self.hf_grid is not None:
            hf_h_spawn, _ = self.query_heightfield(self.pos[idx, 0], self.pos[idx, 2])
            self.pos[idx, 1] = hf_h_spawn + 2.85

        self.vel[idx] = 0.0
        self.ang_vel[idx] = 0.0
        self.wheel_L[idx] = 0.0
        if self.randomize_yaw and randomize_spawn:
            yaw = (torch.rand(n, device=self.device) * 2.0 - 1.0) * math.pi
            cy, sy_r = torch.cos(yaw), torch.sin(yaw)
            r_mat = torch.zeros((n, 3, 3), device=self.device)
            r_mat[:, 0, 0] = cy
            r_mat[:, 0, 2] = sy_r
            r_mat[:, 1, 1] = 1.0
            r_mat[:, 2, 0] = -sy_r
            r_mat[:, 2, 2] = cy
            self.rot[idx] = r_mat
        else:
            self.rot[idx] = torch.eye(3, device=self.device)
        if self.spawn_standing_pose:
            self.joint_angles[idx] = self._spawn_pose.unsqueeze(0).expand(n, -1)
            self.last_targets[idx] = self._spawn_pose.unsqueeze(0).expand(n, -1)
        else:
            self.joint_angles[idx] = 0.0
            self.last_targets[idx] = 0.0
        self.joint_vels[idx] = 0.0
        self.prev_cmd_vel[idx] = 0.0
        self.joint_enabled[idx] = 1.0
        self.last_tau_motor[idx] = 0.0
        self.energy[idx] = 100.0
        self.stuck_timer[idx] = 0.0
        self.stuck_anchor[idx] = self.pos[idx].clone()
        self.phase[idx] = 0.0
        if self.domain_rand:
            self._dr_fric_scale[idx] = 0.90 + 0.20 * torch.rand((n, 1), device=self.device)
            self._dr_torque_scale[idx] = 0.92 + 0.16 * torch.rand((n, 1), device=self.device)
        else:
            self._dr_fric_scale[idx] = 1.0
            self._dr_torque_scale[idx] = 1.0
        pts_w_init, _, _ = self._compute_world_segments()
        self.seg_pos_world[idx] = pts_w_init[idx]
        self.seg_vel_world[idx] = 0.0
        self._seg_pts_valid = True
        self._spawn_stars(mask)

        _, nearest_dist, _ = self._nearest_star()
        self.prev_star_dist[idx] = nearest_dist[idx]
        self.best_star_dist[idx] = nearest_dist[idx]

    def reset(self, randomize_spawn: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        self.reset_envs(None, randomize_spawn=randomize_spawn)
        return self.get_observations()

    def _nearest_star(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d_all = torch.linalg.norm(self.stars_pos - self.pos.unsqueeze(1), dim=-1)
        d_masked = torch.where(self.stars_active, d_all, torch.full_like(d_all, 1e6))
        min_d, min_i = d_masked.min(dim=1)
        nearest_p = self.stars_pos.gather(1, min_i.view(-1, 1, 1).expand(-1, 1, 3)).squeeze(1)
        rem_cnt = self.stars_active.sum(dim=1)
        return nearest_p, min_d.clamp(max=200.0), rem_cnt

    def _compute_kinematics_full(self) -> tuple[torch.Tensor, ...]:
        """Forward kinematics for all 26 DOFs on GPU."""
        b = self.num_envs
        ang_rad = torch.deg2rad(self.joint_angles)
        leg_ang = ang_rad[:, :24].view(b, 6, 4)
        roll = leg_ang[:, :, 0]
        psi = leg_ang[:, :, 1] * self.side_signs.view(1, 6)
        alpha = leg_ang[:, :, 2]
        beta = leg_ang[:, :, 3]

        s_sign = self.side_signs.view(1, 6)
        c_psi, s_psi = torch.cos(psi), torch.sin(psi)
        coxa_local_dir = torch.stack([s_sign * c_psi, torch.zeros_like(psi), -s_psi], dim=-1)
        up_vec = torch.zeros_like(coxa_local_dir)
        up_vec[:, :, 1] = 1.0
        roll_axis_lat = torch.stack([-s_sign * s_psi, torch.zeros_like(psi), -c_psi], dim=-1)
        leg_up = up_vec * torch.cos(roll).unsqueeze(-1) + roll_axis_lat * torch.sin(roll).unsqueeze(-1)
        pitch_local_axis = torch.cross(coxa_local_dir, leg_up, dim=-1)

        hip_local = self.leg_anchors.unsqueeze(0).expand(b, 6, 3)
        knee1_local = hip_local + coxa_local_dir * self.coxa_len

        f_rad = alpha
        femur_dir = coxa_local_dir * torch.cos(f_rad).unsqueeze(-1) + leg_up * torch.sin(f_rad).unsqueeze(-1)
        knee2_local = knee1_local + femur_dir * self.femur_len

        t_rad = alpha + beta
        tibia_dir = coxa_local_dir * torch.cos(t_rad).unsqueeze(-1) + leg_up * torch.sin(t_rad).unsqueeze(-1)
        foot_local = knee2_local + tibia_dir * self.tibia_len

        leg_pts_local = torch.stack([
            hip_local + coxa_local_dir * (0.5 * self.coxa_len),
            knee1_local,
            knee1_local + femur_dir * (0.5 * self.femur_len),
            foot_local,
        ], dim=2).view(b, 24, 3)

        th_yaw = ang_rad[:, 24]
        ab_yaw = ang_rad[:, 25]
        thorax_local = torch.stack([torch.sin(th_yaw) * 1.1, torch.zeros_like(th_yaw), -3.3 - torch.cos(th_yaw) * 0.9], dim=-1)
        abdom_local = torch.stack([torch.sin(ab_yaw) * 1.2, torch.zeros_like(ab_yaw), 3.3 + torch.cos(ab_yaw) * 1.0], dim=-1)
        spine_pts_local = torch.stack([thorax_local, abdom_local], dim=1)

        rot_t = self.rot.transpose(1, 2)
        pts_local = torch.cat([leg_pts_local, spine_pts_local], dim=1)
        pts_world = self.pos.unsqueeze(1) + torch.bmm(pts_local, rot_t)

        leg_fwd = torch.stack([coxa_local_dir, coxa_local_dir, femur_dir, tibia_dir], dim=2).view(b, 24, 3)
        sp_fwd = torch.stack([
            torch.stack([torch.sin(th_yaw), torch.zeros_like(th_yaw), -torch.cos(th_yaw)], dim=-1),
            torch.stack([torch.sin(ab_yaw), torch.zeros_like(ab_yaw), torch.cos(ab_yaw)], dim=-1),
        ], dim=1)
        dirs_world = torch.bmm(torch.cat([leg_fwd, sp_fwd], dim=1), rot_t)
        ups_world = self.rot[:, :, 1].unsqueeze(1).expand(b, self.num_joints, 3)

        hip_w = self.pos.unsqueeze(1) + torch.bmm(hip_local, rot_t)
        k1_w = self.pos.unsqueeze(1) + torch.bmm(knee1_local, rot_t)
        k2_w = self.pos.unsqueeze(1) + torch.bmm(knee2_local, rot_t)
        roll_ax_w = torch.bmm(coxa_local_dir, rot_t)
        pitch_ax_w = torch.bmm(pitch_local_axis, rot_t)
        hip_ax_w = self.rot[:, :, 1].unsqueeze(1) * s_sign.unsqueeze(-1)
        return pts_world, dirs_world, ups_world, hip_w, k1_w, k2_w, hip_ax_w, roll_ax_w, pitch_ax_w

    def _compute_world_segments(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pts_world, dirs_world, ups_world, *_ = self._compute_kinematics_full()
        return pts_world, dirs_world, ups_world

    def query_heightfield(self, x: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """O(1) bilinear heightfield lookup + finite-difference unit normal (0 transcendentals)."""
        assert self.hf_grid is not None
        u = ((x + 0.5 * self.hf_world_w) / self.hf_dx).clamp(0.0, float(self.hf_nx - 1) - 1e-4)
        v = ((z + 0.5 * self.hf_world_h) / self.hf_dz).clamp(0.0, float(self.hf_ny - 1) - 1e-4)
        ix = u.long()
        iz = v.long()
        fx = u - ix.float()
        fz = v - iz.float()

        h00 = self.hf_grid[iz, ix]
        h10 = self.hf_grid[iz, ix + 1]
        h01 = self.hf_grid[iz + 1, ix]
        h11 = self.hf_grid[iz + 1, ix + 1]

        h0 = h00 + fx * (h10 - h00)
        h1 = h01 + fx * (h11 - h01)
        h_y = h0 + fz * (h1 - h0)

        dh_dx = ((h10 - h00) * (1.0 - fz) + (h11 - h01) * fz) / self.hf_dx
        dh_dz = ((h01 - h00) * (1.0 - fx) + (h11 - h10) * fx) / self.hf_dz
        inv_len = 1.0 / torch.sqrt(dh_dx * dh_dx + 1.0 + dh_dz * dh_dz)
        n_world = torch.stack([-dh_dx * inv_len, inv_len, -dh_dz * inv_len], dim=-1)
        return h_y, n_world

    def _obb_contacts_and_forces(
        self, pts_world: torch.Tensor, pts_vel: torch.Tensor, radii: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Check contacts against static OBBs and heightfield, returning normal + Coulomb friction forces."""
        b_sz, p_sz, _ = pts_world.shape
        m_sz = self.box_center.shape[0]
        rel = pts_world.unsqueeze(2) - self.box_center.view(1, 1, m_sz, 3)
        rel_m = rel.reshape(b_sz * p_sz, m_sz, 3).transpose(0, 1)
        local = torch.bmm(rel_m, self.box_axes).transpose(0, 1).reshape(b_sz, p_sz, m_sz, 3)
        half = self.box_half.view(1, 1, m_sz, 3)
        clamped = local.clamp(-half, half)
        diff = local - clamped
        dist = torch.linalg.norm(diff, dim=-1).clamp(min=1e-6)
        pen = radii.view(1, p_sz, 1) - dist

        best_pen, best_m = pen.max(dim=2)
        in_contact = best_pen > 0.0

        idx3 = best_m.unsqueeze(-1).unsqueeze(-1).expand(b_sz, p_sz, 1, 3)
        best_diff = torch.gather(diff, 2, idx3).squeeze(2)
        best_n_local = best_diff / torch.linalg.norm(best_diff, dim=-1, keepdim=True).clamp(min=1e-5)
        best_axes = self.box_axes[best_m]
        n_world = torch.bmm(
            best_axes.reshape(b_sz * p_sz, 3, 3),
            best_n_local.reshape(b_sz * p_sz, 3, 1),
        ).reshape(b_sz, p_sz, 3)

        hf_wins: torch.Tensor | None = None
        if self.hf_grid is not None:
            hf_h, hf_n = self.query_heightfield(pts_world[:, :, 0], pts_world[:, :, 2])
            hf_pen = radii.view(1, p_sz) - (pts_world[:, :, 1] - hf_h)
            hf_wins = hf_pen > best_pen
            best_pen = torch.where(hf_wins, hf_pen, best_pen)
            in_contact = best_pen > 0.0
            n_world = torch.where(hf_wins.unsqueeze(-1), hf_n, n_world)

        vn_rigid = (pts_vel[:, :, :3] * n_world).sum(dim=-1)
        vn = vn_rigid
        if self.use_morphological_physics:
            kn = torch.where(self._is_belly_35.view(1, p_sz), 20000.0, 16000.0)
            cn = torch.where(self._is_belly_35.view(1, p_sz), 750.0, 560.0)
            fn_mag = torch.clamp(kn * best_pen - cn * vn, min=0.0) * in_contact.float()
            fn_cap = torch.where(self._is_belly_35.view(1, p_sz), 15000.0, 6000.0)
            fn_mag = torch.minimum(fn_mag, fn_cap)
        else:
            fn_mag = torch.clamp(14000.0 * best_pen - 500.0 * vn, min=0.0) * in_contact.float()
        f_normal = n_world * fn_mag.unsqueeze(-1)

        pts_v_tan = pts_vel[:, :, 3:6] if pts_vel.shape[-1] == 6 else pts_vel
        vn_tan = (pts_v_tan * n_world).sum(dim=-1)
        v_tan = pts_v_tan - n_world * vn_tan.unsqueeze(-1)
        v_tan_mag = torch.linalg.norm(v_tan, dim=-1).clamp(min=1e-5)
        mu_box = self.box_friction[best_m]
        if hf_wins is not None:
            mu_box = torch.where(hf_wins, torch.full_like(mu_box, 0.85), mu_box)
        if self.use_morphological_physics:
            mu_seg = self._mu_35.view(1, p_sz)
            grip_fade = torch.where(
                self._is_foot_35.view(1, p_sz),
                torch.where(v_tan_mag < 6.0, 1.0, 0.65),
                torch.ones((b_sz, p_sz), device=self.device),
            )
            mu = 0.5 * (mu_box + mu_seg) * grip_fade
            if self.domain_rand and b_sz == self.num_envs:
                mu = mu * self._dr_fric_scale
            k_t = self._kt_35.view(1, p_sz)
            max_impulse_f = (6.0 / self.sub_dt) * v_tan_mag
            fric_mag = torch.minimum(torch.minimum(k_t * v_tan_mag, mu * fn_mag), max_impulse_f) * in_contact.float()
        else:
            mu = mu_box
            k_t = 450.0
            fric_mag = torch.minimum(k_t * v_tan_mag, mu * fn_mag) * in_contact.float()
        f_fric = -v_tan * (fric_mag / v_tan_mag).unsqueeze(-1)

        return (f_normal + f_fric), in_contact.float(), n_world, (fric_mag * v_tan_mag)

    def step(
        self,
        target_angles_deg: torch.Tensor,
        stiffness_scales: torch.Tensor | None = None,
        speed_scales: torch.Tensor | None = None,
        cmg_torque: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        b = self.num_envs
        raw_targets = torch.clamp(target_angles_deg, self.joint_min.unsqueeze(0), self.joint_max.unsqueeze(0))
        max_step = 195.0 * self.dt
        targets = torch.clamp(
            self.last_targets + (raw_targets - self.last_targets).clamp(-max_step, max_step),
            self.joint_min.unsqueeze(0),
            self.joint_max.unsqueeze(0),
        )
        k_s = self._ones_k if stiffness_scales is None else stiffness_scales.clamp(0.0, 1.85)
        spd_s = self._ones_k if speed_scales is None else speed_scales.clamp(0.4, 1.6)
        cmg_cmd = self._zeros_cmg if cmg_torque is None else cmg_torque.clamp(-1.0, 1.0)

        sub_dt = self.sub_dt
        mass = self._total_mass if self.use_morphological_physics else 36.7139
        rad_to_deg = 180.0 / math.pi
        deg_to_rad = math.pi / 180.0

        prev_vel_j = self.joint_vels.clone()
        contact_accum = torch.zeros((b, self.num_joints), device=self.device)
        belly_drag_accum = torch.zeros((b,), device=self.device)
        net_power_accum = torch.zeros((b, self.num_joints), device=self.device)
        last_normals = self.seg_normals_world.clone()
        last_pts = self.seg_pos_world.clone()
        last_pts_vel = self.seg_vel_world.clone()
        caps = self._joint_torque_caps.unsqueeze(0) * k_s * self.joint_enabled
        if self.domain_rand:
            caps = caps * self._dr_torque_scale
        i_arm_j = self._joint_inertia.unsqueeze(0)
        tau_motor = torch.zeros((b, self.num_joints), device=self.device)

        for _sub_i in range(self.substeps):
            pts_w, _, _, hip_w, k1_w, k2_w, hip_ax_w, roll_ax_w, pitch_ax_w = self._compute_kinematics_full()
            r_arm = pts_w - self.pos.unsqueeze(1)
            pts_v_rigid = self.vel.unsqueeze(1) + torch.cross(self.ang_vel.unsqueeze(1).expand_as(r_arm), r_arm, dim=-1)
            if self._seg_pts_valid:
                j_disp = ((pts_w - last_pts) / sub_dt - pts_v_rigid).clamp(-32.0, 32.0)
                if self.use_morphological_physics:
                    pts_v_norm = pts_v_rigid + 0.50 * j_disp
                    pts_v = pts_v_rigid + j_disp
                else:
                    pts_v = pts_v_rigid + 0.40 * j_disp
                    pts_v_norm = pts_v
            else:
                pts_v = pts_v_rigid
                pts_v_norm = pts_v_rigid
            self._seg_pts_valid = True

            body_pts_w = self.pos.unsqueeze(1) + torch.bmm(self._body_pts_local.unsqueeze(0).expand(b, 9, 3), self.rot.transpose(1, 2))
            r_body_pts = body_pts_w - self.pos.unsqueeze(1)
            body_pts_v = self.vel.unsqueeze(1) + torch.cross(self.ang_vel.unsqueeze(1).expand_as(r_body_pts), r_body_pts, dim=-1)

            all_pts = torch.cat([pts_w, body_pts_w], dim=1)
            all_vel_norm = torch.cat([pts_v_norm, body_pts_v], dim=1)
            all_vel_tan = torch.cat([pts_v, body_pts_v], dim=1)
            all_vel_6 = torch.cat([all_vel_norm, all_vel_tan], dim=-1)
            f_all, c_all, n_all, p_fric_all = self._obb_contacts_and_forces(all_pts, all_vel_6, self._all_radii_35)
            f_seg = f_all[:, :self.num_joints]
            c_seg = c_all[:, :self.num_joints]
            n_seg = n_all[:, :self.num_joints]
            f_body_pts = f_all[:, self.num_joints:]

            total_f = f_seg.sum(dim=1) + f_body_pts.sum(dim=1)
            total_f[:, 1] -= mass * self.gravity
            torques = torch.cross(r_arm, f_seg, dim=-1).sum(dim=1) + torch.cross(r_body_pts, f_body_pts, dim=-1).sum(dim=1)

            f_legs = f_seg[:, :24].view(b, 6, 4, 3)
            m_legs = self._seg_masses[:24].view(1, 6, 4)
            f_legs_net = f_legs.clone()
            f_legs_net[:, :, :, 1] -= m_legs * self.gravity
            f_foot = f_legs_net[:, :, 3]
            f_fem = f_legs_net[:, :, 2]

            foot_w = pts_w[:, 3:24:4]
            fem_c_w = pts_w[:, 2:24:4]
            tau_ext_roll = (roll_ax_w * torch.cross(foot_w - hip_w, f_foot, dim=-1)).sum(dim=-1)
            tau_ext_hip = (hip_ax_w * torch.cross(foot_w - hip_w, f_foot, dim=-1)).sum(dim=-1)
            tau_ext_fem = (pitch_ax_w * (torch.cross(foot_w - k1_w, f_foot, dim=-1) + torch.cross(fem_c_w - k1_w, f_fem, dim=-1))).sum(dim=-1)
            tau_ext_tib = (pitch_ax_w * torch.cross(foot_w - k2_w, f_foot, dim=-1)).sum(dim=-1)
            tau_ext_legs = torch.stack([tau_ext_roll, tau_ext_hip, tau_ext_fem, tau_ext_tib], dim=-1).view(b, 24)
            up_body_w = self.rot[:, :, 1].unsqueeze(1)
            tau_ext_sp = (up_body_w * torch.cross(r_arm[:, 24:26], f_seg[:, 24:26], dim=-1)).sum(dim=-1)
            tau_ext = torch.cat([tau_ext_legs, tau_ext_sp], dim=-1)

            err = targets - self.joint_angles
            cmd_vel_deg = torch.clamp(self._pd_kp_deg * k_s * err - self._pd_kd_deg * self.joint_vels, -self._pd_max_deg_s * spd_s, self._pd_max_deg_s * spd_s)
            dv_req_rad = (cmd_vel_deg - self.joint_vels) * deg_to_rad
            tau_req = i_arm_j * (dv_req_rad / sub_dt) - tau_ext
            tau_motor = torch.clamp(tau_req, -caps, caps) * self.joint_enabled
            net_power_accum += torch.abs(tau_motor * (self.joint_vels * deg_to_rad))
            alpha_j_deg = ((tau_motor + tau_ext) / i_arm_j) * rad_to_deg
            self.joint_vels = torch.clamp(self.joint_vels + alpha_j_deg * sub_dt, -self._pd_max_deg_s * 1.5, self._pd_max_deg_s * 1.5)
            new_angles = self.joint_angles + self.joint_vels * sub_dt
            hit_lo = new_angles < self.joint_min.unsqueeze(0)
            hit_hi = new_angles > self.joint_max.unsqueeze(0)
            self.joint_angles = torch.clamp(new_angles, self.joint_min.unsqueeze(0), self.joint_max.unsqueeze(0))
            self.joint_vels = torch.where((hit_lo & (self.joint_vels < 0)) | (hit_hi & (self.joint_vels > 0)), torch.zeros_like(self.joint_vels), self.joint_vels)

            if self.use_morphological_physics:
                belly_drag_accum += p_fric_all[:, self._is_belly_35].sum(dim=-1) * sub_dt
                r_arm_body = torch.bmm(r_arm, self.rot)
                r2_sum = (r_arm_body ** 2).sum(dim=-1, keepdim=True)
                i_legs_diag = (self._seg_masses.view(1, self.num_joints, 1) * (r2_sum - r_arm_body ** 2)).sum(dim=1)
                i_body_tot = self._body_inertia_diag.unsqueeze(0) + i_legs_diag
            else:
                i_body_tot = torch.full((b, 3), 120.0, device=self.device)

            last_pts = pts_w
            last_pts_vel = pts_v

            if self.gyro_mode in ("PA2_ActiveCMGGyro", "PA2_ConservedFlywheel"):
                if self.conserve_flywheel:
                    t_req = cmg_cmd * 95.0
                    l_next = (self.wheel_L - (t_req + 0.15 * self.wheel_L) * sub_dt).clamp(-self.wheel_L_max, self.wheel_L_max)
                    t_local = -(l_next - self.wheel_L) / sub_dt
                    self.wheel_L = l_next
                else:
                    t_local = cmg_cmd * 180.0
                torques = torques + torch.bmm(self.rot, t_local.unsqueeze(-1)).squeeze(-1)
            elif self.gyro_mode == "PA3_HybridGyro360":
                w_local = torch.bmm(self.rot.transpose(1, 2), self.ang_vel.unsqueeze(-1)).squeeze(-1)
                t_damp_local = (-w_local * 8.5).clamp(self._pa3_min, self._pa3_max)
                torques = torques + torch.bmm(self.rot, t_damp_local.unsqueeze(-1)).squeeze(-1)

            self.vel = (self.vel + (total_f / mass) * sub_dt).clamp(-45.0, 45.0)
            self.pos = self.pos + self.vel * sub_dt
            torques_body = torch.bmm(torques.unsqueeze(1), self.rot).squeeze(1)
            alpha_body = torques_body / i_body_tot.clamp(min=15.0)
            alpha_world = torch.bmm(self.rot, alpha_body.unsqueeze(-1)).squeeze(-1)
            self.ang_vel = (self.ang_vel * 0.985 + alpha_world * sub_dt).clamp(-15.0, 15.0)

            dtheta = self.ang_vel * sub_dt
            w_cross = torch.cross(dtheta.unsqueeze(1).expand(b, 3, 3), self.rot.transpose(1, 2), dim=-1).transpose(1, 2)
            rot_new = self.rot + w_cross
            c0 = rot_new[:, :, 0] / torch.linalg.norm(rot_new[:, :, 0], dim=-1, keepdim=True).clamp(min=1e-5)
            c1 = rot_new[:, :, 1] - (rot_new[:, :, 1] * c0).sum(dim=-1, keepdim=True) * c0
            c1 = c1 / torch.linalg.norm(c1, dim=-1, keepdim=True).clamp(min=1e-5)
            c2 = torch.cross(c0, c1, dim=-1)
            self.rot = torch.stack([c0, c1, c2], dim=-1)

            contact_accum = torch.maximum(contact_accum, c_seg)
            last_normals = n_seg

        self.last_tau_motor = tau_motor
        self.seg_pos_world = last_pts
        self.seg_vel_world = last_pts_vel
        self.seg_contacts = contact_accum
        self.seg_normals_world = last_normals
        self.last_targets = targets
        self.phase = (self.phase + 2.0 * math.pi * 1.6 * self.dt) % (2.0 * math.pi)

        all_parts_w = torch.cat([self.pos.unsqueeze(1), self.seg_pos_world], dim=1)
        dist_stars = torch.linalg.norm(all_parts_w.unsqueeze(2) - self.stars_pos.unsqueeze(1), dim=-1)
        hit_star = (dist_stars.min(dim=1).values <= (self.star_radius + 0.85)) & self.stars_active
        stars_touched_now = hit_star.sum(dim=1).float()
        self.stars_active = self.stars_active & (~hit_star)

        nearest_star_pos, nearest_star_dist, rem_stars = self._nearest_star()
        self.best_star_dist = torch.where(stars_touched_now > 0, nearest_star_dist, self.best_star_dist)
        new_prog = (self.best_star_dist - nearest_star_dist - 0.06).clamp(min=0.0)
        self.best_star_dist = torch.minimum(self.best_star_dist, nearest_star_dist)
        self.prev_star_dist = nearest_star_dist

        power_norm = (torch.abs(targets - self.joint_angles) / 45.0 * torch.abs(self.joint_vels) / 260.0).mean(dim=-1)
        jerk_norm = (torch.abs(self.joint_vels - prev_vel_j) / 1200.0).mean(dim=-1)
        act_cost = 0.22 * power_norm + 0.12 * (k_s * k_s * 0.25).mean(dim=-1) + 0.24 * jerk_norm
        cmg_cost = 0.45 * (cmg_cmd * cmg_cmd).sum(dim=-1) if self.gyro_mode in ("PA2_ActiveCMGGyro", "PA2_ConservedFlywheel") else 0.0
        belly_drag_loss = 0.015 * belly_drag_accum.clamp(max=8.0) if self.use_morphological_physics else 0.0

        harvest = 1.4 * new_prog + 20.0 * stars_touched_now
        d_energy = harvest - (4.2 + act_cost + cmg_cost) * self.dt - belly_drag_loss
        self.energy = (self.energy + d_energy).clamp(0.0, 100.0)

        to_star = nearest_star_pos - self.pos
        to_star_u = to_star / torch.linalg.norm(to_star, dim=-1, keepdim=True).clamp(min=1e-4)
        body_fwd = -self.rot[:, :, 2]
        goal_speed = (self.vel * to_star_u).sum(dim=-1)
        heading_align = (body_fwd * to_star_u).sum(dim=-1)
        upright_frac = (self.rot[:, 1, 1] > 0.35).float()

        self.stuck_timer += self.dt
        check_win = self.stuck_timer >= 7.0
        moved_win = torch.linalg.norm(self.pos - self.stuck_anchor, dim=-1)
        stuck_reset = check_win & (moved_win < 1.5)
        keep_anchor = check_win & (moved_win >= 1.5)
        self.stuck_timer = torch.where(keep_anchor, torch.zeros_like(self.stuck_timer), self.stuck_timer)
        self.stuck_anchor = torch.where(keep_anchor.unsqueeze(-1), self.pos, self.stuck_anchor)

        tip_contacts_6 = self.seg_contacts[:, 3:24:4].clone()
        spine_contacts_2 = self.seg_contacts[:, 24:26].clone()

        done_clear = (rem_stars == 0)
        done_energy = (self.energy <= 1e-3)
        done_oob = (self.pos[:, 1] < -12.0)
        done = done_clear | done_energy | stuck_reset | done_oob

        net_power_W = (net_power_accum / float(self.substeps)).sum(dim=-1)
        clearance_y = (self.pos[:, 1] - self.query_heightfield(self.pos[:, 0], self.pos[:, 2])[0]) if self.hf_grid is not None else self.pos[:, 1].clone()

        if self.auto_reset and done.any():
            self.reset_envs(done, randomize_spawn=True)

        b_tok, s_tok = self.get_observations()
        info = {
            "energy": self.energy.clone(),
            "stars_touched": stars_touched_now,
            "tau_motor": self.last_tau_motor.clone(),
            "net_power_W": net_power_W,
            "tip_contacts_6": tip_contacts_6,
            "spine_contacts_2": spine_contacts_2,
            "goal_speed": goal_speed.mean(),
            "clearance_y": clearance_y,
            "heading_align": heading_align.mean(),
            "upright_frac": upright_frac.mean(),
            "mean_contacts": self.seg_contacts.sum(dim=-1).mean(),
        }
        return b_tok, s_tok, d_energy, done, info

    def get_observations(self) -> tuple[torch.Tensor, torch.Tensor]:
        b = self.num_envs
        g_body = torch.bmm(self.rot.transpose(1, 2), self._g_world_down).squeeze(-1)
        v_body = torch.bmm(self.rot.transpose(1, 2), self.vel.unsqueeze(-1)).squeeze(-1) / 20.0
        w_body = torch.bmm(self.rot.transpose(1, 2), self.ang_vel.unsqueeze(-1)).squeeze(-1) / 10.0

        nearest_p, nearest_d, _ = self._nearest_star()
        g_world = nearest_p - self.pos
        g_local_raw = torch.bmm(self.rot.transpose(1, 2), g_world.unsqueeze(-1)).squeeze(-1)
        g_unit = g_local_raw / torch.linalg.norm(g_local_raw, dim=-1, keepdim=True).clamp(min=1e-4)
        goal_vec = torch.stack([-g_unit[:, 2], g_unit[:, 0], g_unit[:, 1]], dim=-1)

        body_tok = torch.zeros((b, self.obs_body_dim), dtype=torch.float32, device=self.device)
        body_tok[:, 0:3] = g_body
        body_tok[:, 3:6] = v_body.clamp(-2.0, 2.0)
        body_tok[:, 6:9] = w_body.clamp(-2.0, 2.0)
        if self.hf_grid is not None:
            h_body, _ = self.query_heightfield(self.pos[:, 0], self.pos[:, 2])
            body_tok[:, 9] = ((self.pos[:, 1] - h_body) / (5.0 * getattr(self, "dp_norm", 1.0))).clamp(-2.0, 4.0)
        else:
            body_tok[:, 9] = (self.pos[:, 1] / 5.0).clamp(-2.0, 4.0)
        body_tok[:, 10:13] = goal_vec
        body_tok[:, 13] = torch.sin(self.phase)
        body_tok[:, 14] = torch.cos(self.phase)
        body_tok[:, 15:20] = 1.0
        body_tok[:, 22] = (self.energy / 100.0).clamp(0.0, 1.0)
        body_tok[:, 23] = (nearest_d / 50.0).clamp(0.0, 2.0)
        if self.obs_body_dim >= 28:
            body_tok[:, 24] = ((self.best_star_dist - nearest_d) / 15.0).clamp(-2.0, 2.0)
            body_tok[:, 25:28] = (self.wheel_L / self.wheel_L_max).clamp(-1.0, 1.0)

        pts_w, dirs_w, ups_w = self._compute_world_segments()
        dp_body = torch.bmm(self.rot.transpose(1, 2), (pts_w - self.pos.unsqueeze(1)).transpose(1, 2)).transpose(1, 2) / self.dp_norm
        dv_body = torch.bmm(self.rot.transpose(1, 2), (self.seg_vel_world - self.vel.unsqueeze(1)).transpose(1, 2)).transpose(1, 2) / 15.0
        r_fwd = torch.bmm(self.rot.transpose(1, 2), dirs_w.transpose(1, 2)).transpose(1, 2)
        r_up = torch.bmm(self.rot.transpose(1, 2), ups_w.transpose(1, 2)).transpose(1, 2)
        n_local = torch.bmm(self.rot.transpose(1, 2), self.seg_normals_world.transpose(1, 2)).transpose(1, 2) * self.seg_contacts.unsqueeze(-1)

        th_rad = torch.deg2rad(self.joint_angles)
        vel_norm = (self.joint_vels / 260.0).clamp(-2.0, 2.0)
        span = (self.joint_max - self.joint_min).clamp(min=1.0)
        lim_norm = ((self.joint_angles - self.joint_min) / span).clamp(0.0, 1.0)
        load_norm = ((self.last_targets - self.joint_angles) / 45.0).clamp(-2.0, 2.0)
        power_norm = (torch.abs(load_norm * vel_norm)).clamp(0.0, 2.0)

        seg_tok = torch.zeros((b, self.num_joints, 24), dtype=torch.float32, device=self.device)
        seg_tok[:, :, 0:3] = dp_body
        seg_tok[:, :, 3:6] = dv_body.clamp(-2.0, 2.0)
        seg_tok[:, :, 6:9] = r_fwd
        seg_tok[:, :, 9:12] = r_up
        seg_tok[:, :, 12] = torch.sin(th_rad)
        seg_tok[:, :, 13] = torch.cos(th_rad)
        seg_tok[:, :, 14] = vel_norm
        seg_tok[:, :, 15] = lim_norm
        seg_tok[:, :, 16] = load_norm
        seg_tok[:, :, 17] = power_norm
        seg_tok[:, :, 18] = self.seg_contacts
        seg_tok[:, :, 19:22] = n_local
        seg_tok[:, :, 22] = self.s_norm.unsqueeze(0).expand(b, self.num_joints)
        seg_tok[:, :, 23] = 1.0
        if self.domain_rand:
            body_tok[:, :13] = body_tok[:, :13] + torch.randn_like(body_tok[:, :13]) * 0.01
            seg_tok[:, :, :18] = seg_tok[:, :, :18] + torch.randn_like(seg_tok[:, :, :18]) * 0.01
        return body_tok, seg_tok
