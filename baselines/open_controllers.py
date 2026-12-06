"""Open-source baseline controllers for the 26-DOF SO(3) hexapod benchmark.

Includes:
1. ZeroPriorPDController: fixed nominal standing pose (0 learned parameters, 0 FLOPs).
2. PadeRationalMLP: mirror-equivariant MLP using Padé [3/2] rational activations
   with strictly 0 transcendental operations at 60 Hz.
"""
from __future__ import annotations

import torch
import torch.nn as nn

NOMINAL_SPAWN_POSE = [
    0.0, -32.0, 35.72, -118.51,
    0.0,  32.0, 35.72, -118.51,
    0.0,   0.0, 35.72, -118.51,
    0.0,   0.0, 35.72, -118.51,
    0.0,  32.0, 35.72, -118.51,
    0.0, -32.0, 35.72, -118.51,
    0.0,   0.0,
]

_LEG_SWAP_IDX = [
    4, 5, 6, 7,
    0, 1, 2, 3,
    12, 13, 14, 15,
    8, 9, 10, 11,
    20, 21, 22, 23,
    16, 17, 18, 19,
    24, 25,
]

_JOINT_NEG_MASK = [
    1.0, -1.0, 1.0, 1.0,
    1.0, -1.0, 1.0, 1.0,
    1.0, -1.0, 1.0, 1.0,
    1.0, -1.0, 1.0, 1.0,
    1.0, -1.0, 1.0, 1.0,
    1.0, -1.0, 1.0, 1.0,
    -1.0, -1.0,
]


def pade_tanh(x: torch.Tensor) -> torch.Tensor:
    """Padé [3/2] rational approximation of tanh(x) with 0 transcendental ops."""
    x2 = x * x
    return torch.clamp(x * (27.0 + x2) / (27.0 + 9.0 * x2), -1.0, 1.0)


def mirror_action(act: torch.Tensor) -> torch.Tensor:
    """Reflect 26-DOF joint target angles (B, 26) across the sagittal (YZ) plane."""
    swapped = act[:, _LEG_SWAP_IDX]
    sign = act.new_tensor(_JOINT_NEG_MASK).unsqueeze(0)
    return swapped * sign


def mirror_obs(body_tok: torch.Tensor, seg_tok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reflect (body_tok, seg_tok) across the sagittal (YZ) plane."""
    mb = body_tok.clone()
    mb[:, 0] = -mb[:, 0]      # g_body_x
    mb[:, 3] = -mb[:, 3]      # v_body_x
    mb[:, 7] = -mb[:, 7]      # w_body_y (axial)
    mb[:, 8] = -mb[:, 8]      # w_body_z (axial)
    mb[:, 11] = -mb[:, 11]    # goal_vec_x
    if mb.shape[1] >= 28:
        mb[:, 26] = -mb[:, 26]
        mb[:, 27] = -mb[:, 27]

    ms = seg_tok[:, _LEG_SWAP_IDX, :].clone()
    for vec_x_idx in (0, 3, 6, 9, 19):
        ms[:, :, vec_x_idx] = -ms[:, :, vec_x_idx]

    sign = seg_tok.new_tensor(_JOINT_NEG_MASK).view(1, 26)
    ms[:, :, 12] = ms[:, :, 12] * sign
    ms[:, :, 14] = ms[:, :, 14] * sign
    ms[:, :, 16] = ms[:, :, 16] * sign

    sym_mask = (sign < 0).unsqueeze(-1)
    ms[:, :, 15:16] = torch.where(sym_mask, 1.0 - ms[:, :, 15:16], ms[:, :, 15:16])
    return mb, ms


class ZeroPriorPDController(nn.Module):
    """Fixed nominal standing PD target controller (0 learned parameters)."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("spawn_pose", torch.tensor(NOMINAL_SPAWN_POSE, dtype=torch.float32))

    @torch.inference_mode()
    def forward(self, body_tok: torch.Tensor, seg_tok: torch.Tensor) -> torch.Tensor:
        return self.spawn_pose.unsqueeze(0).expand(body_tok.shape[0], -1)

    def count_flops(self) -> dict[str, int]:
        return {"flops_per_tick": 0, "transcendental_ops": 0, "params": 0}


class PadeRationalMLP(nn.Module):
    """Mirror-equivariant MLP with Padé [3/2] rational activations (0 transcendentals)."""

    def __init__(
        self,
        body_dim: int = 28,
        num_joints: int = 26,
        seg_dim: int = 24,
        hidden_dim: int = 64,
        action_scale: float = 18.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.in_dim = body_dim + num_joints * seg_dim
        self.hidden_dim = hidden_dim
        self.num_joints = num_joints
        self.action_scale = float(action_scale)
        self.register_buffer("spawn_pose", torch.tensor(NOMINAL_SPAWN_POSE, dtype=torch.float32))

        gen = torch.Generator().manual_seed(int(seed))
        self.fc1 = nn.Linear(self.in_dim, hidden_dim, dtype=torch.float64)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, dtype=torch.float64)
        self.fc3 = nn.Linear(hidden_dim, num_joints, dtype=torch.float64)

        for layer in (self.fc1, self.fc2, self.fc3):
            nn.init.normal_(layer.weight, mean=0.0, std=0.04, generator=gen)
            nn.init.zeros_(layer.bias)

    def _raw_forward(self, body_tok: torch.Tensor, seg_tok: torch.Tensor) -> torch.Tensor:
        x = torch.cat([body_tok, seg_tok.reshape(body_tok.shape[0], -1)], dim=-1).to(torch.float64)
        h = pade_tanh(self.fc1(x))
        h = pade_tanh(self.fc2(h))
        return self.action_scale * pade_tanh(self.fc3(h))

    @torch.inference_mode()
    def forward(self, body_tok: torch.Tensor, seg_tok: torch.Tensor) -> torch.Tensor:
        y_orig = self._raw_forward(body_tok, seg_tok)
        mb, ms = mirror_obs(body_tok, seg_tok)
        y_mir = mirror_action(self._raw_forward(mb, ms))
        out = self.spawn_pose.to(torch.float64).unsqueeze(0) + 0.5 * (y_orig + y_mir)
        return out.to(body_tok.dtype)

    def count_flops(self) -> dict[str, int]:
        macs = (
            self.in_dim * self.hidden_dim
            + self.hidden_dim * self.hidden_dim
            + self.hidden_dim * self.num_joints
        )
        # Dual-branch mirror symmetrization + Padé activations (5 ops/elem)
        pade_ops = 5 * (2 * self.hidden_dim + self.num_joints)
        flops_per_tick = 2 * (2 * macs + pade_ops)
        params = sum(p.numel() for p in self.parameters())
        return {
            "flops_per_tick": int(flops_per_tick),
            "transcendental_ops": 0,
            "params": int(params),
        }
