"""Five physics & symmetry invariants for the 26-DOF SO(3) benchmark."""
from __future__ import annotations

import torch

from baselines.open_controllers import PadeRationalMLP, ZeroPriorPDController, mirror_action, mirror_obs
from env.static_map_so3_env import StaticMapSO3Env
from env.terrain_gen import generate_rubble_heightfield


def test_zero_nan_300_ticks() -> None:
    """Invariant 1: 300 ticks on 321x321 heightfield produce 0 NaNs and valid SO(3) rotations."""
    hf = generate_rubble_heightfield(seed=42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    env = StaticMapSO3Env(num_envs=8, device=dev, heightfield_data=hf, auto_reset=False)
    ctrl = PadeRationalMLP(seed=42).to(dev)
    b_tok, s_tok = env.reset(randomize_spawn=True)
    for _ in range(300):
        b_tok, s_tok, _, _, _ = env.step(ctrl(b_tok, s_tok))
        assert torch.isfinite(env.pos).all()
        assert torch.isfinite(env.rot).all()
        assert torch.isfinite(b_tok).all()
    eye = torch.eye(3, device=dev).unsqueeze(0).expand(8, 3, 3)
    ortho_err = (torch.bmm(env.rot.transpose(1, 2), env.rot) - eye).abs().max().item()
    assert ortho_err < 1e-4


def test_zero_prior_no_self_drift() -> None:
    """Invariant 2: ZeroPriorPDController on flat terrain does not drift or tip over."""
    env = StaticMapSO3Env(num_envs=4, device="cpu", auto_reset=False)
    ctrl = ZeroPriorPDController()
    b_tok, s_tok = env.reset(randomize_spawn=False)
    init_xz = env.pos[:, [0, 2]].clone()
    for _ in range(180):
        b_tok, s_tok, _, _, _ = env.step(ctrl(b_tok, s_tok))
    drift = torch.linalg.norm(env.pos[:, [0, 2]] - init_xz, dim=-1).max().item()
    assert drift < 0.5
    assert (env.rot[:, 1, 1] > 0.9).all()


def test_limb_severance_torque_zero() -> None:
    """Invariant 3: Severed legs produce exactly 0.0 motor torque while intact legs remain active."""
    env = StaticMapSO3Env(num_envs=4, device="cpu", auto_reset=False)
    ctrl = PadeRationalMLP(seed=42)
    b_tok, s_tok = env.reset(randomize_spawn=False)
    env.set_severed_legs([0, 3])
    for _ in range(60):
        b_tok, s_tok, _, _, info = env.step(ctrl(b_tok, s_tok))
        tau = info["tau_motor"]
        assert tau[:, 0:4].abs().max().item() == 0.0
        assert tau[:, 12:16].abs().max().item() == 0.0
        assert tau[:, 4:8].abs().max().item() > 0.0


def test_mirror_parity() -> None:
    """Invariant 4: Controller satisfies sagittal (YZ) mirror parity <= 1e-6."""
    ctrl = PadeRationalMLP(seed=42)
    b_tok = torch.randn(8, 28)
    s_tok = torch.randn(8, 26, 24)
    a1 = ctrl(b_tok, s_tok)
    mb, ms = mirror_obs(b_tok, s_tok)
    a2 = mirror_action(ctrl(mb, ms))
    assert (a1 - a2).abs().max().item() <= 1e-6


def test_seed_reproducibility() -> None:
    """Invariant 5: Identical seeds produce identical trajectories on the 321x321 heightfield."""
    hf = generate_rubble_heightfield(seed=42)
    runs = []
    for _ in range(2):
        torch.manual_seed(42)
        env = StaticMapSO3Env(num_envs=4, device="cpu", heightfield_data=hf, auto_reset=False)
        ctrl = PadeRationalMLP(seed=42)
        b_tok, s_tok = env.reset(randomize_spawn=True)
        for _ in range(120):
            b_tok, s_tok, _, _, _ = env.step(ctrl(b_tok, s_tok))
        runs.append(env.pos.clone())
    assert (runs[0] - runs[1]).abs().max().item() <= 1e-6
