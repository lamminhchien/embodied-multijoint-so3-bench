"""Run the 26-DOF Embodied Multi-Joint SO(3) Physics Benchmark."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from baselines.open_controllers import PadeRationalMLP, ZeroPriorPDController, mirror_action, mirror_obs
from env.static_map_so3_env import StaticMapSO3Env
from env.terrain_gen import generate_rubble_heightfield


def _rollout_controller(
    name: str,
    controller: torch.nn.Module,
    hf_data: dict,
    num_envs: int,
    steps: int,
    seed: int,
    device: str,
) -> dict:
    torch.manual_seed(seed)
    env = StaticMapSO3Env(
        num_envs=num_envs,
        device=device,
        heightfield_data=hf_data,
        auto_reset=False,
    )
    b_tok, s_tok = env.reset(randomize_spawn=True)

    nan_count = 0
    fling_air_steps = 0
    total_env_steps = num_envs * steps
    active_legs_sum = 0.0
    leg_contact_sum = torch.zeros(6, device=env.device)
    power_sum = 0.0
    prev_xz = env.pos[:, [0, 2]].clone()
    cum_dist = torch.zeros(num_envs, device=env.device)

    if env.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.inference_mode():
        for _ in range(steps):
            targets = controller(b_tok, s_tok)
            b_tok, s_tok, _, _, info = env.step(targets)

            if not (torch.isfinite(env.pos).all() and torch.isfinite(env.rot).all() and torch.isfinite(b_tok).all()):
                nan_count += 1
            fling_air_steps += int((info["clearance_y"] > 6.0).sum().item())
            tips = info["tip_contacts_6"]
            active_legs_sum += float(tips.sum(dim=-1).sum().item())
            leg_contact_sum += tips.sum(dim=0)
            power_sum += float(info["net_power_W"].sum().item())

            cur_xz = env.pos[:, [0, 2]]
            cum_dist += torch.linalg.norm(cur_xz - prev_xz, dim=-1)
            prev_xz = cur_xz.clone()

    if env.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    leg_duty_pct = (leg_contact_sum / float(total_env_steps)) * 100.0
    return {
        "controller": name,
        "nan_count": nan_count,
        "fling_air_pct": round(100.0 * fling_air_steps / float(total_env_steps), 3),
        "active_legs_mean": round(active_legs_sum / float(total_env_steps), 3),
        "leg_duty_min_pct": round(float(leg_duty_pct.min().item()), 3),
        "mean_total_dist": round(float(cum_dist.mean().item()), 3),
        "energy_dissipation_W": round(power_sum / float(total_env_steps), 3),
        "step_time_ms": round(elapsed_ms / float(steps), 4),
        "flops": controller.count_flops(),
    }


def _eval_limb_severance(hf_data: dict, num_envs: int, steps: int, seed: int, device: str) -> dict:
    torch.manual_seed(seed)
    env = StaticMapSO3Env(num_envs=num_envs, device=device, heightfield_data=hf_data, auto_reset=False)
    ctrl = PadeRationalMLP(seed=seed).to(env.device)
    b_tok, s_tok = env.reset(randomize_spawn=True)
    sever_tick = min(150, steps // 3)
    max_severed_torque = 0.0

    with torch.inference_mode():
        for t in range(steps):
            if t == sever_tick:
                env.set_severed_legs([0])
            targets = ctrl(b_tok, s_tok)
            b_tok, s_tok, _, _, info = env.step(targets)
            if t >= sever_tick:
                max_severed_torque = max(max_severed_torque, float(info["tau_motor"][:, 0:4].abs().max().item()))

    upright_ok = (env.rot[:, 1, 1] > 0.35) & torch.isfinite(env.pos).all(dim=-1)
    recovery_pct = 100.0 * float(upright_ok.float().mean().item())
    return {
        "limb_severance_recovery_pct": round(recovery_pct, 2),
        "severed_max_torque": round(max_severed_torque, 8),
    }


def _eval_mirror_parity(seed: int) -> float:
    torch.manual_seed(seed)
    ctrl = PadeRationalMLP(seed=seed)
    b_tok = torch.randn(16, 28)
    s_tok = torch.randn(16, 26, 24)
    with torch.inference_mode():
        a1 = ctrl(b_tok, s_tok)
        mb, ms = mirror_obs(b_tok, s_tok)
        a2 = mirror_action(ctrl(mb, ms))
        err = float((a1 - a2).abs().max().item())
    return err


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 26-DOF Embodied SO(3) Physics Benchmark.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=str, default="results/baseline_metrics.json")
    args = parser.parse_args()

    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    hf_data = generate_rubble_heightfield(seed=args.seed)

    zero_ctrl = ZeroPriorPDController().to(dev)
    pade_ctrl = PadeRationalMLP(seed=args.seed).to(dev)

    zero_res = _rollout_controller("ZeroPriorPD", zero_ctrl, hf_data, args.num_envs, args.steps, args.seed, dev)
    pade_res = _rollout_controller("PadeRationalMLP", pade_ctrl, hf_data, args.num_envs, args.steps, args.seed, dev)
    sev_res = _eval_limb_severance(hf_data, args.num_envs, args.steps, args.seed, dev)
    mirror_err = _eval_mirror_parity(args.seed)

    summary = {
        "seed": args.seed,
        "steps": args.steps,
        "num_envs": args.num_envs,
        "device": dev,
        "terrain_seam_err": hf_data["seam_err"],
        "mirror_parity_err": float(f"{mirror_err:.2e}"),
        "limb_severance_recovery_pct": sev_res["limb_severance_recovery_pct"],
        "severed_max_torque": sev_res["severed_max_torque"],
        "baselines": {
            "ZeroPriorPD": zero_res,
            "PadeRationalMLP": pade_res,
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, separators=(",", ":")))


if __name__ == "__main__":
    main()
