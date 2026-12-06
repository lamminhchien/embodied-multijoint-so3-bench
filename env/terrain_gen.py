"""Pure Python/NumPy procedural heightfield generator for seamless tiled rubble terrain.

Generates a deterministic 321x321 (4x4 chunks of 80x80 segments) heightfield
with continuous multi-frequency hills, per-chunk rotated rubble blocks,
Laplacian smoothing, and global-grid boundary averaging (seam_err == 0.0).
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np


def _hill_z(x: float, y: float, h_min: float, h_max: float) -> float:
    amp = 0.5 * (h_min + h_max)
    w1 = math.sin(x * 0.021) * math.cos(y * 0.019)
    w2 = 0.5 * math.sin((x + y) * 0.013 + 0.7)
    return max(0.0, amp * 0.55 * (w1 + w2 + 0.85))


def generate_rubble_heightfield(
    seed: int = 42,
    world_size: float = 640.0,
    chunks_x: int = 4,
    chunks_y: int = 4,
    chunk_segments: int = 80,
    bricks_per_chunk: int = 36,
    hill_height_min: float = 4.0,
    hill_height_max: float = 10.0,
    smooth_factor: float = 0.5,
    smooth_iterations: int = 4,
) -> dict:
    """Generate a seamless tiled rubble heightfield dictionary."""
    nx, ny = int(chunks_x), int(chunks_y)
    seg = int(chunk_segments)
    c_size_x = float(world_size) / nx
    c_size_y = float(world_size) / ny
    half_x = float(world_size) * 0.5
    half_y = float(world_size) * 0.5
    margin = 6.0

    chunk_heights: dict[tuple[int, int], np.ndarray] = {}

    for ix in range(nx):
        for iy in range(ny):
            cx0 = -half_x + (ix + 0.5) * c_size_x
            cy0 = -half_y + (iy + 0.5) * c_size_y

            xs = np.linspace(cx0 - 0.5 * c_size_x, cx0 + 0.5 * c_size_x, seg + 1)
            ys = np.linspace(cy0 - 0.5 * c_size_y, cy0 + 0.5 * c_size_y, seg + 1)
            gx, gy = np.meshgrid(xs, ys, indexing="ij")

            amp = 0.5 * (hill_height_min + hill_height_max)
            w1 = np.sin(gx * 0.021) * np.cos(gy * 0.019)
            w2 = 0.5 * np.sin((gx + gy) * 0.013 + 0.7)
            grid_h = np.maximum(0.0, amp * 0.55 * (w1 + w2 + 0.85)) - 0.3

            rng = random.Random(int(seed) * 1000 + ix * 31 + iy)
            for _ in range(bricks_per_chunk):
                bx = rng.uniform(cx0 - 0.5 * c_size_x - margin, cx0 + 0.5 * c_size_x + margin)
                by = rng.uniform(cy0 - 0.5 * c_size_y - margin, cy0 + 0.5 * c_size_y + margin)
                bz = _hill_z(bx, by, hill_height_min, hill_height_max) + rng.uniform(0.0, 0.55)
                sx = rng.uniform(1.4, 3.8)
                sy = rng.uniform(0.8, 2.2)
                sz = rng.uniform(0.7, 1.8)
                yaw = rng.uniform(0.0, math.tau)
                c_y, s_y = math.cos(yaw), math.sin(yaw)

                dx = gx - bx
                dy = gy - by
                lx = c_y * dx + s_y * dy
                ly = -s_y * dx + c_y * dy
                inside = (np.abs(lx) <= 0.5 * sx) & (np.abs(ly) <= 0.5 * sy)
                grid_h = np.where(inside, np.maximum(grid_h, bz + 0.5 * sz), grid_h)

            for _ in range(smooth_iterations):
                padded = np.pad(grid_h, 1, mode="edge")
                avg_nb = 0.25 * (
                    padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
                )
                grid_h = (1.0 - smooth_factor) * grid_h + smooth_factor * avg_nb

            chunk_heights[(ix, iy)] = grid_h

    gx_n = nx * seg + 1
    gy_n = ny * seg + 1
    g_sum = np.zeros((gx_n, gy_n), dtype=np.float64)
    g_cnt = np.zeros((gx_n, gy_n), dtype=np.float64)

    for ix in range(nx):
        for iy in range(ny):
            x0, y0 = ix * seg, iy * seg
            g_sum[x0 : x0 + seg + 1, y0 : y0 + seg + 1] += chunk_heights[(ix, iy)]
            g_cnt[x0 : x0 + seg + 1, y0 : y0 + seg + 1] += 1.0

    global_grid = g_sum / g_cnt

    for ix in range(nx):
        for iy in range(ny):
            x0, y0 = ix * seg, iy * seg
            chunk_heights[(ix, iy)] = global_grid[x0 : x0 + seg + 1, y0 : y0 + seg + 1]

    seam_err = 0.0
    for ix in range(nx):
        for iy in range(ny):
            if ix + 1 < nx:
                seam_err = max(seam_err, float(np.max(np.abs(chunk_heights[(ix, iy)][seg, :] - chunk_heights[(ix + 1, iy)][0, :]))))
            if iy + 1 < ny:
                seam_err = max(seam_err, float(np.max(np.abs(chunk_heights[(ix, iy)][:, seg] - chunk_heights[(ix, iy + 1)][:, 0]))))

    heights_flat = [round(float(v), 3) for v in global_grid.reshape(-1)]
    return {
        "world_size": [float(world_size), float(world_size)],
        "chunks": [nx, ny],
        "grid": [gx_n, gy_n],
        "min_z": round(float(global_grid.min()), 3),
        "max_z": round(float(global_grid.max()), 3),
        "seam_err": round(seam_err, 6),
        "heights": heights_flat,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate seamless 321x321 rubble heightfield JSON.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="rubble_world_hf.json")
    args = parser.parse_args()

    payload = generate_rubble_heightfield(seed=args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({
        "grid": payload["grid"],
        "min_z": payload["min_z"],
        "max_z": payload["max_z"],
        "seam_err": payload["seam_err"],
    }))


if __name__ == "__main__":
    main()
