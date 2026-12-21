"""Generate the initial HIPRTSDK fluid example for a fixed-input replay.

Source: GPUOpen-LibrariesAndSDKs/HIPRTSDK 9ad0fe9, tutorial 16, main.cpp.
The pool is translated by (+0.5, 0, +0.5) to [0,1]^3. Use amd.json with
GSPH_REPLAY pointing to amd.bin. The JSON lattice blocks reserve the right
number of particles but cannot express the original X-fastest FP32 order.
The project retains its own SPH equations, wall response and integration.
"""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


N = 131072
SIDE = math.ceil(N ** (1 / 3))
DIM = np.float32(0.6)
H = np.float32(1 / 50)
SPACING = DIM / np.float32(SIDE)
RHO0 = np.float32(1000)


def layout():
    """Match the host's FP32 operation order, then translate into the grid."""
    i = np.arange(N)
    lattice = np.column_stack((i % SIDE, i // SIDE % SIDE, i // (SIDE * SIDE)))
    half = np.float32(0.5)
    offset = np.float32(0.45) * (np.float32(1) - DIM)
    center = np.array([-offset, np.float32(1) - DIM * half, offset], dtype=np.float32)
    points = DIM * (lattice.astype(np.float32) / np.float32(SIDE) - half) + center
    points += np.array([half, 0, half], dtype=np.float32)
    return lattice, points


def reference_counts(lattice, points):
    """CPU open-ball counts excluding self, in the input's X-fastest order."""
    # Two lattice steps exceed h. Verify that the FP32 coordinates did not
    # break this bound before restricting candidates to adjacent cells.
    for axis in points.T:
        coords = np.unique(axis)
        if len(coords) != SIDE or np.min(coords[2:] - coords[:-2]) <= H:
            raise ValueError("Unexpected particle spacing")
    result = np.zeros(N, dtype="<u4")
    for shift in itertools.product((-1, 0, 1), repeat=3):
        if shift == (0, 0, 0):
            continue
        x, y, z = (lattice + shift).T
        j = x + SIDE * (y + SIDE * z)
        valid = (x >= 0) & (x < SIDE) & (y >= 0) & (y < SIDE) & (z >= 0) & (j < N)
        delta = points[valid].astype(np.float64) - points[j[valid]]
        result[valid] += np.sum(delta * delta, axis=1) < float(H) ** 2
    return result


def make_scene(origin):
    # 50 complete XY planes plus 20 complete rows and two points on plane 51.
    layers, tail = divmod(N, SIDE * SIDE)
    rows, remaining = divmod(tail, SIDE)
    blocks = []
    for start, dims in [((0, 0, 0), (SIDE, SIDE, layers)),
                        ((0, 0, layers), (SIDE, rows, 1)),
                        ((0, rows, layers), (remaining, 1, 1))]:
        block = {}
        for axis, base, first, n in zip("xyz", origin, start, dims):
            begin = float(base) + first * float(SPACING)
            block[f"begin_{axis}"] = begin
            # Exclusive endpoint midway between samples avoids FP32 off-by-one.
            block[f"end_{axis}"] = begin + (n - 0.5) * float(SPACING)
        blocks.append(block)
    return {
        "fluid_block": blocks, "xx": 1.0, "yy": 1.0, "zz": 1.0,
        "kernel": float(H), "interval": float(SPACING / H),
        "mass": float(RHO0 * (DIM * DIM * DIM) / np.float32(N)),
        "rest_density": float(RHO0), "viscosity": 0.4,
        "gas_constant": 200.0, "time_step": 1 / 320,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    out = parser.parse_args().output_dir
    lattice, points = layout()
    counts = reference_counts(lattice, points)
    total = int(counts.sum())
    if (int(counts.min()), int(counts.max()), total) != (6, 18, 2282284):
        raise ValueError("Incorrect initial neighbor distribution")
    positions = np.zeros((N, 4), dtype="<f4")
    positions[:, :3] = points
    out.mkdir(parents=True, exist_ok=True)
    with (out / "amd.bin").open("wb") as f:
        positions.tofile(f)
        # velocity.xyz and evaluated_velocity.xyzw are initially all zero.
        f.write(bytes(N * 28))
    counts.tofile(out / "amd.counts")
    with (out / "amd.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(make_scene(points[0]), f, indent=4)
        f.write("\n")
    print(f"particles={N} side={SIDE} h={H:.9g} spacing={SPACING:.9g} h/spacing={H / SPACING:.6g}")
    print(f"nonself neighbors={total} min={counts.min()} mean={counts.mean():.9f} max={counts.max()}")
    print(f"Use --scene {out / 'amd.json'} with GSPH_REPLAY={out / 'amd.bin'}")


if __name__ == "__main__":
    main()
