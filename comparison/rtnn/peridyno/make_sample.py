"""Reproduce the initial PeriDyno GL_ParticleFluid cube for a single-step replay.

Source revision 6bb01b4, examples/Cuda/SPH/GL_ParticleFluid/main.cpp:36-55,
src/Modeling/BasicShapes/CubeModel.cpp:113-130 and Samplers/ShapeSampler.cpp:29-58.
This is a particle-layout control before any optional spatial sorting. It uses
this project's SPH equations, not PeriDyno's SISPH solver or bowl boundary.
Use sample.json with GSPH_REPLAY pointing to sample.bin. The JSON block sets
the particle count. Its repeated FP32 additions alone cannot match the sampler.
"""

import argparse
import json
from pathlib import Path

import numpy as np


CENTER = np.array([0.6, 0.6, 0.5], dtype=np.float32)
EXTENT = np.float32(0.5) / np.float32(2)
SPACING = np.float32(0.005)
# ParticleFluid.cpp:46-58 overrides the header's default smoothing multiplier.
H = SPACING * np.float32(1.2)
HALF = int(EXTENT / SPACING)
SIDE = 2 * HALF + 1
N = SIDE**3
RHO0 = 1000.0

# Exact binary translation preserves all pairwise displacements and keeps the
# dense grid at 92^3 coarse cells. Every wall is farther than 2*h + 0.01.
SHIFT = np.array([83, 83, 57], dtype=np.float32) / np.float32(256)
WORLD = np.float32(92) * H


def layout():
    # ShapeSampler uses an unrotated box, inclusive endpoints, Z fastest.
    offsets = np.arange(-HALF, HALF + 1, dtype=np.float32) * SPACING
    sample = CENTER[:, None] + offsets
    axes = sample - SHIFT[:, None]
    if not np.all(sample.astype(np.float64) - axes.astype(np.float64) == SHIFT[:, None]):
        raise ValueError("Translation changed the sampled geometry")
    if min(axes.min(), WORLD - axes.max()) <= 2 * H + 0.01:
        raise ValueError("A wall would affect the first step")
    pos = np.zeros((SIDE, SIDE, SIDE, 4), dtype="<f4")
    pos[..., 0] = axes[0, :, None, None]
    pos[..., 1] = axes[1, None, :, None]
    pos[..., 2] = axes[2, None, None, :]
    return axes, pos.reshape(N, 4)


def reference_counts(axes):
    """CPU counts for the project's inclusive squared-distance test."""
    # Check the FP32 axes before limiting the search to the six face neighbors.
    # A diagonal spans at least two of the smallest steps, a skip at least two
    # consecutive steps along a single axis. Both distances must exceed h.
    gaps = np.diff(axes, axis=1)
    h2 = H * H
    if gaps.min() <= 0 or 2 * gaps.min()**2 <= h2:
        raise ValueError("Expected the diagonals to lie outside the radius")
    counts = np.zeros((SIDE,) * 3, dtype="<u4")
    for axis, delta in enumerate(gaps):
        r2 = delta * delta
        hit = (r2 >= np.float32(1e-12)) & (r2 <= h2)
        rows = np.moveaxis(counts, axis, 0)
        rows[:-1] += hit[:, None, None]
        rows[1:] += hit[:, None, None]
    if (N, int(counts.sum()), int(counts.min()), int(counts.max())) != (1030301, 6120600, 3, 6):
        raise ValueError("Unexpected cube or support radius")
    return counts.ravel()


def make_scene(origin):
    block = {}
    for axis, start in zip("xyz", origin):
        block[f"begin_{axis}"] = float(start)
        block[f"end_{axis}"] = float(start) + (SIDE - 0.5) * float(SPACING)
    return {
        "fluid_block": [block], "xx": float(WORLD), "yy": float(WORLD), "zz": float(WORLD),
        "kernel": float(H), "interval": float(SPACING / H),
        "mass": RHO0 * float(SPACING)**3, "rest_density": RHO0,
        "time_step": 0.001, "viscosity": 1.0, "gas_constant": 1.0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    out = parser.parse_args().output_dir
    axes, positions = layout()
    counts = reference_counts(axes)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "sample.bin").open("wb") as f:
        positions.tofile(f)
        # MakeParticleSystem.h:21 initializes velocity to zero. replay.h stores
        # velocity.xyz followed by evaluated_velocity.xyzw after position.xyzw.
        f.write(bytes(N * 28))
    counts.tofile(out / "sample.counts")
    # Change just the computational domain, holding every FP32 input fixed.
    # PeriDyno's scene limits span (-.5,0,-.5) to (1.5,1,1.5).
    scene = make_scene(positions[0, :3])
    for filename, config in (("sample.json", scene), ("domain.json", dict(scene, xx=2., yy=1., zz=2.))):
        with (out / filename).open("w", encoding="utf-8", newline="\n") as f:
            json.dump(config, f, indent=4)
            f.write("\n")
    print(f"particles={N} side={SIDE} spacing={SPACING:.8g} h={H:.8g}")
    print(f"nonself neighbors={counts.sum()} min={counts.min()} mean={counts.mean():.9f} max={counts.max()}")
    print(f"Use --scene {out / 'sample.json'} with GSPH_REPLAY={out / 'sample.bin'}")


if __name__ == "__main__":
    main()
