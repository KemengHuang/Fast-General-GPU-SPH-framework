"""Check a GPU SPH executable against the hybrid grid and CPU references."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import runpy
import struct
import tempfile


validation = runpy.run_path(str(Path(__file__).with_name("validate.py")))
regression = validation["regression"]
make_scene = regression["make_scene"]
H, STEP = regression["H"], regression["STEP"]


def directed_count(points):
    # Positions are in STEP units. All the test coordinates are binary fractions.
    return sum(1e-12 <= ((x-a)**2 + (y-b)**2 + (z-c)**2) * STEP**2 <= H**2
               for x, y, z in points for a, b, c in points)


def check(exes, path, name, scene, n, frames, hits=None, inverse_density=None):
    path.write_text(json.dumps(scene), encoding="utf-8")
    outputs = [regression["run"](exe, "--scene", path, "--benchmark", str(frames))
               for exe in exes]
    for output in outputs:
        if f"Number of particles: {n}" not in output.splitlines():
            raise AssertionError(f"{name}: expected {n} particles\n{output}")
        if ("Replaying fixed SPH input" in output) != ("GSPH_REPLAY" in os.environ):
            raise AssertionError(f"{name}: unexpected replay mode\n{output}")
    if "Hybrid split:" not in outputs[0]:
        raise AssertionError("First executable must use the hybrid grid")
    match = re.search(r"^(GRANIT|DXR|cuNSearch|TreeCUDA|GridCSR|PeriDyno) directed neighbors: (\d+)", outputs[1], re.MULTILINE)
    if not match:
        raise AssertionError(f"{name}: missing backend neighbor count\n{outputs[1]}")
    backend, actual = match[1], int(match[2])
    if backend in ("cuNSearch", "TreeCUDA"):
        reorder = int(os.environ.get("GSPH_CSR_REORDER") == "1")
        if f"CSR physical reordering: {reorder}" not in outputs[1].splitlines():
            raise AssertionError(f"{name}: expected physical reordering {reorder}")
    if hits is not None and actual != hits:
        raise AssertionError(f"{name} frame {frames}: {backend} counted {actual} hits, expected {hits}")

    # The fifth checksum depends on particle storage order.
    grid, other = [regression["checksum"](output)[:4] for output in outputs]
    if inverse_density is not None:
        for label, sums in (("grid", grid), (backend, other)):
            if not math.isclose(sums[3], inverse_density, rel_tol=1e-5):
                raise AssertionError(f"{name} frame {frames}: {label} sum(1/rho) "
                                     f"{sums[3]} vs CPU {inverse_density}")
    for field, a, b in zip(("x", "y", "z", "1/rho"), grid, other):
        if not math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-7):
            raise AssertionError(f"{name} frame {frames}: sum({field}) grid {a} vs {backend} {b}")
    print(f"{name} n={n} frames={frames} {backend} hits={actual} "
          f"sum(1/rho) grid={grid[3]:.9g} {backend}={other[3]:.9g}", flush=True)


def check_cutoffs(exes, path):
    # Four isolated pairs straddle the near-zero exclusion and the support
    # boundary. The pair at exactly h counts even though its density weight is zero.
    scene, _ = make_scene([((48, 48, 48), (2, 2, 2))])
    points = []
    for y, z, delta in ((48, 48, 2**-14), (80, 48, 2**-12),
                        (48, 80, H / STEP), (80, 80, H / STEP + 2**-12)):
        points.extend(((48, y, z), (48 + delta, y, z)))
    replay = path.with_suffix(".bin")
    # Snapshot order matches replay.h: position, velocity, evaluated velocity.
    replay.write_bytes(b"".join(struct.pack("<4f", x*STEP, y*STEP, z*STEP, 0)
                                for x, y, z in points) + bytes(28 * len(points)))
    # The CPU reference filters zero distance, so collapse the sub-threshold
    # pair, which has no other neighbors within h.
    reference = regression["reference_inverse_density"]([points[0], points[0], *points[2:]])
    os.environ["GSPH_REPLAY"] = str(replay)
    try:
        check(exes, path, "cutoffs", scene, len(points), 7, directed_count(points), reference)
    finally:
        os.environ.pop("GSPH_REPLAY")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("backend", type=Path)
    args = parser.parse_args()
    exes = args.grid.resolve(strict=True), args.backend.resolve(strict=True)
    if exes[0].samefile(exes[1]):
        parser.error("Supply two distinct executables")
    for key in ("GSPH_CAPTURE", "GSPH_REPLAY", "GSPH_RANGE_ONLY", "GSPH_AUDIT_IDS", "GSPH_AUDIT_COUNTS"):
        os.environ.pop(key, None)

    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "scene.json"
        for name, blocks, _, _ in regression["CASES"]:
            scene, points = make_scene(blocks)
            check(exes, path, name, scene, len(points), 1, directed_count(points),
                  regression["reference_inverse_density"](points))
            if name == "mixed":
                check(exes, path, name, scene, len(points), 2)

        pair, _ = make_scene([((x, 64, 64), (1, 1, 1)) for x in (60, 68)])
        pair.update(rest_density=0.4, gas_constant=3.0, viscosity=0.1, time_step=0.003)
        for frames in (3, 7):
            check(exes, path, "viscous_pair", pair, 2, frames, 2,
                  validation["pair_density"](pair, frames))
        check_cutoffs(exes, path)


if __name__ == "__main__":
    main()
