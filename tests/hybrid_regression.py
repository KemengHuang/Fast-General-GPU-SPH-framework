"""Run with python tests/hybrid_regression.py path/to/gsph.exe on a CUDA machine."""

import itertools
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile


# Binary fractions keep the generated coordinates exact in FP32.
H = 1 / 8
STEP = H / 16
MASS = 0.0005
DENSE = ((36, 36, 36), (8, 8, 4))

# name, [(origin, dimensions) in STEP units], TRA particles, SMS tasks
CASES = [
    ("gravity", [((36, 40, 44), (1, 1, 1))], 1, 0),
    ("wall", [((24, 40, 44), (1, 1, 1))], 1, 0),
    ("tra", [((36, 36, 36), (2, 2, 2))], 8, 0),
    ("tail", [((36, 36, 36), (3, 3, 4))], 4, 1),
    ("dense", [DENSE], 0, 8),
    # A full register CTA followed by a partial CTA and one TRA block.
    ("mixed", [DENSE, ((72, 72, 72), (3, 3, 4))], 4, 9),
    # Two independent warps in a pair consume 65 and 64 candidates, respectively.
    ("independent", [((31, 36, 36), (1, 1, 1)), ((44, 36, 36), (4, 4, 2)),
                     ((48, 36, 36), (4, 4, 2))], 1, 2),
    # The neighboring row is dense, but all of its clipped Z slices are empty.
    ("empty_z", [DENSE, ((36, 36, 60), (8, 8, 4))], 0, 16),
    # Unequal occupancy across eight cells exercises partial tasks and range transitions.
    ("spans", [((41, 40, 41), (10, 12, 10))], 0, 43),
    # Two diagonal cells, with both Y and Z clipping and a gap in the occupied slices.
    ("cuts", [((34, 44, 44), (9, 4, 4)), ((34, 48, 48), (9, 7, 7)),
              ((34, 55, 55), (9, 5, 4))], 0, 25),
    # A coincident neighbor must not add a second self term.
    ("coincident", [((36, 36, 36), (3, 3, 4))] * 2, 0, 3),
]


def make_scene(blocks):
    scene = {"kernel": H, "interval": STEP / H, "mass": MASS, "fluid_block": []}
    points = []
    for origin, shape in blocks:
        block = {}
        for axis, first, count in zip("xyz", origin, shape):
            block["begin_" + axis] = first * STEP
            block["end_" + axis] = (first + count) * STEP
        scene["fluid_block"].append(block)
        points.extend(itertools.product(*(range(a, a + n) for a, n in zip(origin, shape))))
    return scene, points


def reference_inverse_density(points):
    # Brute-force poly6, including the self term, independent of the GPU grid.
    scale = MASS * 315 / (64 * math.pi * H**3)
    total = 0.0
    for x, y, z in points:
        weight = 1.0
        for a, b, c in points:
            r2 = ((x - a)**2 + (y - b)**2 + (z - c)**2) * (STEP / H)**2
            if 0 < r2 < 1:
                weight += (1 - r2)**3
        total += 1 / (scale * weight)
    return total


def run(executable, *args, error=None):
    proc = subprocess.run([executable, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", timeout=60)
    if (proc.returncode == 0) != (error is None) or (error and error not in proc.stdout):
        raise AssertionError(f"{args}: exit {proc.returncode}\n{proc.stdout}")
    return proc.stdout


def checksum(output):
    match = re.search(r"State checksum: (.+)", output)
    values = [float(v) for v in match[1].split(",")] if match else []
    if len(values) != 5 or not all(map(math.isfinite, values)) or values[3] <= 0:
        raise AssertionError(f"Invalid checksum\n{output}")
    return values


def main(executable):
    run(executable, "--benchmark", "1x", error="positive integer")
    run(executable, "--headless", "0", error="positive integer")
    run(executable, "--benchmark", "1", "--scene", error="Missing scene")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "scene.json"
        for name, blocks, tra, sms in CASES:
            scene, points = make_scene(blocks)
            path.write_text(json.dumps(scene), encoding="utf-8")
            output = run(executable, "--benchmark", "1", "--scene", path)
            expected = reference_inverse_density(points)
            if (f"Number of particles: {len(points)}\n" not in output
                    or f"Hybrid split: {tra} TRA particles, {sms} SMS tasks" not in output
                    or not math.isclose(checksum(output)[3], expected, rel_tol=1e-5)):
                raise AssertionError(f"{name}: expected {len(points)} particles, "
                                     f"{tra} TRA, {sms} SMS, sum(1/rho)={expected}\n{output}")
            if name == "gravity":
                # An isolated particle experiences gravity only, with no wall contact.
                expected_xyz = (36 * STEP, 40 * STEP - 9.8 * 0.003**2, 44 * STEP)
                if not all(math.isclose(a, b, abs_tol=1e-7)
                           for a, b in zip(checksum(output), expected_xyz)):
                    raise AssertionError(f"Unexpected integrated position\n{output}")
            if name == "wall":
                # This penetration triggers both reference damping factors.
                x = 24 * STEP
                acceleration = 2e7 * (2 * H + 0.01 - x) * expected
                vx = acceleration * 0.003 / math.sqrt(3e6) / math.sqrt(36)
                if not math.isclose(checksum(output)[0], x + vx * 0.003, abs_tol=1e-7):
                    raise AssertionError(f"Unexpected wall response\n{output}")
            if name == "tail":
                # The second density pass reflects the first force/integration pass.
                # Compare with c6c0afb to catch double-counting of the four TRA neighbors.
                second = checksum(run(executable, "--benchmark", "2", "-s", path))
                if not math.isclose(second[3], 2.64916703, rel_tol=1e-5):
                    raise AssertionError(f"Unexpected tail density at frame 2: {second}")
            if name == "mixed":
                # Exercise both scratch views, buffer swaps and the post-warmup path.
                checksum(run(executable, "--headless", "7", "-s", path))
            print(f"{name} passed")

        # Only the active window must fit signed 32-bit micro-cell offsets.
        # The two distant corners below still force a genuinely oversized scan.
        huge = {"xx": 100, "yy": 100, "zz": 100}
        if "Search grid: adaptive " in output:
            scene, _ = make_scene([DENSE])
            scene.update(huge)
            path.write_text(json.dumps(scene), encoding="utf-8")
            result = run(executable, "--benchmark", "2", "-s", path)
            if "world=800,800,800" not in result or "Hybrid split: 0 TRA particles, 8 SMS tasks" not in result:
                raise AssertionError(f"Empty space should not limit the grid\n{result}")
        corners, _ = make_scene([((32, 32, 32), (1, 1, 1)), ((12736, 12736, 12736), (1, 1, 1))])
        invalid = [
            ({"mass": 0}, "mass must be finite and positive"),
            ({"rest_density": 0}, "rest_density must be finite and positive"),
            ({"xx": 5000}, "grid extent"),
            ({**huge, "fluid_block": corners["fluid_block"]}, "32-bit micro-cell offsets"),
            ({"interval": 1e-12}, "below float precision"),
            ({"fluid_block": []}, "0 particles"),
        ]
        for overrides, message in invalid:
            scene, _ = make_scene([DENSE])
            scene.update(overrides)
            path.write_text(json.dumps(scene), encoding="utf-8")
            run(executable, "--benchmark", "1", "-s", path, error=message)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
