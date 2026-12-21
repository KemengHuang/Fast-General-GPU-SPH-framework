"""Compare grid SPH and RTNN-SPH on small scenes with independent CPU checks."""

import argparse
import json
import math
import re
from pathlib import Path
import runpy
import tempfile


regression = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tests" / "hybrid_regression.py"))
H, STEP, MASS = (regression[name] for name in ("H", "STEP", "MASS"))
make_scene = regression["make_scene"]


def simulate(exe, path, frames, count, is_rtnn, expected_hits):
    output = regression["run"](exe, "--scene", path, "--benchmark", str(frames))
    if f"Number of particles: {count}" not in output.splitlines():
        raise AssertionError(f"{exe}: expected {count} particles\n{output}")
    if is_rtnn:
        if "RTNN OptiX exact radius" not in output:
            raise AssertionError("The second executable must use RTNN")
        if expected_hits is not None:
            hits = int(re.search(r"RTNN directed neighbors: (\d+)", output)[1])
            if hits != sum(expected_hits):
                raise AssertionError(f"Returned {hits} hits, expected {sum(expected_hits)}")
            cap = int(re.search(r"cache slots (\d+)", output)[1])
            if cap:
                actual = int(re.search(r"RTNN retraced queries: (\d+)", output)[1])
                expected = sum(n > cap for n in expected_hits)
                if actual != expected:
                    raise AssertionError(f"Expected {expected} overflow rows, found {actual}")
    elif "Hybrid split:" not in output:
        raise AssertionError("The first executable must use the hybrid grid")
    # The fifth field weights positions by storage index, which varies by solver.
    return regression["checksum"](output)[:4]


def check(executables, path, name, scene, count, frames, inverse_density=None, points=None):
    path.write_text(json.dumps(scene), encoding="utf-8")
    expected_hits = None
    if points is not None:
        expected_hits = [
            sum(0 < (x-a)**2 + (y-b)**2 + (z-c)**2 <= (H/STEP)**2 for a, b, c in points)
            for x, y, z in points
        ]
    grid, rtnn = (simulate(exe, path, frames, count, i == 1, expected_hits)
                  for i, exe in enumerate(executables))
    for label, values in (("grid", grid), ("RTNN", rtnn)):
        if inverse_density is not None and not math.isclose(values[3], inverse_density, rel_tol=1e-5):
            raise AssertionError(f"{name} frame {frames}: {label} sum(1/rho) "
                                 f"{values[3]} vs CPU {inverse_density}")
    for field, a, b in zip(("x", "y", "z", "1/rho"), grid, rtnn):
        if not math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-7):
            raise AssertionError(f"{name} frame {frames}: sum({field}) grid {a} vs RTNN {b}")
    print(f"{name} n={count} frames={frames} sum(1/rho) CPU={inverse_density} "
          f"grid={grid[3]:.9g} RTNN={rtnn[3]:.9g}", flush=True)


def pair_density(scene, frames):
    """Symmetric pair on the X axis, far from walls and below both limiters."""
    r = 8 * STEP
    v = evaluated = 0.0
    dt = scene["time_step"]
    for frame in range(1, frames + 1):
        # Gravity translates both particles equally. Only the separation matters.
        if not 0 < r < H:
            raise AssertionError("Pair left the intended support interval")
        t = H * H - r * r
        rho = MASS * 315 / (64 * math.pi * H**9) * (H**6 + t**3)
        # position.w retains the density calculated before the last integration.
        if frame == frames:
            return 2 / rho
        pressure = scene["gas_constant"] * ((rho / scene["rest_density"])**7 - 1)
        pressure_term = pressure * (H - r)**2
        viscous_term = -2 * evaluated * scene["viscosity"] * (H - r)
        acc = MASS * 45 / (math.pi * H**6 * rho**2) * (pressure_term + viscous_term)
        normal = 945 * MASS * r * t**2 / (32 * math.pi * H**9 * rho)
        if normal > 0.1:
            acc -= 0.2 * 945 * MASS * t * (r*r - 0.75*t) / (8 * math.pi * H**9 * rho**3)
        v += acc * dt
        evaluated = (v + evaluated) * 0.5
        r += 2 * v * dt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("rtnn", type=Path)
    args = parser.parse_args()
    executables = args.grid.resolve(strict=True), args.rtnn.resolve(strict=True)
    if executables[0].samefile(executables[1]):
        parser.error("Supply two distinct binaries")

    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "scene.json"
        # The dense case has 255 real neighbors per query, well above RTNN's default K.
        cases = list(regression["CASES"]) + [("negative", [((-1, 36, 36), (1, 1, 1))], 1, 0)]
        for name, blocks, _, _ in cases:
            scene, points = make_scene(blocks)
            expected = regression["reference_inverse_density"](points)
            check(executables, path, name, scene, len(points), 1, expected, points)
            if name == "mixed":
                # The second density observes the previous force pass, including
                # the mixture of complete cached rows and exact overflow fallback.
                check(executables, path, name, scene, len(points), 2)

        # Opposite velocities develop under pressure, activating viscosity at step 2.
        pair, _ = make_scene([((x, 64, 64), (1, 1, 1)) for x in (60, 68)])
        pair.update(rest_density=0.4, gas_constant=3.0, viscosity=0.1, time_step=0.003)
        for frames in (3, 7):
            check(executables, path, "viscous_pair", pair, 2, frames, pair_density(pair, frames))


if __name__ == "__main__":
    main()
