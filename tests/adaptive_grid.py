"""Compare two headless, replay-enabled builds: adaptive_grid.py dynamic.exe fixed.exe."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import runpy
import struct
import subprocess
import tempfile


helpers = runpy.run_path(str(Path(__file__).with_name("hybrid_regression.py")))
H, STEP = helpers["H"], helpers["STEP"]
WORLD = (12, 10, 9)  # 96 x 80 x 72 coarse cells
TRIPLE = r"(\d+),(\d+),(\d+)"
GRID = re.compile(rf"^Search grid: adaptive world={TRIPLE} origin={TRIPLE} size={TRIPLE} capacity=(\d+)$",
                  re.MULTILINE)


def write_input(path, points):
    # replay.h stores whole arrays, with the 4th position lane overwritten by density.
    with path.open("wb") as f:
        for p in points:
            f.write(struct.pack("<4f", *p, 0))
        for i in range(len(points)):
            f.write(struct.pack("<3f", (i % 7) / 8, -(i % 5) / 8, (i % 3) / 4))
        for i in range(len(points)):
            f.write(struct.pack("<4f", -(i % 3) / 8, (i % 7) / 4, (i % 5) / 8, 0))


def read_state(path, n):
    values = struct.unpack(f"<{11*n}f", path.read_bytes())
    if not all(map(math.isfinite, values)) or min(values[3:4*n:4]) <= 0:
        raise AssertionError(f"Invalid particle state in {path}")
    # Ignore atomicAdd ordering within a micro-cell. Use velocities rather
    # than the rounded inverse density to distinguish coincident particles.
    rows = (values[4*i:4*i+4] + values[4*n+3*i:4*n+3*i+3] + values[7*n+4*i:7*n+4*i+4]
            for i in range(n))
    return sorted(rows, key=lambda r: r[:3] + r[4:10])


def run(exe, folder, tag, n, frames, replay):
    output = folder / (tag + ".bin")
    env = {k: v for k, v in os.environ.items() if k not in (
        "GSPH_RANGE_ONLY", "GSPH_REPLAY", "GSPH_AUDIT_COUNTS", "GSPH_AUDIT_IDS")}
    env["GSPH_CAPTURE"] = str(output)
    if replay:
        env["GSPH_REPLAY"] = str(replay)
    proc = subprocess.run([exe, "--scene", folder/"scene.json", "--benchmark", str(frames)],
                          env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", timeout=60)
    text = proc.stdout
    split = re.search(r"Hybrid split: (\d+) TRA particles, (\d+) SMS tasks", text)
    if (proc.returncode or not split or f"Number of particles: {n}" not in text.splitlines()
            or ("Replaying fixed SPH input" in text) != bool(replay)):
        raise AssertionError(f"{tag}: exit {proc.returncode}\n{text}")
    helpers["checksum"](text)
    return read_state(output, n), split.groups(), text


def check_window(text, scene, points, compact):
    marker = GRID.search(text)
    if not marker:
        raise AssertionError(f"Expected adaptive grid diagnostics\n{text}")
    fields = tuple(map(int, marker.groups()))
    world, origin, size = fields[:3], fields[3:6], fields[6:9]
    h = scene["kernel"]
    expected = tuple(math.ceil(scene[k] / h) for k in ("xx", "yy", "zz"))
    if world != expected or fields[9] < math.prod(size):
        raise AssertionError(f"Invalid world or capacity: {marker[0]} vs world={expected}")
    for axis, (d, begin, count) in enumerate(zip(world, origin, size)):
        if count < 1 or begin + count > d:
            raise AssertionError(f"Invalid search window: {marker[0]}")
        for p in points:
            cell = min(d - 1, max(0, math.floor(p[axis] / h)))
            if not begin <= cell < begin + count:
                raise AssertionError(f"Input particle {p} outside {marker[0]}")
    if compact and (min(origin) <= 0 or math.prod(size) * 4 >= math.prod(world)):
        raise AssertionError(f"Expected a translated, compact search window: {marker[0]}")
    return origin, size


def compare(exes, folder, name, scene, points, frames=1, replay=None, compact=False):
    (folder/"scene.json").write_text(json.dumps(scene), encoding="utf-8")
    dynamic, split, text = run(exes[0], folder, name+"-adaptive", len(points), frames, replay)
    fixed, reference_split, fixed_text = run(exes[1], folder, name+"-fixed", len(points), frames, replay)
    if GRID.search(fixed_text) or split != reference_split:
        raise AssertionError(f"{name}: expected fixed baseline with matching split: {split} vs {reference_split}")
    window = check_window(text, scene, points, compact)
    for i, (row, expected) in enumerate(zip(dynamic, fixed)):
        for j, (x, y) in enumerate(zip(row, expected)):
            if not math.isclose(x, y, rel_tol=2e-5, abs_tol=1e-6):
                raise AssertionError(f"{name} particle {i} field {j}: adaptive {x} vs fixed {y}")
    print(f"{name} n={len(points)} origin={window[0]} size={window[1]} split={split}", flush=True)
    return dynamic, window


def check_fixed(exes, folder, name, points, world=WORLD, h=H, compact=False, dt=0.):
    # A dummy block supplies only the requested buffer size. Its positions are
    # deliberately unrelated to the input, so a window cached at load time fails.
    scene, _ = helpers["make_scene"]([((36, 36, 36), (len(points), 1, 1))])
    scene.update(xx=world[0], yy=world[1], zz=world[2], kernel=h, interval=STEP/h, time_step=dt)
    path = folder / "input.bin"
    points = [struct.unpack("<3f", struct.pack("<3f", *p)) for p in points]
    write_input(path, points)
    state, _ = compare(exes, folder, name, scene, points, frames=7, replay=path, compact=compact)
    # Independent all-pairs density check. The integrator can clamp wall
    # particles even at dt=0, so compare the multiset of reciprocal densities.
    scale = scene["mass"] * 315 / (64 * math.pi * h**3)
    reference = []
    for x, y, z in points:
        total = 1.
        for a, b, c in points:
            r2 = (x-a)**2 + (y-b)**2 + (z-c)**2
            if 1e-12 <= r2 <= h*h:
                total += (1 - r2/(h*h))**3
        reference.append(1 / (scale * total))
    for actual, cpu in zip(sorted(row[3] for row in state), sorted(reference)):
        if not math.isclose(actual, cpu, rel_tol=2e-5):
            raise AssertionError(f"{name}: 1/rho={actual} vs all-pairs {cpu}")


def check_motion(exes, folder):
    # Do not set GSPH_REPLAY here. Both particles start in the wall spring
    # region, fly inward, pass at different z, then separate under gravity.
    scene, points = helpers["make_scene"]([((x, 1168, z), (1, 1, 1)) for x, z in ((24, 896), (1000, 1088))])
    scene.update(xx=8, yy=15, zz=12, mass=1.25, time_step=0.125)
    dt = scene["time_step"]
    rho = scene["mass"] * 315 / (64 * math.pi * H**3)
    pos = [tuple(x * STEP for x in point) for point in points]
    vel = [(0., 0., 0.)] * 2
    windows = {}
    for frame in range(1, 9):
        start = pos
        # Only the first step touches either x wall. The historical speed
        # limiter divides the velocity by six when squared speed exceeds 36.
        ax = 2e7 * (2*H + 0.01 - start[0][0]) / rho if frame == 1 else 0.
        vel = [(vx + sign*ax*dt, vy - 9.8*dt, vz) for (vx, vy, vz), sign in zip(vel, (1, -1))]
        vel = [tuple(x/6 for x in v) if sum(x*x for x in v) > 36 else v for v in vel]
        pos = [tuple(x + u*dt for x, u in zip(p, v)) for p, v in zip(start, vel)]
        if frame in (3, 8):
            state, windows[frame] = compare(exes, folder, f"flight_{frame}", scene, start, frames=frame)
            for row, point in zip(state, sorted(pos)):
                if not all(math.isclose(x, y, abs_tol=2e-5) for x, y in zip(row, point)):
                    raise AssertionError(f"Frame {frame}: wrong wall or gravity response: {row[:3]} vs {point}")
    if windows[3][1][0] >= windows[8][1][0]:
        raise AssertionError(f"Expected the x range to shrink then expand: {windows}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dynamic", type=Path)
    parser.add_argument("fixed", type=Path)
    args = parser.parse_args()
    exes = args.dynamic.resolve(strict=True), args.fixed.resolve(strict=True)
    if exes[0].samefile(exes[1]):
        parser.error("Provide two distinct builds.")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, blocks, _, _ in helpers["CASES"]:
            if name in ("mixed", "cuts", "coincident"):
                _, points = helpers["make_scene"](blocks)
                translated = [(x*STEP+7., y*STEP+4., z*STEP+2.) for x, y, z in points]
                check_fixed(exes, folder, name, translated, compact=True)
        # Cross coarse and micro boundaries in all three dimensions.
        check_fixed(exes, folder, "nonbinary", [
            (2.49 + x, 1.95 + y, 1.23 + z)
            for x in (-0.015, -1e-6, 0., 1e-6, 0.0075)
            for y in (-0.01, 0.004) for z in (-0.009, 0.001)],
            world=(3.125, 2.5, 1.875), h=0.03, compact=True)
        # Mix a dense SMS task, its TRA tail and one point across a
        # coarse-cell boundary. Distinct x coordinates keep matching stable.
        check_fixed(exes, folder, "force", [
            (7.75 + i/512, 4.75 + (5*i % 39)/512, 2.75 + (7*i % 39)/512)
            for i in (*range(1, 40), 67)], compact=True, dt=0.0001)
        check_fixed(exes, folder, "full_extent", [
            (-STEP, 0., 0.), (STEP, STEP, STEP), (12., 10., 9.), (12.+STEP, 10., 9.),
            (3., 1., 8.), (3.+STEP, 1., 8.)])
        check_fixed(exes, folder, "high_index", [
            (2047.875 + i*STEP, 0.5, 0.5) for i in range(16)], world=(2048, 1, 1))
        check_motion(exes, folder)


if __name__ == "__main__":
    main()
