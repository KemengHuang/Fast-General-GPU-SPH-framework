"""Validate a native-order GPU backend against CPU all-pairs SPH and the grid."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import runpy
import struct
import tempfile


helpers = runpy.run_path(str(Path(__file__).resolve().parents[1] / "check_backends.py"))
regression = helpers["regression"]
H, STEP, MASS = (regression[k] for k in ("H", "STEP", "MASS"))
make_scene = helpers["make_scene"]


def cpu_step(scene, pos, vel, ev):
    """Double-precision reference for the unit-box fixtures, including both limiters."""
    dt = scene.get("time_step", 0.003)
    rows = []
    for point in pos:
        row = []
        for j, other in enumerate(pos):
            d = tuple(point[a] - other[a] for a in range(3))
            r2 = sum(x*x for x in d)
            if 1e-12 <= r2 <= H*H:
                row.append((j, d, r2))
        rows.append(row)
    scale = MASS * 315 / (64 * math.pi * H**9)
    rho = [scale * (H**6 + sum((H*H-r2)**3 for _, _, r2 in row)) for row in rows]
    pressure = [scene.get("gas_constant", 1.) * ((r/scene.get("rest_density", 1000.))**7 - 1.)
                for r in rho]
    next_pos, next_vel, next_ev = [], [], []
    for i, row in enumerate(rows):
        force, grad, lap = [0.]*3, [0.]*3, 0.
        for j, d, r2 in row:
            r = math.sqrt(r2)
            t = H*H - r2
            spiky = MASS * 45 / (math.pi * H**6 * rho[j])
            p = spiky * (pressure[i] + pressure[j]) * (H-r)**2 / (2*r)
            viscosity = spiky * scene.get("viscosity", 6.5) * (H-r)
            color = MASS * 945 / (32 * math.pi * H**9 * rho[j])
            for a in range(3):
                force[a] += d[a]*p + (ev[j][a] - ev[i][a])*viscosity
                grad[a] -= color * d[a] * t**2
            lap += 4 * color * t * (r2 - 0.75*t) / rho[i]

        normal = math.sqrt(sum(v*v for v in grad))
        for a in range(3):
            if normal > 0.1:
                force[a] += grad[a] * 0.2 * lap / normal
            for sign, gap in ((1, pos[i][a]-H), (-1, 1-H-pos[i][a])):
                penetration = H + 0.01 - gap
                if penetration > 0:
                    force[a] += sign * 2e7 * penetration - 2e5 * vel[i][a]
        acc = [v/rho[i] for v in force]
        acc[1] -= 9.8
        if sum(v*v for v in acc) > 3e6:
            acc = [v/math.sqrt(3e6) for v in acc]
        v = [vel[i][a] + dt*acc[a] for a in range(3)]
        if sum(x*x for x in v) > 36:
            v = [x/6 for x in v]
        x = [pos[i][a] + dt*v[a] for a in range(3)]
        for a in range(3):
            if x[a] <= H or x[a] >= 1-H:
                x[a] = 2*H+0.01 if x[a] <= H else 1-2*H-0.01
                v[a] *= scene.get("wall_damping", -0.5)
        next_pos.append((*x, 1/rho[i]))
        next_vel.append(tuple(v))
        next_ev.append((*[(v[a] + ev[i][a])/2 for a in range(3)], pressure[i]))
    return next_pos, next_vel, next_ev, list(map(len, rows))


def check(exes, folder, name, scene, points, frames=1, replay=False, moving=False):
    """points use STEP units, matching tests/hybrid_regression.py."""
    n = len(points)
    scene.update(xx=1, yy=1, zz=1)
    path = folder / "scene.json"
    path.write_text(json.dumps(scene), encoding="utf-8")
    pos = [tuple(x*STEP for x in point) for point in points]
    vel = ev = [(0., 0., 0.)]*n
    if moving:
        # Distinct fields detect reading current instead of evaluated velocity.
        vel = [((i-3)/16, (4-i)/32, (i%3-1)/8) for i in range(n)]
        ev = [((i%3-1)/4, (i-2)/8, (1-i)/16) for i in range(n)]
    if replay:
        source = folder / (name + ".input")
        source.write_bytes(b"".join(struct.pack("<4f", *p, 0) for p in pos)
                           + b"".join(struct.pack("<3f", *v) for v in vel)
                           + b"".join(struct.pack("<4f", *v, 0) for v in ev))
        os.environ["GSPH_REPLAY"] = str(source)
    for _ in range(1 if replay else frames):
        pos, vel, ev, counts = cpu_step(scene, pos, vel, ev)
    if name == "viscous_pair":
        expected = helpers["validation"]["pair_density"](scene, frames)
        if not math.isclose(sum(p[3] for p in pos), expected, rel_tol=1e-9):
            raise AssertionError("CPU pair reference mismatch")

    args = ("--scene", path, "--benchmark", str(frames))
    grid = regression["run"](exes[0], *args)
    capture, audit = folder / (name + ".state"), folder / (name + ".counts")
    os.environ.update(GSPH_CAPTURE=str(capture), GSPH_AUDIT_COUNTS=str(audit))
    try:
        output = regression["run"](exes[1], *args)
    finally:
        for key in ("GSPH_CAPTURE", "GSPH_AUDIT_COUNTS", "GSPH_REPLAY"):
            os.environ.pop(key, None)
    marker = re.search(r"^(?:HIPRT-OptiX|cuNSearch|TreeCUDA|PeriDyno) directed neighbors: (\d+)", output, re.MULTILINE)
    if "Hybrid split:" not in grid or not marker or int(marker[1]) != sum(counts):
        raise AssertionError(f"{name}: wrong backend or hit sum\n{output}")
    for flag, label in (("FUSED", "fused"), ("FAST_TRACE", "fast trace"), ("MORTON", "Morton")):
        value = os.environ.get("GSPH_HIPRT_" + flag)
        if "HIPRT-OptiX" in output and value is not None and f"{label} {value}," not in output:
            raise AssertionError(f"{name}: expected {label} {value}\n{output}")
    for text in (grid, output):
        if f"Number of particles: {n}" not in text.splitlines() or ("Replaying fixed SPH input" in text) != replay:
            raise AssertionError(f"{name}: wrong particle count or replay mode\n{text}")
    for i, (a, b) in enumerate(zip(regression["checksum"](grid)[:4], regression["checksum"](output)[:4])):
        if not math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-7):
            raise AssertionError(f"{name}: sum[{i}] grid={a} backend={b}")

    got_counts = struct.unpack(f"<{n}I", audit.read_bytes())
    for i, (a, b) in enumerate(zip(got_counts, counts)):
        if a != b:
            raise AssertionError(f"{name} row {i}: {a} neighbors, expected {b}")
    raw = struct.unpack(f"<{11*n}f", capture.read_bytes())
    offset = 0
    for field, rows, rtol, atol in (("position/1/rho", pos, 1e-5, 2e-7),
                                    ("velocity", vel, 5e-5, 5e-6),
                                    ("evaluated/pressure", ev, 5e-5, 5e-6)):
        for i, row in enumerate(rows):
            for axis, ref in enumerate(row):
                value = raw[offset]
                offset += 1
                if not math.isclose(value, ref, rel_tol=rtol, abs_tol=atol):
                    raise AssertionError(f"{name} {field}[{i},{axis}] backend={value} CPU={ref}")
    print(f"{name} n={n} frames={frames} hits={sum(counts)} passed", flush=True)


def check_hash_boundary(exes, folder):
    # With ds = h and the upstream FP32 origin, the two rightmost particles
    # fall in cells 20 and 22 even though their distance is less than h.
    xs = (0.09785346686840057, 0.20585346221923828, 0.21185345947742462)
    scene = dict(xx=0.552, yy=0.552, zz=0.552, kernel=0.006, interval=5/6,
                 mass=0.000125, gas_constant=1.0, time_step=0.001,
                 fluid_block=[dict(begin_x=0.1, begin_y=0.1, begin_z=0.1,
                                   end_x=0.1125, end_y=0.1025, end_z=0.1025)])
    path, replay, counts = (folder / ("hash_boundary." + ext) for ext in ("json", "bin", "counts"))
    path.write_text(json.dumps(scene), encoding="utf-8")
    replay.write_bytes(b"".join(struct.pack("<4f", x, 0.1, 0.1, 0.) for x in xs) + bytes(28*3))
    os.environ["GSPH_REPLAY"] = str(replay)
    try:
        args = ("--scene", path, "--benchmark", "1")
        grid = regression["run"](exes[0], *args)
        os.environ["GSPH_AUDIT_COUNTS"] = str(counts)
        output = regression["run"](exes[1], *args)
    finally:
        os.environ.pop("GSPH_REPLAY", None)
        os.environ.pop("GSPH_AUDIT_COUNTS", None)
    if struct.unpack("<3I", counts.read_bytes()) != (0, 1, 1):
        raise AssertionError("A close pair across rounded hash cells was missed")
    if not all(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-7) for a, b in
               zip(regression["checksum"](grid)[:4], regression["checksum"](output)[:4])):
        raise AssertionError("Hash boundary state mismatch")
    print("PeriDyno FP32 grid boundary passed", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("grid", type=Path)
    p.add_argument("backend", type=Path)
    args = p.parse_args()
    exes = args.grid.resolve(strict=True), args.backend.resolve(strict=True)
    if exes[0].samefile(exes[1]):
        p.error("Expected two distinct executables")
    for key in ("GSPH_RANGE_ONLY", "GSPH_CAPTURE", "GSPH_REPLAY", "GSPH_AUDIT_COUNTS", "GSPH_AUDIT_IDS"):
        os.environ.pop(key, None)
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        if exes[1].stem == "gsph_peridyno":
            check_hash_boundary(exes, folder)
        for name, blocks, _, _ in regression["CASES"]:
            if name in ("gravity", "wall", "mixed", "coincident"):
                check(exes, folder, name, *make_scene(blocks))
        pair, points = make_scene([((x, 64, 64), (1, 1, 1)) for x in (60, 68)])
        pair.update(rest_density=0.4, gas_constant=3., viscosity=0.1, time_step=0.003)
        check(exes, folder, "viscous_pair", pair, points, frames=7)
        scene, _ = make_scene([((48, 48, 48), (2, 2, 2))])
        points = [(x, y, z) for y, z, dx in ((48, 48, 2**-14), (80, 48, 2**-12),
                  (48, 80, H/STEP), (80, 80, H/STEP + 2**-12)) for x in (48, 48 + dx)]
        check(exes, folder, "cutoffs", scene, points, frames=7, replay=True)
        scene.update(rest_density=0.82, gas_constant=0.8, viscosity=0.31, time_step=0.001)
        points = [(60, 60, 60), (68, 62, 60), (63, 68, 65), (55, 57, 70),
                  (72, 56, 58), (79, 65, 68), (70, 78, 69), (90, 90, 90)]
        check(exes, folder, "asymmetric", scene, points, frames=7, replay=True, moving=True)


if __name__ == "__main__":
    main()
