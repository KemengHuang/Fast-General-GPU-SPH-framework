"""Independent lattice-scene audit of three native-order SPH backends."""

import argparse
import csv
import hashlib
import itertools
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from scipy.spatial import cKDTree

from compare import ROOT, SCENE

H = np.float32(0.03)
H2 = H * H
MIN2 = np.float32(1e-12)


def simulate(folder, name, n, target, scene, replay=None, counts=None):
    env = dict(os.environ, GSPH_GRANIT_SKIN="0", GSPH_RANGE_ONLY="0", GSPH_CAPTURE=str(target))
    for key, value in (("GSPH_REPLAY", replay), ("GSPH_AUDIT_COUNTS", counts)):
        env.pop(key, None)
        if value is not None:
            env[key] = str(value)
    text = subprocess.check_output([folder / (name + ".exe"), "--scene", scene, "--benchmark", str(n)],
                                   env=env, timeout=180, stderr=subprocess.STDOUT, text=True, errors="replace")
    particles = int(re.search(r"Number of particles: (\d+)", text)[1])
    if target.stat().st_size != particles * 44 or bool(replay) != ("Replaying fixed SPH input" in text):
        raise RuntimeError(text)
    if counts is not None:
        data = np.fromfile(counts, "<u4")
        if data.size != particles or int(data.sum()) != int(re.search(r"directed neighbors: (\d+)", text)[1]):
            raise RuntimeError(text)
        return data


def state(path):
    raw = np.fromfile(path, "<f4")
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite replay state")
    n = raw.size // 11
    return (raw[:4*n].reshape(-1, 4), raw[4*n:7*n].reshape(-1, 3),
            raw[7*n:].reshape(-1, 4))


def alternatives(delta):
    # A float32 product is exact in float64. Rounding at each accumulation
    # models the choice of a rounded first product and two fused operations.
    squares = np.square(delta.astype(np.float64)).T
    for indices in itertools.permutations(range(3)):
        a, b, c = squares[list(indices)]
        tag = "".join("xyz"[axis] for axis in indices)
        for method, value in (
            ("fma_", np.float32(np.float32(np.float32(a) + b) + c)),
            ("add_", np.float32(a) + np.float32(b) + np.float32(c)),
        ):
            yield method + tag, int(np.count_nonzero((value >= MIN2) & (value <= H2)))


def validate_rows(positions, dxr, granit):
    rows = np.flatnonzero(dxr != granit)
    if not rows.size:
        return 0, 0, "same", "same", 0
    # Recompute every discrepant row. The spatial index is only a broad phase.
    xyz = positions[:, :3].astype(np.float64)
    tree = cKDTree(xyz)
    possible = [None, None]
    max_ulps = 0.
    ambiguous = 0
    for i in rows:
        candidates = tree.query_ball_point(xyz[i], float(H) + 1e-6)
        delta = (xyz[i] - xyz[candidates]).astype(np.float32)
        r2 = (delta.astype(np.float64)**2).sum(axis=1)
        ulps = np.minimum(np.abs(r2 - float(H2)) / np.spacing(H2),
                          np.abs(r2 - float(MIN2)) / np.spacing(MIN2))
        edge = ulps <= 3
        certain = np.count_nonzero((r2 >= MIN2) & (r2 <= H2) & ~edge)
        if min(dxr[i], granit[i]) < certain or max(dxr[i], granit[i]) > certain + edge.sum():
            raise ValueError(f"Non-boundary mismatch at {i}")
        ambiguous += int(edge.sum())
        max_ulps = max(max_ulps, float(ulps[edge].max()))
        options = dict(alternatives(delta))
        for index, values in enumerate((dxr, granit)):
            fits = {k for k, v in options.items() if v == values[i]}
            if not fits:
                raise ValueError(f"No FP32 order explains count {values[i]} for row {i}")
            possible[index] = fits if possible[index] is None else possible[index] & fits
    return len(rows), ambiguous, *["|".join(sorted(x)) or "mixed" for x in possible], max_ulps


def audit(folder, temp, after, scene, snapshots):
    replay = temp / "input.bin"
    if after and snapshots:
        replay = (snapshots / f"{hashlib.sha256(scene.read_bytes()).hexdigest()}-after{after}.bin").resolve(strict=True)
    elif after:
        simulate(folder, "gsph", after, replay, scene)
    results = {}
    for mode in ("dxr", "granit", "granit_lbvh"):
        path = temp / (mode + ".bin")
        counts = simulate(folder, "gsph_" + mode, 1, path, scene, replay if after else None,
                          temp / (mode + ".counts"))
        results[mode] = (counts, *state(path))
    a, b, c = results["dxr"], results["granit"], results["granit_lbvh"]
    if not np.array_equal(b[0], c[0]):
        raise ValueError(f"GRANIT hardware vs software count mismatch in {np.count_nonzero(b[0] != c[0])} rows")
    if after:
        discrepancy = validate_rows(state(replay)[0], a[0], b[0])
    else:
        # Both project scenes use a cubic lattice and spacing = 0.15h.
        side = round(len(a[0])**(1/3))
        expected = sum((side-abs(x))*(side-abs(y))*(side-abs(z))
                       for x,y,z in itertools.product(range(-6,7), repeat=3)
                       if 0 < x*x+y*y+z*z <= 44)
        if (side**3 != len(a[0]) or a[0].sum() != expected or not np.array_equal(a[0], b[0])
                or a[0].min() != 210 or a[0].max() != 1236):
            raise ValueError("Inconsistent first-frame lattice")
        discrepancy = (0, 0, "same", "same", 0)
    result = dict(step=after+1, input_sha256=hashlib.sha256((replay if after else scene).read_bytes()).hexdigest(),
                  dxr_hits=int(a[0].sum()), granit_hits=int(b[0].sum()), lbvh_hits=int(c[0].sum()),
                  differing_rows=discrepancy[0], near_boundary_entries=discrepancy[1],
                  dxr_possible_orders=discrepancy[2], granit_possible_orders=discrepancy[3],
                  max_boundary_ulps=discrepancy[4])
    for key, x, y in (("position", a[1][:,:3], b[1][:,:3]), ("inv_density", a[1][:,3], b[1][:,3]),
                      ("velocity", a[2], b[2]), ("pressure", a[3][:,3], b[3][:,3])):
        diff = x.astype(np.float64) - y
        result[key + "_rms"] = float(np.sqrt(np.mean(diff**2)))
        result[key + "_max_abs"] = float(np.max(np.abs(diff)))
    for key, x, y in (("position", b[1][:,:3], c[1][:,:3]), ("inv_density", b[1][:,3], c[1][:,3]),
                      ("velocity", b[2], c[2]), ("pressure", b[3][:,3], c[3][:,3])):
        diff = x.astype(np.float64) - y
        result["trees_" + key + "_rms"] = float(np.sqrt(np.mean(diff**2)))
        result["trees_" + key + "_max_abs"] = float(np.max(np.abs(diff)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=ROOT / "build/local-rtnn/Release")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--snapshot-dir", type=Path)
    parser.add_argument("--after", type=int, nargs="+", default=[0, 49, 199])
    args = parser.parse_args()
    with args.csv.open("x", encoding="utf-8", newline="") as f:
        writer = None
        for after in args.after:
            with tempfile.TemporaryDirectory() as temp:
                result = audit(args.bin, Path(temp), after, args.scene.resolve(strict=True), args.snapshot_dir)
                print(result, flush=True)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=result, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(result)
                f.flush()
