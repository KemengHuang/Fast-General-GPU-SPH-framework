"""Audit FP32 rounding on every row with differing native CPU/GPU counts."""

import argparse
import csv
import ctypes
import ctypes.util
import hashlib
from itertools import permutations
import os
from pathlib import Path

import numpy as np


# C99 fmaf rounds once to float. Using a double intermediate and casting
# afterwards could double-round a value close to a tie.
fmaf = ctypes.CDLL("ucrtbase" if os.name == "nt" else ctypes.util.find_library("m")).fmaf
fmaf.argtypes = [ctypes.c_float] * 3
fmaf.restype = ctypes.c_float
ORDERS = ["".join(p) for p in permutations("xyz")]
MIN2 = np.float32(1e-12)


def fused_square_add(axis, acc):
    return np.fromiter((fmaf(a, a, b) for a, b in zip(axis, acc)),
                       dtype=np.float32, count=len(acc))


def counts(path, n):
    if path.stat().st_size != 4 * n:
        raise ValueError(f"Expected {n} uint32 counts in {path}")
    return np.fromfile(path, "<u4")


def audit(source, cpu_path, gpu_path, h):
    n, remainder = divmod(source.stat().st_size, 44)
    if not n or remainder:
        raise ValueError(f"Invalid replay snapshot {source}")
    xyz = np.fromfile(source, "<f4", count=4*n).reshape(n, 4)[:, :3]
    if not np.isfinite(xyz).all():
        raise ValueError(f"Non-finite input coordinates in {source}")
    cpu = counts(cpu_path, n)
    gpu = counts(gpu_path, n)
    rows = np.flatnonzero(cpu != gpu)
    matched = dict.fromkeys(ORDERS, 0)
    cpu_only, gpu_only = set(), set()
    max_error = max_spread = 0.0
    witness = ""
    h2 = h * h
    ulp = float(np.spacing(h2))
    guard = np.nextafter(h, np.float32(np.inf))
    x, y, z = xyz.T
    for i in rows:
        # Scan the input directly. The component test is conservative at the
        # radius, independent of each backend's cells, tree and candidate IDs.
        ids = np.flatnonzero((np.abs(x - x[i]) <= guard) &
                             (np.abs(y - y[i]) <= guard) &
                             (np.abs(z - z[i]) <= guard))
        dx, dy, dz = (xyz[i] - xyz[ids]).T
        # Upstream AVX2 with /fp:precise rounds each product and sum.
        cpu_r2 = dx*dx + dy*dy + dz*dz
        host = (ids != i) & (cpu_r2 <= h2)
        if int(host.sum()) != cpu[i]:
            raise ValueError(f"CPU count unexplained at {source.name} row {i}")

        axes = dict(x=dx, y=dy, z=dz)
        for order in ORDERS:
            a, b, c = (axes[key] for key in order)
            r2 = fused_square_add(c, fused_square_add(b, a*a))
            device = (r2 >= MIN2) & (r2 <= h2)
            matched[order] += int(device.sum() == gpu[i])
            # sm_120 visitLeaves variants use FMUL y, FFMA x, FFMA z.
            if order != "yxz":
                continue
            if device.sum() != gpu[i]:
                raise ValueError(f"GPU count unexplained at {source.name} row {i}")
            for k in np.flatnonzero(host != device):
                j = ids[k]
                if r2[k] < MIN2:
                    raise ValueError(f"Lower-cutoff difference at {i}, {j}")
                (cpu_only if host[k] else gpu_only).add((i, j))
                diff = xyz[i].astype(np.float64) - xyz[j].astype(np.float64)
                error = abs(float(np.sum(diff * diff)) - float(h2)) / ulp
                spread = abs(float(cpu_r2[k]) - float(r2[k])) / ulp
                max_spread = max(max_spread, spread)
                if error > max_error or not witness:
                    max_error = error
                    witness = f"{i}/{j}"
    if max_error > 3:
        raise ValueError(f"Difference away from the FP32 outer boundary at {witness}")
    for pairs in (cpu_only, gpu_only):
        if any((j, i) not in pairs for i, j in pairs):
            raise ValueError("Predicted changes are not symmetric in the checked rows")

    return dict(source=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                n=n, radius=float(h), radius2=float(h2), cpu_edges=int(cpu.sum()),
                gpu_edges=int(gpu.sum()), differing_rows=len(rows),
                max_count_delta=int(np.abs(cpu.astype(np.int64) - gpu).max()),
                predicted_cpu_only=len(cpu_only), predicted_gpu_only=len(gpu_only),
                max_boundary_ulp=max_error, max_spread_ulp=max_spread, witness=witness,
                **{f"matched_{order}": hits for order, hits in matched.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, nargs="+", required=True)
    parser.add_argument("--cpu", type=Path, nargs="+", required=True)
    parser.add_argument("--gpu", type=Path, nargs="+", required=True)
    parser.add_argument("--radius", type=np.float32, default=np.float32(0.03))
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if not len(args.snapshots) == len(args.cpu) == len(args.gpu):
        parser.error("Supply one CPU and one GPU count file per snapshot")
    if not np.isfinite(args.radius) or args.radius <= 0:
        parser.error("Expected a finite positive radius")
    records = [audit(*paths, args.radius) for paths in zip(args.snapshots, args.cpu, args.gpu)]
    with args.csv.open("x", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
