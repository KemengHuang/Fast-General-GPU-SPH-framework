"""Compare fixed-radius GPU queries on identical, reproducible point clouds."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[3]
GRID = ROOT / "build/local-rtnn/Release/gsph_range.exe"
RTNN = ROOT / "build/rtnn-native/Release/optixNSearch.exe"
MODES = {
    "grid": [],
    "auto": [],
    "direct": ["-ac", "0", "-p", "0", "-ps", "0", "-qs", "0", "-s", "0"],
    "cr8": ["-ac", "0"],
    "split": ["-ac", "0", "-ab", "0"],
    "budget": ["-gmu", "4096"],
    "cr4": ["-ac", "0", "-cr", "4"],
    "cr2": ["-ac", "0", "-cr", "2"],
    "plain": ["-ac", "0", "-cr", "2", "-p", "0", "-s", "0"],
    "no_partition": ["-ac", "0", "-cr", "2", "-p", "0"],
}
FIELDS = ["points", "density", "seed", "sha256", "mean_neighbors", "at_limit_pct",
          "round", "mode", "warm_repeats", "total_ms", "warm_ms", "hits",
          "tra", "sms_tasks", "cells", "grid_bytes", "batches", "sort_ms"]
K, R, SCALE = 50, 2, 512


def keys(ticks):
    """Exact 3D point identity on the integer lattice."""
    if np.min(ticks) < 0 or np.max(ticks) >= 2**21:
        raise ValueError("Coordinates exceed the point ID range")
    x, y, z = ticks.astype(np.int64, copy=False).T
    return (x << 42) | (y << 21) | z


def generate(n, density, seed, path):
    # density is the expected *other* count for an interior point before clipping.
    width = round(SCALE * ((n - 1) * (4 * math.pi / 3) * R**3 / density)**(1/3))
    if width < 1 or width**3 < n:
        raise ValueError("Too few distinct lattice positions")
    rng = np.random.default_rng(seed)
    ticks = rng.integers(width, size=(n, 3), dtype=np.int64)
    while True:
        key = keys(ticks)
        order = np.argsort(key)
        dup = order[1:][np.diff(key[order]) == 0]
        if not dup.size:
            break
        ticks[dup] = rng.integers(width, size=(dup.size, 3))
    # All coordinates are exact multiples of 1/512. For d^2 near 4, squared
    # lattice distances are exact integers in float32 and float64.
    np.savetxt(path, ticks / SCALE, fmt="%.9f", delimiter=",", newline="\n")
    tree = cKDTree(ticks)
    counts = tree.query_ball_point(ticks, np.nextafter(R * SCALE, 0.0),
                                   workers=8, return_length=True)
    return key[order], counts[order], hashlib.sha256(path.read_bytes()).hexdigest()


def measure(mode, cloud, repeats, expected_keys, counts):
    grid = mode == "grid"
    rows = cloud.with_suffix(".bin")
    env = dict(os.environ, RTNN_QUERY_REPEATS=str(repeats), RTNN_VALIDATE="1", RTNN_ROWS=str(rows))
    env.pop("RTNN_GRID_INFO_ONLY", None)
    cmd = [GRID if grid else RTNN, "-f", cloud, "-r", str(R), "-k", str(K), *MODES[mode]]
    p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       errors="replace", env=env, timeout=240)
    out = p.stdout
    if p.returncode or not rows.exists():
        raise RuntimeError(f"{mode} exit {p.returncode}\n{out[-2600:]}")

    def read(pattern, cast=float):
        m = re.search(pattern, out, re.MULTILINE)
        if not m:
            raise RuntimeError(f"{mode} missing {pattern}\n{out[-1600:]}")
        return cast(m[1])

    result = np.fromfile(rows, dtype=[("xyz", "<f4", 3), ("count", "<u4")])
    rows.unlink()
    xyz = result["xyz"] * SCALE
    if not np.all(xyz == np.rint(xyz)):
        raise ValueError("Non-lattice query")
    ids = keys(xyz)
    order = np.argsort(ids)
    if not np.array_equal(ids[order], expected_keys):
        raise ValueError(f"{mode} changed or lost queries")
    target = np.minimum(counts, K)
    actual = result["count"][order]
    bad = np.flatnonzero(actual != target)
    hits = read(r"^hits (\d+)", int)
    if bad.size or hits != int(target.sum()):
        diff = [(int(i), int(actual[i]), int(target[i])) for i in bad[:5]]
        raise ValueError(f"{mode}: {len(bad)} rows disagree with CPU (index, actual, expected) {diff}")
    total = read(r"^time total search time: ([0-9eE+.-]+)")
    warm = read(r"^warm_query_ms ([0-9eE+.-]+)")
    if not (math.isfinite(total) and math.isfinite(warm) and min(total, warm) > 0):
        raise ValueError("Invalid timing")
    extra = [""] * 6
    if grid:
        extra[:2] = [read(r"^TRA (\d+)", int), read(r"SMS tasks (\d+)", int)]
        if not 0 <= extra[0] <= counts.size:
            raise ValueError("Invalid TRA count")
    else:
        required = [f"numPoints: {counts.size}", f"numQueries: {counts.size}", f"K: {K}",
                    f"radius: {R}", "searchMode: radius", "Same P and Q? true",
                    "Auto crRatio? " + ("true" if mode in ("auto", "budget") else "false")]
        if not all(s in out.splitlines() for s in required):
            raise ValueError(f"Unexpected configuration\n{out[:850]}")
        extra[4] = read(r"^active_batches (\d+)", int)
        if mode == "direct":
            extra[2], extra[3], extra[5] = 0, 0, 0
        else:
            extra[2] = read(r"^grid_cells (\d+)", int)
            extra[3] = read(r"grid_bytes (\d+)", int)
            extra[5] = read(r"^time sort and/or partition queries: ([0-9eE+.-]+)")
    return [total, warm, hits, *extra]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--points", type=int, nargs="+", default=[131072])
    ap.add_argument("--density", type=float, nargs="+", default=[8, 64, 256, 1200])
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--modes", nargs="+", choices=MODES, default=["grid", "cr8", "plain"])
    ap.add_argument("--csv", type=Path, required=True)
    args = ap.parse_args()
    if (min(args.points) < 2 or min(args.density) <= 0 or min(args.rounds, args.repeats) < 1
            or len(set(args.modes)) != len(args.modes)):
        ap.error("Use valid sizes, positive counts and unique modes.")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("x", encoding="utf-8", newline="") as f, tempfile.TemporaryDirectory() as temp:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        cloud = Path(temp) / "cloud.txt"
        for n in args.points:
            for d in args.density:
                d = int(d) if int(d) == d else d
                ids, counts, digest = generate(n, d, args.seed, cloud)
                info = [n, d, args.seed, digest, counts.mean(), np.mean(counts >= K) * 100]
                print(f"N={n} D={d} mean={info[4]:.2f} capped={info[5]:.2f}%", flush=True)
                for rep in range(args.rounds):
                    for mode in (args.modes if rep % 2 == 0 else reversed(args.modes)):
                        result = measure(mode, cloud, args.repeats, ids, counts)
                        writer.writerow([*info, rep+1, mode, args.repeats, *result])
                        f.flush()
                        print(f"  {rep+1} {mode} total={result[0]:.4f} warm={result[1]:.5f}", flush=True)


if __name__ == "__main__":
    main()
