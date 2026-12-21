"""Compare the bundled RTNN example with the hybrid grid, without any SPH stages."""
import argparse
from collections import Counter
import csv
import math
import os
from pathlib import Path
import re
from statistics import median
import struct
import subprocess


ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "reference/rtnn/src/samplepc.txt"
NUMBER = r"([0-9.eE+-]+)"


def fp32(values):
    return struct.unpack("=3f", struct.pack("=3f", *map(float, values)))


def reference(path):
    points = [fp32(line.split(",")) for line in path.read_text().splitlines()]
    pairs = Counter((p, q) for p in points for q in points
                    if sum((a - b) ** 2 for a, b in zip(p, q)) < 4)
    if len(points) != 8 or sum(pairs.values()) != 16:
        raise ValueError("Expected the bundled 8-point samplepc.txt.")
    return pairs


def measure(exe, flags, repeats, sample, pairs):
    env = dict(os.environ, RTNN_QUERY_REPEATS=str(repeats))
    env.pop("RTNN_GRID_INFO_ONLY", None)
    p = subprocess.run([exe, "-f", sample, *flags], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, errors="replace", env=env, timeout=180)
    output = p.stdout
    if p.returncode:
        raise RuntimeError(f"{exe} exited with {p.returncode}\n{output}")

    def value(key):
        match = re.search(r"^" + key + NUMBER, output, re.MULTILINE)
        if not match or not math.isfinite(float(match[1])) or float(match[1]) <= 0:
            raise RuntimeError(f"Missing or invalid {key}\n{output}")
        return float(match[1])

    if "numPoints:" in output:
        required = ("numPoints: 8", "numQueries: 8", "searchMode: radius", "radius: 2",
                    "K: 50", "Same P and Q? true", "Query partition? true",
                    "Auto crRatio? " + ("false" if "-ac" in flags else "true"))
        if not all(line in output.splitlines() for line in required):
            raise RuntimeError(f"Unexpected RTNN configuration\n{output}")
    elif "TRA 8 SMS tasks 0" not in output:
        raise RuntimeError(f"Expected the 8-point grid run\n{output}")
    actual = Counter()
    for line in output.splitlines():
        if line.startswith("pair "):
            row = line.split()[1:]
            actual[fp32(row[:3]), fp32(row[3:])] += 1
    if actual != pairs or value("hits ") != sum(pairs.values()):
        raise RuntimeError(f"Unexpected directed pairs: {actual - pairs}, missing {pairs - actual}\n{output}")
    plan = re.search(r"grid_cells (\d+) grid_bytes (\d+) free_bytes (\d+)", output)
    grid = (*plan.groups(), value("time sort and/or partition queries: ")) if plan else ("",) * 4
    return (int(value("hits ")), value("time total search time: "),
            value("query_ms "), value("warm_query_ms "), *grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, default=ROOT / "build/local-rtnn/Release/gsph_range.exe")
    parser.add_argument("--native", type=Path, default=ROOT / "build/rtnn-native/Release/optixNSearch.exe")
    parser.add_argument("--sample", type=Path, default=SAMPLE)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=2000)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fixed", action="store_true", help="Use RTNN -ac 0, keeping crRatio=8.")
    group.add_argument("--reserve-mib", type=int, help="Pass occupied GPU memory to RTNN via -gmu.")
    args = parser.parse_args()
    if args.rounds < 1 or args.repeats < 1 or (args.reserve_mib is not None and args.reserve_mib < 0):
        parser.error("Use positive rounds/repeats and a nonnegative memory reservation.")
    flags = []
    if args.fixed:
        flags = ["-ac", "0"]
    if args.reserve_mib is not None:
        flags = ["-gmu", str(args.reserve_mib)]
    cases = [("grid", args.grid, []), ("rtnn", args.native, flags)]
    pairs = reference(args.sample)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["round", "backend", "extra_args", "warm_repeats", "hits", "total_ms",
                         "first_query_ms", "warm_query_ms", "rtnn_cells", "rtnn_grid_bytes",
                         "cuda_free_bytes", "rtnn_sort_partition_ms"])
        stats = {name: [] for name, _, _ in cases}
        for r in range(args.rounds):
            for name, exe, extra in (cases if r % 2 == 0 else reversed(cases)):
                row = measure(exe, extra, args.repeats, args.sample, pairs)
                writer.writerow([r + 1, name, " ".join(extra), args.repeats, *row])
                f.flush()
                stats[name].append(row[1:4])
                print(r + 1, name, row, flush=True)
    medians = {name: tuple(map(median, zip(*times))) for name, times in stats.items()}
    for name, (total, first, warm) in medians.items():
        print(f"{name} median total {total:.6g} ms, first query {first*1000:.6g} us, "
              f"warm query {warm*1000:.6g} us")
    print("RTNN/grid ratios (total, first, warm):",
          *(round(b / a, 4) for a, b in zip(medians["grid"], medians["rtnn"])))


if __name__ == "__main__":
    main()
