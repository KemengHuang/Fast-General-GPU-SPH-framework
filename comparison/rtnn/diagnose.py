"""Isolate the original RTNN radius programs and the cost of cache misses on a shared snapshot."""

import argparse
import csv
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

from compare import ROOT, SCENE, run


def profile(exe, cache, replay=None):
    env = dict(os.environ, GSPH_RANGE_ONLY="0", GSPH_RANGE_TRANSPOSED="0",
               GSPH_RTNN_FIRST_HIT="0", GSPH_RTNN_CACHE=str(cache),
               GSPH_RTNN_PROBE=str(int(not replay)), GSPH_RTNN_FORCE_TIMING=str(int(bool(replay))))
    env.pop("GSPH_CAPTURE", None)
    env.pop("GSPH_REPLAY", None)
    if replay:
        env["GSPH_REPLAY"] = str(replay)
    output = subprocess.check_output([exe, "--benchmark", "10" if replay else "1", "--scene", SCENE],
                                     text=True, errors="replace", env=env, timeout=300)
    if ("Replaying fixed SPH input" in output) != bool(replay):
        raise RuntimeError(output)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid-bin", type=Path, default=ROOT / "build/local-rtnn/Release")
    p.add_argument("--probe", type=Path, default=ROOT / "build/local-rtnn-probe/Release/gsph_rtnn.exe")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "reference.csv").open("x", newline="", encoding="utf-8") as f:
        output = profile(args.probe, 1280)
        rows = re.findall(r"Probe (\w+) K (\d+) hits (\d+) IS_calls (\d+) ms ([.0-9eE+-]+)", output)
        if len(rows) != 6:
            raise RuntimeError(output)
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["program", "limit", "hits", "intersection_calls", "ms"])
        for program, limit, hits, calls, ms in rows:
            w.writerow([program, limit if program == "original" else "", hits,
                        calls if program == "count" else "", ms])
            print(program, limit, hits, calls, ms, flush=True)
    with tempfile.TemporaryDirectory() as temp, (args.out / "force.csv").open(
            "x", newline="", encoding="utf-8") as f:
        replay = Path(temp) / "snapshot.bin"
        run(args.grid_bin, "grid", 199, False, False, capture=replay)
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["capacity", "hits", "retraced", "cached_ms", "retrace_ms"])
        total = None
        for capacity in (1280, 1536, 1536, 1280):
            output = profile(args.probe, capacity, replay)
            times = re.findall(r"Force probe cached_ms ([.0-9eE+-]+) retrace_ms ([.0-9eE+-]+)", output)
            hits = int(re.search(r"RTNN directed neighbors: (\d+)", output)[1])
            overflow = int(re.search(r"RTNN retraced queries: (\d+)", output)[1])
            if len(times) != 10 or (total is not None and total != hits):
                raise RuntimeError(output)
            total = hits
            means = [statistics.mean(map(float, column)) for column in zip(*times[5:])]
            w.writerow([capacity, hits, overflow, *means])
            print(capacity, hits, overflow, *means, flush=True)


if __name__ == "__main__":
    main()
