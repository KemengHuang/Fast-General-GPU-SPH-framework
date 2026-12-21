"""Check paired runs and summarize the default-scene whole-SPH comparison."""

import argparse
import csv
from pathlib import Path
import math
from statistics import mean


def paired(path, names, frames, workload, rounds=2):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    expected = [(r, k) for r in range(1, rounds + 1) for k in (names if r == 1 else reversed(names))]
    if [(int(row["round"]), row["backend"]) for row in rows] != expected:
        raise ValueError(f"Expected {rounds} complete runs of {names} in {path}")
    grouped = {k: [] for k in names}
    for row in rows:
        mode = row["backend"]
        if (row["workload"] != workload or int(row["particles"]) != 3944312
                or int(row["iterations"]) != frames or int(row["measured"]) != frames - 5):
            raise ValueError(f"Unexpected workload: {row}")
        if not all(math.isfinite(float(row[k])) and float(row[k]) > 0 for k in
                   ("ms", "sum_x", "sum_y", "sum_z", "sum_inverse_density")):
            raise ValueError(f"Invalid timing or state in {row}")
        if mode.startswith("granit"):
            builds, refits, reused = (int(row[k]) for k in ("builds", "refits", "reused_frames"))
            edges = int(row["candidate_edges"])
            if (builds + refits + reused != frames or edges % 2 or
                    int(row["final_directed_neighbors"]) > edges):
                raise ValueError(f"Invalid tree statistics in {row}")
            if workload != "sph" and builds != frames:
                raise ValueError("Snapshot replay must rebuild the index.")
        grouped[mode].append(row)

    baseline = mean(float(r["ms"]) for r in grouped["grid"])
    for mode, runs in grouped.items():
        t = [float(r["ms"]) for r in runs]
        result = dict(source=path.name, workload=workload, backend=mode,
                      round1_ms=t[0], round2_ms=t[1] if len(t)>1 else "", mean_ms=round(mean(t), 6),
                      fps=round(1000/mean(t), 5), over_grid=round(mean(t)/baseline, 5))
        for stage in ("arrange", "density", "force"):
            key = f"warmup_{stage}_ms"
            result[key] = round(mean(float(r[key]) for r in runs), 6)
        for field in ("sum_x", "sum_y", "sum_z", "sum_inverse_density"):
            worst = max(abs(float(a[field])/float(b[field])-1) for a, b in zip(runs, grouped["grid"]))
            result["max_relative_" + field] = f"{worst:.7g}"
            if workload != "sph" and worst > 1e-5:
                raise ValueError(f"Replay failed for {mode}: {field} relative error {worst}")
        yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    d = args.directory
    summary = [
        *paired(d / "sph200.csv", ["grid", "dxr", "granit_skin", "morton_list"], 200, "sph"),
        *paired(d / "lbvh200.csv", ["grid", "granit_lbvh_skin"], 200, "sph", rounds=1),
        *paired(d / "replay_five.csv", ["grid", "morton_list", "dxr", "granit", "granit_lbvh"],
                11, "replay_grid_199"),
    ]
    with (d / "summary.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(row["source"], row["backend"], row["mean_ms"], row["fps"], row["over_grid"])


if __name__ == "__main__":
    main()
