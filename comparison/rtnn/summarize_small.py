"""Validate the one-million-particle experiments before publishing GPU-only means."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
from statistics import mean

from profile_sph import MODES, ROOT, STAGES, STATE_FIELDS

TREES = ["granit", "granit_lbvh"]
STEPS = [7, 50, 200]


def read_runs(directory, stem, modes, steps, iterations):
    with (directory / (stem + ".csv")).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    observed = [(int(r.get("step", 0)), int(r["round"]), r["mode"], int(r.get("iteration", 1)))
                for r in rows]
    expected = [(step, rep, m, i + 1) for step in steps for rep in (1, 2)
                for m in (modes if rep == 1 else reversed(modes)) for i in range(iterations)]
    if observed != expected:
        raise ValueError(f"Missing or out-of-order results in {stem}")
    for r in rows:
        if int(r["particles"]) != 1_000_000:
            raise ValueError("Unexpected particle count")
        times = [float(r[k]) for k in STAGES]
        if min(times) < 0 or not math.isclose(sum(times), float(r["total"]), abs_tol=1e-6):
            raise ValueError("Unexpected time in GPU-only total")
        if r["mode"] in TREES:
            passes = 2 if stem == "two_pass" else 1
            if int(r["granit_passes"]) != passes or (passes == 1 and r["pair_retries"] != "0"):
                raise ValueError("Unexpected GRANIT traversal or retry")
        if r["mode"] == "morton_list" and (r["retraced"] != "0" or r["cache_slots"] != "4096"):
            raise ValueError("Unexpected RTNN cache settings or final overflow")
    return rows


def summarize(directory):
    replay = read_runs(directory, "single_pass", MODES, STEPS, 4)
    control = read_runs(directory, "two_pass", TREES, STEPS, 4)
    continuous = read_runs(directory, "continuous", MODES, [0], 1)
    scene_id = hashlib.sha256((ROOT / "assets/scene_1m.json").read_bytes()).hexdigest()
    if any(r["scene_sha256"] != scene_id or r["frames"] != "200" or r["measured"] != "195"
           for r in continuous):
        raise ValueError("Unexpected scene or frame count")
    with (directory / "audit.csv").open(encoding="utf-8") as f:
        audit = {int(r["step"]): r for r in csv.DictReader(f)}
    if int(audit[1]["granit_hits"]) != 1146062736:
        raise ValueError("Unexpected lattice")
    for step in [0, *STEPS]:
        group = [r for r in replay + control if int(r["step"]) == step] if step else continuous
        if step:
            a = audit[step]
            if {r["snapshot"] for r in group} != {a["input_sha256"]}:
                raise ValueError("Snapshots differ across measurement and audit")
            if len({r["candidate_edges"] for r in group if r["mode"] in TREES}) != 1:
                raise ValueError("GRANIT candidate set sizes differ")
            for r in group:
                if r["mode"] != "grid":
                    target = a["dxr_hits" if r["mode"] == "dxr" else "granit_hits"]
                    if r["directed_neighbors"] != target:
                        raise ValueError(f"Hit count mismatch at step {step}")
                for field in STATE_FIELDS:
                    if not math.isclose(float(r[field]), float(group[0][field]), rel_tol=1e-5, abs_tol=1e-7):
                        raise ValueError(f"Physical aggregate mismatch: {field}")
        avg = lambda rows, field: mean(float(r[field]) for r in rows)
        grid = avg([r for r in group if r["mode"] == "grid"], "total")
        for mode in MODES:
            samples = [r for r in group if r["mode"] == mode and r["granit_passes"] != "2"]
            total = avg(samples, "total")
            item = dict(workload="snapshot" if step else "continuous", step=step or "",
                        mode=mode, samples=len(samples) if step else len(samples)*195)
            for rep in ("1", "2"):
                item["round" + rep + "_ms"] = avg([r for r in samples if r["round"] == rep], "total")
            item.update({k + "_ms": avg(samples, k) for k in STAGES})
            item.update(total_ms=total, over_grid=total/grid, two_pass_ms="", time_saved_pct="")
            if mode in TREES and step:
                old = avg([r for r in group if r["mode"] == mode and r["granit_passes"] == "2"], "total")
                item.update(two_pass_ms=old, time_saved_pct=100*(1-total/old))
            yield {k: round(v, 7) if isinstance(v, float) else v for k, v in item.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    results = list(summarize(args.directory))
    with (args.directory / "summary.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for r in results:
        print(r["step"] or "continuous", r["mode"], r["total_ms"], r["over_grid"], r["time_saved_pct"])
