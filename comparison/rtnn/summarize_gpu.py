"""Summarize matched GPU-only profiles; retain wall timing only as an audit column."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean

from profile_sph import MODES, STAGES


def summarize(path):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty profile {path}")
    for step in dict.fromkeys(r["step"] for r in rows):
        group = [r for r in rows if r["step"] == step]
        if len({r["snapshot"] for r in group}) != 1:
            raise ValueError("Mixed input states")
        rounds = max(int(r["round"]) for r in group)
        amount = max(int(r["iteration"]) for r in group)
        order = [(str(i), m, str(j)) for i in range(1, rounds + 1)
                 for m in (MODES if i % 2 else reversed(MODES)) for j in range(1, amount + 1)]
        if rounds % 2 or [(r["round"], r["mode"], r["iteration"]) for r in group] != order:
            raise ValueError(f"Incomplete or unbalanced profile at step {step}")
        grid = mean(float(r["total"]) for r in group if r["mode"] == "grid")
        for mode in MODES:
            samples = [r for r in group if r["mode"] == mode]
            for r in samples:
                t = sum(float(r[k]) for k in STAGES)
                if not math.isclose(t, float(r["total"]), abs_tol=1e-6):
                    raise ValueError("Non-computational time in GPU total")
            result = dict(step=step, mode=mode, samples=len(samples))
            for k in [*STAGES, "total"]:
                result[k + "_ms"] = mean(float(r[k]) for r in samples)
            total = result["total_ms"]
            result["over_grid"] = total / grid
            result["min_ms"] = min(float(r["total"]) for r in samples)
            result["max_ms"] = max(float(r["total"]) for r in samples)
            result["profiled_wall_ms"] = mean(float(r["profiled_wall_mean_ms"]) for r in samples)
            result["gap_ms"] = result["profiled_wall_ms"] - total
            result["excluded_aux_kernel_ms"] = mean(float(r["excluded"]) for r in samples)
            yield {k: round(v, 7) if isinstance(v, float) else v for k, v in result.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--csv", type=Path, required=True)
    args = p.parse_args()
    summaries = [r for path in args.inputs for r in summarize(path)]
    with args.csv.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summaries[0], lineterminator="\n")
        w.writeheader()
        w.writerows(summaries)
    for r in summaries:
        print(r["step"], r["mode"], r["total_ms"], "ms", r["over_grid"], "x grid")
