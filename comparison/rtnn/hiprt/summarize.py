"""Check paired workloads, controls and independent audits. Report active GPU time."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profile_sph import HIP_PROFILES, STAGES, STATE_FIELDS

MAIN = ["grid", "hip_reference", "hip_fused_build", "hip_fused", "morton_list"]
ORDER = ["grid", "hip_fused_build", "hip_fused_build_ordered", "hip_fused_ordered"]


def load(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def summarized(path, modes, steps, rounds, iterations, particles, audit):
    data = load(path)
    continuous = steps == [0]
    order = [(step, r, name, i) for step in steps for r in range(1, rounds+1)
             for name in (modes if r % 2 else reversed(modes)) for i in range(1, iterations+1)]
    actual = [(int(x.get("step", 0)), int(x["round"]), x["mode"], int(x.get("iteration", 1)))
              for x in data]
    if actual != order:
        raise ValueError(f"Missing or out-of-order runs in {path}")
    for step in steps:
        cases = [x for x in data if int(x.get("step", 0)) == step]
        hashes = {r["scene_sha256" if continuous else "snapshot"] for r in cases}
        if len(hashes) != 1:
            raise ValueError(f"Input mismatch in {path}")
        digest = hashes.pop()
        for r in cases:
            if int(r["particles"]) != particles or not math.isclose(
                    sum(float(r[k]) for k in STAGES), float(r["total"]), abs_tol=1e-6):
                raise ValueError("Invalid workload or stage total")
            if r["mode"] in HIP_PROFILES:
                if r["directed_neighbors"]:
                    raise ValueError("Diagnostics must be disabled in a timed call")
                if not continuous and (digest, r["mode"]) not in audit:
                    raise ValueError("No independent count audit for this input")
            if continuous:
                if int(r["frames"]) != 200 or int(r["measured"]) != 195:
                    raise ValueError("Unexpected continuous run length")
            elif not all(math.isclose(float(r[k]), float(cases[0][k]), rel_tol=1e-5, abs_tol=1e-7)
                         for k in STATE_FIELDS):
                raise ValueError("Physical state mismatch")
        grid = mean(float(r["total"]) for r in cases if r["mode"] == "grid")
        for mode in modes:
            sample = [r for r in cases if r["mode"] == mode]
            result = dict(source=path.name, step=step or "continuous", mode=mode, particles=particles,
                          rounds=rounds, samples=rounds*(195 if continuous else iterations))
            for stage in [*STAGES, "total"]:
                result[stage+"_ms"] = mean(float(r[stage]) for r in sample)
            means = [mean(float(x["total"]) for x in sample if int(x["round"]) == r)
                     for r in range(1, rounds+1)]
            result.update(min_round_ms=min(means), max_round_ms=max(means),
                          over_grid=result["total_ms"]/grid)
            yield {k: round(v, 7) if isinstance(v, float) else v for k, v in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    root = args.folder
    audit = set()
    for file in ("audit.csv", "ordered_audit.csv"):
        for r in load(root/file):
            if int(r["differing_rows"]) or int(r["changed_floats"]):
                raise ValueError(f"Audit disagreement in {file}")
            audit.add((r["sha256"], r["mode"]))
    if len(audit) != 25:
        raise ValueError("Expected 5 inputs and 5 modes")
    result = []
    for spec in [
        ("amd.csv", MAIN, [1], 4, 50, 131072),
        ("million_gpu.csv", MAIN, [7, 50, 200], 2, 5, 1000000),
        ("default_gpu.csv", MAIN, [200], 2, 4, 3944312),
        ("continuous_gpu.csv", MAIN, [0], 2, 1, 1000000),
        ("ordered_gpu.csv", ORDER, [0], 2, 1, 1000000),
        ("amd_order.csv", ORDER, [1], 4, 50, 131072),
        ("million_order.csv", ORDER, [7, 50, 200], 2, 5, 1000000),
        ("default_order.csv", ORDER, [200], 2, 4, 3944312),
    ]:
        result.extend(summarized(root/spec[0], *spec[1:], audit))
    with (root/"summary.csv").open("x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=result[0], lineterminator="\n")
        w.writeheader()
        w.writerows(result)
    for r in result:
        print(r["source"], r["step"], r["mode"], r["total_ms"], r["over_grid"])


if __name__ == "__main__":
    main()
