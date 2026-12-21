"""Summarize balanced GPU measurements and cross-check them against separate CSR audits."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, median


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def summarize(folder, prefix, case):
    fixed = case.startswith("replay_")
    stem = prefix + case
    rows = read(folder / (stem + ".csv"))
    expected = {"grid", "grid_csr", "cunsearch_sorted" if prefix else "cunsearch",
                "treens_cuda_sorted" if prefix else "treens_cuda"}
    if fixed:
        audit = read(folder / (stem.replace("replay_", "check_") + ".csv"))
        checked = {(r["mode"], r["sha256"]): r for r in audit}
    groups = defaultdict(list)
    snapshots = set()
    for r in rows:
        if r["mode"] not in expected:
            raise ValueError(f"Unexpected backend in {stem}")
        key = r["snapshot"] if fixed else r["scene_sha256"]
        if fixed and r["mode"] != "grid":
            a = checked[r["mode"], key]
            if a["differing_rows"] != "0" or r["directed_neighbors"] != a["edges"]:
                raise ValueError(f"Audit mismatch in {stem}")
        if not fixed and (int(r["frames"]) != 200 or int(r["measured"]) != 195):
            raise ValueError(f"Unexpected trajectory length in {stem}")
        snapshots.add(key)
        groups[r["mode"]].append(r)
    if set(groups) != expected or len(snapshots) != (3 if case == "replay_1m" else 1):
        raise ValueError(f"Incomplete comparison in {stem}")
    sample_keys = None
    baseline = mean(float(r["total"]) for r in groups["grid"])
    for mode, group in groups.items():
        keys = {(r.get("snapshot", ""), int(r["round"]), r.get("iteration", "")) for r in group}
        if len(keys) != len(group) or (sample_keys is not None and sample_keys != keys):
            raise ValueError(f"Unbalanced sample set in {stem}")
        sample_keys = keys
        rounds = {rep for _, rep, _ in keys}
        if sorted(rounds) != list(range(1, max(rounds)+1)) or len(rounds) % 2:
            raise ValueError(f"Incomplete rounds in {stem}")
        times = [float(r["total"]) for r in group]
        by_round = [mean(float(r["total"]) for r in group if int(r["round"]) == rep) for rep in rounds]

        def avg(*fields):
            return mean(sum(float(r[k]) for k in fields) for r in group)

        # The grid traverses neighbors while solving and does not produce a count buffer.
        index = avg("prepare", "build")
        search = avg("prepare", "build", "count")
        csr = avg("prepare", "build", "count", "scan", "scatter")
        physics = avg("density", "force", "integrate")
        if abs(csr + physics - mean(times)) > 1e-5:
            raise ValueError(f"Stage accounting mismatch for {mode}")
        result = dict(case=stem, mode=mode, rounds=len(rounds), steps=len(group) * (1 if fixed else 195),
                      prepare_index_ms=index, through_count_ms=search if mode != "grid" else "",
                      scatter_ms=avg("scatter") if mode != "grid" else "",
                      through_csr_ms=csr if mode != "grid" else "", density_ms=avg("density"),
                      force_ms=avg("force"), integrate_ms=avg("integrate"), mean_gpu_ms=mean(times),
                      median_gpu_ms=median(times), min_round_mean_ms=min(by_round),
                      max_round_mean_ms=max(by_round), ratio_to_grid=mean(times)/baseline)
        yield {k: round(v, 7) if isinstance(v, float) else v for k, v in result.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path(__file__).resolve().parents[1]/"results/cunsearch")
    p.add_argument("--csv", type=Path, required=True)
    args = p.parse_args()
    ordered = ["replay_1m", "replay_default", "replay_sample", "continuous_1m", "continuous_default"]
    records = [r for prefix, cases in (("ordered_", ordered), ("", ordered[:-1]))
               for case in cases for r in summarize(args.folder, prefix, case)]
    with args.csv.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    for r in records:
        print(r["case"], r["mode"], round(r["mean_gpu_ms"], 4), round(r["ratio_to_grid"], 3))


if __name__ == "__main__":
    main()
