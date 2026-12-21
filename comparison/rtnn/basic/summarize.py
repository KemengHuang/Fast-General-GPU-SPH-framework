"""Check the serial run order and aggregate validated scale measurements."""
import argparse
import csv
from pathlib import Path
from statistics import median


def summarize(path):
    groups = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            case = tuple(row[k] for k in ("points", "density", "seed"))
            groups.setdefault(case, []).append(row)
    if not groups:
        raise ValueError(f"Empty result: {path}")
    for case, rows in groups.items():
        first = rows[0]
        for key in ("sha256", "hits", "mean_neighbors", "at_limit_pct", "warm_repeats"):
            if len({r[key] for r in rows}) != 1:
                raise ValueError(f"Unmatched {key} in {path} {case}")
        modes = [r["mode"] for r in rows if int(r["round"]) == 1]
        rounds = max(int(r["round"]) for r in rows)
        if rounds % 2 or len(set(modes)) != len(modes) or "grid" not in modes:
            raise ValueError(f"Expected balanced experiments in {path} {case}")
        for i in range(1, rounds + 1):
            if [r["mode"] for r in rows if int(r["round"]) == i] != (modes if i % 2 else modes[::-1]):
                raise ValueError(f"Incomplete or out-of-order run in {path} {case}")

        def times(name, key):
            return [float(r[key]) for r in rows if r["mode"] == name]

        for name in modes:
            vals = [r for r in rows if r["mode"] == name]
            result = dict(run=path.stem, points=case[0], density=case[1], seed=case[2],
                          mean_neighbors=round(float(first["mean_neighbors"]), 5),
                          at_limit_pct=round(float(first["at_limit_pct"]), 5),
                          mode=name, rounds=rounds, hits=first["hits"],
                          batches=vals[0]["batches"], grid_bytes=vals[0]["grid_bytes"],
                          tra_pct=round(100*int(vals[0]["tra"])/int(case[0]), 5) if name == "grid" else "")
            for key in ("total", "warm"):
                data = times(name, key + "_ms")
                grid = times("grid", key + "_ms")
                for suffix, func in (("min", min), ("median", median), ("max", max)):
                    result[f"{key}_{suffix}_ms"] = round(func(data), 8)
                result[f"{key}_over_grid"] = round(median(data) / median(grid), 5)
                result[f"{key}_faster_rounds"] = sum(a < b for a, b in zip(data, grid)) if name != "grid" else ""
            yield result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--csv", required=True, type=Path)
    args = p.parse_args()
    rows = [row for path in args.inputs for row in summarize(path)]
    with args.csv.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} summaries, {sum(r['rounds'] for r in rows)} validated runs")


if __name__ == "__main__":
    main()
