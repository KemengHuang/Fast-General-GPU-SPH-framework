"""Measure the upstream write-group parameter using one held-out training snapshot."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profile_sph import ROOT, STAGES, profile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=ROOT/"build/local-cun/Release")
    p.add_argument("--variants", type=Path, default=ROOT/"build/cun-sweep")
    p.add_argument("--scene", type=Path, default=ROOT/"assets/scene_1m.json")
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--csv", type=Path, required=True)
    args = p.parse_args()
    snapshot = args.snapshot.resolve(strict=True)
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    groups = [1, 2, 4, 8, 16, 32]
    logs = args.variants / "profiles"
    logs.mkdir(parents=True, exist_ok=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    reference = None
    with args.csv.open("x", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=["snapshot", "group", "round", "iteration",
                                "edges", *STAGES, "total"], lineterminator="\n")
        writer.writeheader()
        for rep in (1, 2):
            for group in (groups if rep == 1 else reversed(groups)):
                folder = args.base if group == 4 else args.variants / str(group) / "Release"
                log = logs / f"g{group}_{rep}.log"
                samples, state, _, stats = profile(folder.resolve(), "cunsearch", 20, snapshot,
                    log, scene=args.scene.resolve(), particles=snapshot.stat().st_size//44,
                    cache=0, single_pass=False)
                if not re.search(rf"kNeighborhoodQueryWithCountsILi{group}E", log.read_text(encoding="utf8")):
                    raise ValueError(f"Unexpected group in {log}")
                check = (state, stats["directed_neighbors"])
                if reference is not None and check != reference:
                    raise ValueError(f"Differing results in {log}")
                reference = check
                for i, row in enumerate(samples[5:], 1):
                    writer.writerow(dict(snapshot=digest, group=group, round=rep, iteration=i,
                                         edges=check[1], **{k: round(row[k], 7) for k in [*STAGES, "total"]}))
                out.flush()
                print(rep, group, round(statistics.mean(row["total"] for row in samples[5:]), 4), flush=True)


if __name__ == "__main__":
    main()
