"""Run the PeriDyno controls serially, or check and summarize their CSV files."""
import argparse
from collections import defaultdict
import csv
import hashlib
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from profile_sph import STAGES, peri_environment

PERI = [f"peri_{path}_{order}" for order in ("morton", "micro") for path in ("csr", "direct", "tiled")]
MODES = ["grid", "grid_csr", *PERI]
# The 200-step default-scene trajectory uses only the upstream sample ordering.
CASES = {"replay_1m": (MODES, (7, 50, 200), 10), "replay_default": (MODES, (200,), 10),
         "replay_sample": (MODES, (1,), 30), "replay_domain": (MODES, (1,), 20),
         "continuous_1m": (MODES, (), 195), "continuous_default": (MODES[:5], (), 195)}


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def grid_costs(out, logs):
    # Group the two production CUB scans together. The scans in the
    # comparison backends are not part of these Prepare measurements.
    with (out/"grid_costs.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=["case", "round", "iteration", "prepare_ms",
                                "scan_ms", "coarse_ms", "other_prepare_ms", "total_ms"], lineterminator="\n")
        writer.writeheader()
        for case in ("replay_sample", "replay_domain"):
            data = read(out/(case+".csv"))
            rows = [r for r in data if r["mode"] == "grid"]
            for rep in (1, 2):
                kernels = defaultdict(lambda: defaultdict(float))
                log = logs / case / f"step1_{rep}_grid.log"
                for line in log.read_text(encoding="utf8").splitlines():
                    if not line.startswith("GPU_KERNEL "):
                        continue
                    _, frame, phase, ns, name = line.split(" ", 4)
                    if phase != "Prepare" or int(frame) <= 5:
                        continue
                    group = ("scan" if "DeviceScanKernel" in name or "DeviceScanInitKernel" in name else
                             "coarse" if "knBuildCoarseCellsAndBlockReqs" in name else "other")
                    kernels[int(frame)-5][group] += int(ns)*1e-6
                for row in rows:
                    if int(row["round"]) != rep:
                        continue
                    i = int(row["iteration"])
                    parts = kernels[i]
                    if abs(sum(parts.values()) - float(row["prepare"])) > 1.e-6 or parts["scan"] <= 0:
                        raise ValueError(f"Missing grid timings in {log} at {i}")
                    writer.writerow(dict(case=case, round=rep, iteration=i, prepare_ms=row["prepare"],
                                         scan_ms=round(parts["scan"], 7), coarse_ms=round(parts["coarse"], 7),
                                         other_prepare_ms=round(parts["other"], 7), total_ms=row["total"]))


def check_run(log, label, mode, n, frames):
    # The compact and full boxes intentionally share the same binary input.
    # Check each recorded launch independently of the snapshot checksum.
    text = log.read_text(encoding="utf8")
    scene = next((s.partition(": ")[2] for s in text.splitlines() if s.startswith("Loading scene: ")), "")
    expected = label + ".json" if label in ("sample", "domain") else f"scene_{label}.json"
    if Path(scene).name != expected or f"Number of particles: {n}\n" not in text:
        raise ValueError(f"Wrong scene or particle count in {log}")
    if f"GPU_TRACE_FRAMES {frames}\n" not in text:
        raise ValueError(f"Incomplete trace in {log}")
    if mode in PERI and peri_environment(mode, True)[1] not in text:
        raise ValueError(f"Unexpected PeriDyno path in {log}")


def summarize(out, logs):
    records = []
    sparse_digest = None
    for case, (modes, steps, expected) in CASES.items():
        fixed = bool(steps)
        rows = read(out / (case + ".csv"))
        label = case.split("_", 1)[1]
        if fixed:
            checks = read(out / f"check_{label}.csv")
            by_input = {(r["sha256"], r["mode"]): r for r in checks}
            if len(by_input) != len(steps) * (len(modes) - 1):
                raise ValueError(f"Missing row audit for {case}")
            if any(int(r["differing_rows"]) or int(r["cpu_count_differences"] or 0) for r in checks):
                raise ValueError(f"Failed row audit for {case}")
        else:
            expected_scene = hashlib.sha256((ROOT / f"assets/scene_{label}.json").read_bytes()).hexdigest()
        grouped = defaultdict(list)
        if label in ("sample", "domain"):
            hashes = {row["snapshot"] for row in rows}
            if len(hashes) != 1 or (sparse_digest is not None and hashes != sparse_digest):
                raise ValueError("The sparse domain comparison needs identical input particles")
            sparse_digest = hashes
        seen, digests = set(), {}
        for r in rows:
            name = r["mode"]
            rep = int(r["round"])
            if name not in modes or rep not in (1, 2):
                raise ValueError(f"Unexpected round or mode in {case}")
            if fixed:
                step, iteration = int(r["step"]), int(r["iteration"])
                if step not in steps or not 1 <= iteration <= expected:
                    raise ValueError(f"Unexpected step in {case}")
                if digests.setdefault(step, r["snapshot"]) != r["snapshot"]:
                    raise ValueError(f"Snapshot mismatch in {case}")
                if name != "grid":
                    audit = by_input[r["snapshot"], name]
                    if audit["n"] != r["particles"] or (r["directed_neighbors"] and
                                                        audit["edges"] != r["directed_neighbors"]):
                        raise ValueError(f"Invalid count for {name} in {case}")
            else:
                step, iteration = 0, 0
                if (int(r["frames"]) != 200 or int(r["measured"]) != expected
                        or r["scene_sha256"] != expected_scene):
                    raise ValueError(f"Unexpected trajectory in {case}")
            if iteration <= 1:
                prefix = f"step{step}_" if fixed else "run"
                check_run(logs / case / f"{prefix}{rep}_{name}.log", label, name, r["particles"], expected + 5)
            if abs(sum(float(r[k]) for k in STAGES) - float(r["total"])) > 1e-5:
                raise ValueError(f"Stage sum mismatch in {case}")
            seen.add((name, rep, step, iteration))
            grouped[name].append(r)
        required = len(modes) * 2 * (len(steps) * expected if fixed else 1)
        if len(rows) != required or len(seen) != required:
            raise ValueError(f"Incomplete or duplicate samples in {case}")
        base = mean(float(r["total"]) for r in grouped["grid"])
        for name in modes:
            data = grouped[name]
            totals = [float(r["total"]) for r in data]
            by_round = [mean(float(r["total"]) for r in data if int(r["round"]) == rep) for rep in (1, 2)]
            avg = {k: mean(float(r[k]) for r in data) for k in STAGES}
            csr = sum(avg[k] for k in STAGES[:5]) if "csr" in name else ""
            info = dict(case=case, mode=name, steps=2*expected*max(len(steps), 1), **avg,
                        through_csr_ms=csr, round1_ms=by_round[0], round2_ms=by_round[1],
                        mean_gpu_ms=mean(totals), median_gpu_ms=median(totals), ratio_to_grid=mean(totals)/base)
            records.append({k: round(v, 7) if isinstance(v, float) else v for k, v in info.items()})
            print(case, name, round(mean(totals), 4), round(mean(totals)/base, 3), flush=True)
    with (out/"summary.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def execute(script, *args):
    subprocess.run([sys.executable, "-B", HERE/script, *map(str, args)], check=True, cwd=ROOT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", type=Path, default=ROOT/"build/local-peri/Release")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--million-snapshots", type=Path, help="Reuse existing inputs from after 6,49,199 steps.")
    p.add_argument("--default-snapshots", type=Path, help="Reuse an existing input from after 199 steps.")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--logs", type=Path, help="CUPTI log root for an existing run.")
    args = p.parse_args()
    out = args.out.resolve()
    if args.summarize_only:
        summarize(out, args.logs or out/"logs")
        grid_costs(out, args.logs or out/"logs")
        return
    out.mkdir(parents=True, exist_ok=False)
    bins = args.bin.resolve(strict=True)
    for exe in ("gsph", "gsph_grid_csr", "gsph_peridyno"):
        (bins/(exe+".exe")).resolve(strict=True)
    for k in ("GSPH_REPLAY", "GSPH_CAPTURE", "GSPH_AUDIT_IDS", "GSPH_AUDIT_COUNTS", "GSPH_RANGE_ONLY"):
        os.environ.pop(k, None)
    sample = out / "sample"
    execute("make_sample.py", sample)
    for case, (modes, steps, measured) in CASES.items():
        label = case.split("_", 1)[1]
        scene = ROOT / f"assets/scene_{label}.json"
        common = ["--bin", bins, "--modes", *modes, "--rounds", 2, "--logs", out/"logs", "--csv", out/(case+".csv")]
        if not steps:
            n = 1000000 if label == "1m" else 3944312
            execute("../continuous_sph.py", "--scene", scene, "--particles", n, "--frames", measured+5, *common)
            continue
        counts = []
        if label in ("sample", "domain"):
            scene = sample/(label+".json")
            inputs = [sample/"sample.bin"]
            counts = ["--counts", sample/"sample.counts"]
            options = ["--initial-state", *inputs]
        else:
            source = args.million_snapshots if label == "1m" else args.default_snapshots
            folder = source.resolve(strict=True) if source else out/label
            after = [i-1 for i in steps]
            digest = hashlib.sha256(scene.read_bytes()).hexdigest()
            inputs = [folder/f"{digest}-after{i}.bin" for i in after]
            if not source:
                folder.mkdir()
                for i, path in zip(after, inputs):
                    subprocess.run([bins/"gsph.exe", "--scene", scene, "--benchmark", str(i)],
                                   env=dict(os.environ, GSPH_CAPTURE=str(path)), check=True, stdout=subprocess.DEVNULL)
            options = ["--after", *after, "--snapshot-dir", folder, "--reuse-snapshots"]
        execute("../cunsearch/verify.py", "--bin", bins, "--scene", scene, "--snapshots", *inputs,
                *counts, "--modes", *PERI, "--csv", out/f"check_{label}.csv")
        execute("../profile_sph.py", "--scene", scene, *options, "--steps", measured, *common)
    summarize(out, out/"logs")
    grid_costs(out, out/"logs")


if __name__ == "__main__":
    main()
