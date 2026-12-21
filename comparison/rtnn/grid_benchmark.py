"""Compare adaptive and full grids on identical inputs, then independent trajectories."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from statistics import mean, median

from profile_sph import ROOT, STATE_FIELDS, profile

GRID = re.compile(r"^Search grid: (\w+) world=([0-9,]+) origin=([0-9,]+) size=([0-9,]+) capacity=(\d+)$", re.M)


def dimensions(value):
    return tuple(map(int, value.split(",")))


def snapshot(folder, scene, after):
    digest = hashlib.sha256(scene.read_bytes()).hexdigest()
    return folder / f"{digest}-after{after}.bin"


def ensure_inputs(cases, out, fixed):
    """Reuse the archived snapshots if present, otherwise build local ones."""
    prepared = {}
    sparse = out / "sample"
    for name, (scene, source, n, steps) in cases.items():
        if name.startswith("sparse_"):
            if not scene.is_file() or not source.is_file():
                if not sparse.exists():
                    subprocess.run([sys.executable, "-B", Path(__file__).parent/"peridyno/make_sample.py",
                                    sparse], check=True)
                scene, source = sparse/scene.name, sparse/source.name
        elif source is not None and not source.is_file():
            after = int(name.rsplit("_", 1)[1]) - 1
            source = out/source.name
            env = dict(os.environ, GSPH_CAPTURE=str(source.resolve()), GSPH_RANGE_ONLY="0")
            env.pop("GSPH_REPLAY", None)
            subprocess.run([fixed/"gsph.exe", "--scene", scene, "--benchmark", str(after)],
                           env=env, stdout=subprocess.DEVNULL, check=True, timeout=300)
        if source and source.stat().st_size != n * 44:
            raise ValueError(f"Invalid input {source}")
        prepared[name] = (scene, source, n, steps)
    return prepared


def run_case(folder, mode, scene, source, n, steps, log):
    samples, state, wall, meta = profile(folder, "grid", steps+5, source, log, scene=scene,
                                          particles=n, cache=0, single_pass=False)
    output = log.read_text(encoding="utf-8")
    marker = GRID.search(output)
    if not marker or marker[1] != mode:
        raise ValueError(f"Expected a {mode} grid in {log}")
    world, origin, size = map(dimensions, marker.groups()[1:4])
    cells = math.prod(size)
    capacity = int(marker[5])
    if not (0 < cells <= capacity <= math.prod(world)) or any(
            a+b > c for a, b, c in zip(origin, size, world)):
        raise ValueError(f"Invalid grid window in {log}")
    if mode == "fixed" and size != world:
        raise ValueError(f"Fixed grid was cropped in {log}")
    retries = int(re.search(r"^Search grid retries: (\d+)", output, re.M)[1])
    split = re.search(r"^Hybrid split: (\d+) TRA particles, (\d+) SMS tasks", output, re.M)
    if source and retries:
        raise ValueError(f"Unexpected retry on a fixed input in {log}")
    scans = [0.] * len(samples)
    for line in output.splitlines():
        if line.startswith("GPU_KERNEL ") and "DeviceScan" in line:
            _, frame, phase, ns, _ = line.split(" ", 4)
            if phase == "Prepare":
                scans[int(frame)-1] += int(ns)*1e-6
    timed = samples[5:]
    if any(v <= 0 for v in scans[5:]):
        raise ValueError(f"Incomplete scan timing in {log}")
    info = dict(particles=n, measured=steps, world=marker[2], last_origin=marker[3],
                last_size=marker[4], last_cells=cells, capacity=capacity, retries=retries,
                last_tra=int(split[1]), last_sms=int(split[2]), scan_ms=mean(scans[5:]),
                **{k+"_ms": mean(r[k] for r in timed) for k in ("prepare", "density", "force", "integrate", "total")},
                median_ms=median(r["total"] for r in timed), profiled_wall_ms=wall,
                **{name: meta[name] for name in STATE_FIELDS})
    return info, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("adaptive", "fixed"):
        parser.add_argument("--"+name, type=Path, default=ROOT/f"build/local-{name}/Release")
    parser.add_argument("--sparse", type=Path, default=ROOT/"build/peri-sample")
    parser.add_argument("--million", type=Path, default=ROOT/"build/local-small/snapshots")
    parser.add_argument("--default", type=Path, default=ROOT/"build/local-hiprt-clean/default-input")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--cases", nargs="+", help="Limit to selected case names.")
    args = parser.parse_args()
    if args.rounds <= 0 or args.rounds % 2:
        parser.error("Use an even number of rounds.")
    sparse = args.sparse.resolve()
    million, default = [ROOT/"assets"/("scene_"+name+".json") for name in ("1m", "default")]
    cases = {"sparse_"+label: (sparse/(label+".json"), sparse/"sample.bin", 1030301, 40)
             for label in ("sample", "domain")}
    for i in (6, 49, 199):
        cases[f"million_{i+1}"] = (million, snapshot(args.million.resolve(), million, i), 1000000, 15)
    cases["default_200"] = (default, snapshot(args.default.resolve(), default, 199), 3944312, 15)
    cases["million_run"] = (million, None, 1000000, 195)
    cases["default_run"] = (default, None, 3944312, 195)
    if args.cases:
        cases = {k: cases[k] for k in args.cases}
    args.out.mkdir(parents=True, exist_ok=False)
    cases = ensure_inputs(cases, args.out.resolve(), args.fixed.resolve())
    logs = args.out/"logs"
    logs.mkdir()
    totals = []
    with (args.out/"rounds.csv").open("x", newline="", encoding="utf8") as f:
        writer = None
        for case, (scene, source, n, steps) in cases.items():
            scene_hash = hashlib.sha256(scene.read_bytes()).hexdigest()
            digest = hashlib.sha256(source.read_bytes()).hexdigest() if source else ""
            reference = None
            results = {"fixed": [], "adaptive": []}
            for rep in range(1, args.rounds+1):
                for mode in (results if rep % 2 else reversed(results)):
                    info, check = run_case(getattr(args, mode).resolve(), mode, scene, source, n, steps,
                                           logs/f"{case}_{rep}_{mode}.log")
                    if source:
                        split = info["last_tra"], info["last_sms"]
                        if reference is None:
                            reference = check, split
                        if split != reference[1] or not all(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-7)
                                                            for a, b in zip(reference[0], check)):
                            raise ValueError(f"Disagreement on the same input: {case}, {mode}")
                    results[mode].append(info)
                    row = dict(case=case, scene_sha256=scene_hash, snapshot=digest, round=rep, mode=mode, **info)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    print(case, rep, mode, info["last_size"], round(info["prepare_ms"], 4),
                          round(info["total_ms"], 4), "retries", info["retries"], flush=True)
            summary = dict(case=case, steps_per_mode=steps*args.rounds)
            for key in ("scan_ms", "prepare_ms", "total_ms", "profiled_wall_ms"):
                for mode, group in results.items():
                    summary[mode+"_"+key] = round(mean(r[key] for r in group), 7)
                summary[key[:-3]+"_speedup"] = round(summary["fixed_"+key]/summary["adaptive_"+key], 5)
            totals.append(summary)
    with (args.out/"summary.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=totals[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(totals)


if __name__ == "__main__":
    main()
