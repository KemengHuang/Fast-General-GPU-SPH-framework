"""Active GPU time only. Measure a step on one identical frozen state per case."""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

from compare import CONFIGS, ROOT, SCENE, run

MODES = ["grid", "morton_list", "dxr", "granit", "granit_lbvh"]
CSR_PROFILES = {"cunsearch": "cuNSearch", "treens_cuda": "TreeCUDA", "grid_csr": "GridCSR",
                "cunsearch_sorted": "cuNSearch", "treens_cuda_sorted": "TreeCUDA"}
PERI_PROFILES = {f"peri_{path}_{order}": (path, order)
                 for path in ("csr", "direct", "tiled") for order in ("morton", "micro", "none")}


def peri_environment(mode, timed):
    path, order = PERI_PROFILES[mode]
    marker = f"PeriDyno UNIFORM FP32 path {path} order {order} timed {int(timed)} guarded 1"
    return dict(GSPH_PERI_PATH=path, GSPH_PERI_ORDER=order, GSPH_PERI_TIMED=str(int(timed))), marker


# Flags: combine callbacks, prefer fast trace, reorder queries only.
HIP_PROFILES = {
    "hip_reference": (0, 0, 0),
    "hip_trace": (0, 1, 0),
    "hip_ordered": (0, 1, 1),
    "hip_build_ordered": (0, 0, 1),
    "hip_fused_build_ordered": (1, 0, 1),
    "hip_fused_build": (1, 0, 0),
    "hip_fused": (1, 1, 0),
    "hip_fused_ordered": (1, 1, 1),
}
STAGES = ["prepare", "build", "count", "scan", "scatter", "density", "force", "integrate"]
STATE_FIELDS = ["sum_x", "sum_y", "sum_z", "sum_inverse_density"]
STATS = ["particles", "directed_neighbors", "candidate_edges", "pair_retries", "retraced",
         "cache_slots", "granit_passes", *STATE_FIELDS]


def profile(folder, name, frames, source, log, *, scene, particles, cache, single_pass):
    hip = name in HIP_PROFILES
    peri = name in PERI_PROFILES
    csr = name in CSR_PROFILES or (peri and PERI_PROFILES[name][0] == "csr")
    if peri:
        exe, first = "gsph_peridyno.exe", 0
    elif csr:
        exe, first = f"gsph_{name.split('_sorted')[0]}.exe", 0
    elif hip:
        exe, first = "gsph_hiprt_optix.exe", 0
    else:
        exe, first, _ = CONFIGS[name]
    capacity = cache if name == "morton_list" else 0
    env = dict(os.environ, GSPH_RTNN_FIRST_HIT=str(first), GSPH_RTNN_CACHE=str(capacity),
               GSPH_RANGE_ONLY="0", GSPH_RANGE_TRANSPOSED="0", GSPH_GRANIT_SKIN="0")
    for k in ("GSPH_REPLAY", "GSPH_CAPTURE", "GSPH_AUDIT_COUNTS", "GSPH_AUDIT_IDS"):
        env.pop(k, None)
    env["GSPH_CSR_REORDER"] = str(int(name.endswith("_sorted")))
    if peri:
        config, marker = peri_environment(name, True)
        env.update(config)
    if name.startswith("treens_cuda"):
        env["GSPH_TREE_CAP"] = "1000"
    if hip:
        env["GSPH_HIPRT_TIMED"] = "1"
        fused, fast, order = HIP_PROFILES[name]
        env.update(GSPH_HIPRT_FUSED=str(fused), GSPH_HIPRT_FAST_TRACE=str(fast),
                   GSPH_HIPRT_MORTON=str(order))
    if source:
        env["GSPH_REPLAY"] = str(source)
    result = subprocess.run([folder / exe, "--scene", scene, "--benchmark", str(frames)],
                            env=env, text=True, errors="replace", stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=max(300, frames*20))
    output = result.stdout
    log.write_text(output, encoding="utf-8")
    if (result.returncode or f"Number of particles: {particles}" not in output.splitlines() or
            f"GPU_TRACE_FRAMES {frames}" not in output.splitlines() or
            bool(source) != ("Replaying fixed SPH input" in output)):
        raise RuntimeError(f"{name}: incomplete profile. See {log}\n{output[-900:]}")
    slots = min((particles + 3) & ~3, capacity)
    expected = {"grid": "Hybrid split:", "dxr": "DXR 1.1",
                "morton_list": f"first hit 0, cache slots {slots}, transposed 0",
                "granit": "OptiX hardware traversal", "granit_lbvh": "GRANIT SPH CUDA LBVH"}
    if hip:
        expected[name] = (f"HIPRT-OptiX SPH, zero-length queries, no list, fused {fused}, "
                          f"fast trace {fast}, Morton {order}, diagnostics 0,")
    if peri:
        expected[name] = marker
    elif csr:
        expected[name] = f"{CSR_PROFILES[name]} GPU CSR, FP32, 64-bit offsets, warp gather"
        if ("CSR physical reordering: 1" in output) != name.endswith("_sorted"):
            raise ValueError(f"Wrong physical ordering in {log}")
    if expected[name] not in output:
        raise ValueError(f"Backend mismatch in {log}")

    def counter(label):
        match = re.search(rf"^{re.escape(label)}: (\d+)\b", output, re.MULTILINE)
        if not match:
            raise ValueError(f"Missing {label} in {log}")
        return int(match[1])

    stats = {"particles": particles}
    is_granit = name.startswith("granit")
    one_pass = is_granit and "single-pass ContactPair" in output
    if is_granit:
        if single_pass and not one_pass:
            raise ValueError(f"{name} did not use single-pass ContactPair in {log}")
        stats["granit_passes"] = 1 if one_pass else 2
        if one_pass:
            stats["pair_retries"] = counter("GRANIT pair retries")
            if stats["pair_retries"]:
                raise ValueError(f"Unexpected ContactPair retry in {log}")
        stats["directed_neighbors"] = counter("GRANIT directed neighbors")
        stats["candidate_edges"] = counter("GRANIT candidate edges")
        if stats["candidate_edges"] < stats["directed_neighbors"] or stats["candidate_edges"] % 2:
            raise ValueError(f"Inconsistent GRANIT candidate counts in {log}")
    elif csr:
        label = "PeriDyno" if peri else CSR_PROFILES[name]
        stats["directed_neighbors"] = counter(f"{label} directed neighbors")
        if stats["directed_neighbors"] % 2 or stats["directed_neighbors"] > particles * (particles - 1):
            raise ValueError(f"Inconsistent CSR size in {log}")
    elif name == "morton_list":
        stats["directed_neighbors"] = counter("RTNN directed neighbors")
        stats["cache_slots"] = slots
        stats["retraced"] = counter("RTNN retraced queries")
        if stats["retraced"] > particles:
            raise ValueError(f"Invalid RTNN retrace count in {log}")
    elif name == "dxr":
        stats["directed_neighbors"] = counter("DXR directed neighbors")

    totals = [{stage: 0. for stage in [*STAGES, "excluded"]} for _ in range(frames)]
    for line in output.splitlines():
        if not line.startswith("GPU_KERNEL "):
            continue
        _, frame, phase, ns, kernel = line.split(" ", 4)
        part = phase.lower()
        # cuNSearch's device_vector growth zeroes new, uninitialized storage
        # before the output kernels overwrite it. Retain the actual hash-table
        # fill and all CUB work needed for sorting, counting and scanning.
        resize = name.startswith("cunsearch") and "__uninitialized_fill" in kernel
        if resize or part == "auxiliary" or (name == "dxr" and part != "integrate"):
            part = "excluded"
        totals[int(frame)-1][part] += int(ns)*1e-6
    if hip or name in ("granit", "morton_list"):
        if name == "granit":
            stages = ["build", "count"] if one_pass else ["build", "count", "scatter"]
        else:
            stages = ["build", "density", "force"]
        spans = [line.split() for line in output.splitlines() if line.startswith("GPU_OPTIX ")]
        if [entry[1] for entry in spans] != stages * frames:
            raise RuntimeError(f"Missing OptiX span in {log}")
        for j, (_, label, value) in enumerate(spans):
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"Invalid GPU time in {log}")
            totals[j//len(stages)][label] += float(value)
    if name == "dxr":
        stamps = [list(map(float, s.split()[1:])) for s in output.splitlines() if s.startswith("DXR_GPU_MS ")]
        if len(stamps) != frames:
            raise RuntimeError(f"DXR timestamps missing from {log}")
        for sample, timing in zip(totals, stamps):
            sample["prepare"], sample["build"], sample["density"], sample["force"] = timing
    required = ["density", "force", "integrate"]
    if hip:
        required.append("build")
    if csr:
        required.extend(["build", "count", "scan"])
        if stats["directed_neighbors"]:
            required.append("scatter")
        if name == "cunsearch" or name.endswith("_sorted") or (peri and not name.endswith("_none")):
            required.append("prepare")
    elif peri:
        required.append("build")
        if not name.endswith("_none"):
            required.append("prepare")
        if any(r[k] for r in totals for k in ("count", "scan", "scatter")):
            raise ValueError(f"List construction in direct benchmark {log}")
    elif name.startswith("granit"):
        required.extend(["build", "count", "scan", "scatter"])
    else:
        required.append("prepare")
    for sample in totals:
        if any(not math.isfinite(sample[k]) or sample[k] <= 0 for k in required):
            raise RuntimeError(f"{name} missing active GPU stages: {sample}. See {log}")
        sample["total"] = sum(sample[stage] for stage in STAGES)
    check = [float(x) for x in re.search(r"State checksum: (.+)", output)[1].split(",")][:4]
    if len(check) != 4 or not all(map(math.isfinite, check)) or check[3] <= 0:
        raise RuntimeError(f"Invalid state from {name}")
    stats.update(zip(STATE_FIELDS, check))
    wall = float(re.search(r"Average frame time: ([.0-9eE+-]+) ms", output)[1])
    return totals, check, wall, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=ROOT / "build/local-kernels/Release")
    parser.add_argument("--source-bin", type=Path, default=ROOT / "build/local-tree/Release")
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--cache", type=int, default=1536, help="RTNN cache slots per particle.")
    parser.add_argument("--single-pass", action="store_true",
                        help="Require the single-pass ContactPair pipeline without retries for GRANIT.")
    parser.add_argument("--initial-state", type=Path,
                        help="Use a supplied FP32 initial state for a fixed first-step comparison.")
    parser.add_argument("--snapshot-dir", type=Path, help="Keep the grid snapshots for another run.")
    parser.add_argument("--reuse-snapshots", action="store_true",
                        help="Read existing snapshots from --snapshot-dir for the same scene and steps.")
    parser.add_argument("--after", type=int, nargs="+", default=[199])
    parser.add_argument("--modes", nargs="+", choices=[*MODES, *HIP_PROFILES, *CSR_PROFILES, *PERI_PROFILES], default=MODES)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--logs", type=Path, help="Parent directory for CUPTI activity logs.")
    parser.add_argument("--csv", required=True, type=Path)
    args = parser.parse_args()
    args.scene = args.scene.resolve(strict=True)
    if args.initial_state:
        if args.snapshot_dir or args.reuse_snapshots or args.after != [199]:
            parser.error("Use --initial-state without --snapshot-dir, --reuse-snapshots or --after.")
        args.after = [0]
        args.initial_state = args.initial_state.resolve(strict=True)
    if args.cache <= 0 or args.cache % 4:
        parser.error("Query-major cache size must be a positive multiple of four.")
    if args.reuse_snapshots and args.snapshot_dir is None:
        parser.error("--reuse-snapshots requires --snapshot-dir.")
    if args.snapshot_dir:
        args.snapshot_dir.mkdir(exist_ok=True, parents=True)
    scene_hash = hashlib.sha256(args.scene.read_bytes()).hexdigest()
    if (min(args.steps, args.rounds) <= 0 or args.warmup != 5
            or (not args.initial_state and min(args.after) <= 5) or len(set(args.modes)) != len(args.modes)):
        parser.error("Use more than 5 input steps and the same 5 warm-up launches as the wall timer.")
    args.csv.parent.mkdir(exist_ok=True, parents=True)
    logs = (args.logs or args.bin.parent / "profiles") / args.csv.stem
    logs.mkdir(parents=True, exist_ok=True)
    with args.csv.open("x", newline="", encoding="utf8") as f:
        fields = ["step", "snapshot", "round", "mode", "iteration", *STAGES, "total", "excluded",
                  "profiled_wall_mean_ms", *STATS]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for after in args.after:
            with (nullcontext(args.snapshot_dir) if args.snapshot_dir else tempfile.TemporaryDirectory()) as d:
                snapshot = Path(d).resolve() / f"{scene_hash}-after{after}.bin"
                if args.initial_state:
                    snapshot = args.initial_state
                if args.reuse_snapshots or args.initial_state:
                    particles = snapshot.stat().st_size // 44
                else:
                    source = run(args.source_bin.resolve(), "grid", after, False, False,
                                 capture=snapshot, scene=args.scene)
                    particles = source[3]
                if particles < 1 or snapshot.stat().st_size != particles * 44:
                    raise ValueError(f"Unexpected snapshot size: {snapshot}")
                digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
                baseline = None
                granit_counts = None
                csr_edges = None
                for rep in range(1, args.rounds+1):
                    for name in (args.modes if rep % 2 else reversed(args.modes)):
                        log = logs / f"step{after+1}_{rep}_{name}.log"
                        rows, check, wall, stats = profile(
                            args.bin.resolve(), name, args.warmup + args.steps, snapshot, log,
                            scene=args.scene, particles=particles, cache=args.cache, single_pass=args.single_pass)
                        if name.startswith("granit"):
                            counts = stats["directed_neighbors"], stats["candidate_edges"], stats["granit_passes"]
                            if granit_counts is not None and counts != granit_counts:
                                raise ValueError(f"GRANIT disagreement: {counts} vs {granit_counts}")
                            granit_counts = counts
                        if name in CSR_PROFILES or name.startswith("peri_csr_"):
                            edges = stats["directed_neighbors"]
                            if csr_edges is not None and edges != csr_edges:
                                raise ValueError(f"CSR disagreement for {name}: {edges} vs {csr_edges}")
                            csr_edges = edges
                        if baseline is None:
                            baseline = check
                        if not all(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-7)
                                   for a, b in zip(check, baseline)):
                            raise ValueError(f"Replay disagreement {name}: {check} vs {baseline}")
                        data = rows[args.warmup:]
                        for i, values in enumerate(data, 1):
                            writer.writerow(dict(step=after+1, snapshot=digest, round=rep,
                                                 mode=name, iteration=i, profiled_wall_mean_ms=wall, **stats,
                                                 **{k: round(v, 7) for k, v in values.items()}))
                        f.flush()
                        print(after+1, rep, name, round(statistics.mean(x["total"] for x in data), 4), "ms", flush=True)


if __name__ == "__main__":
    main()
