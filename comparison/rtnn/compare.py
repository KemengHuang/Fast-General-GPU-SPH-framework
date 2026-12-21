"""Run serial, order-balanced full-SPH and frozen range comparisons on the default scene."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "assets" / "scene_default.json"
# All cases are exact. The cache capacity controls reuse, not the number of hits.
OTHER = {"granit": "GRANIT", "granit_skin": "GRANIT", "dxr": "DXR",
         "granit_lbvh": "GRANIT", "granit_lbvh_skin": "GRANIT"}
CONFIGS = {
    "granit":               ("gsph_granit.exe", 0, 0),
    "granit_lbvh":          ("gsph_granit_lbvh.exe", 0, 0),
    "granit_lbvh_skin":     ("gsph_granit_lbvh.exe", 0, 0),
    "granit_skin":          ("gsph_granit.exe", 0, 0),
    "dxr":                  ("gsph_dxr.exe",    0, 0),
    "grid":                 ("gsph.exe",      0, 0),
    "first_hit_list":       ("gsph_rtnn.exe", 1, 1536),
    "morton_list":          ("gsph_rtnn.exe", 0, 1536),
    "first_hit_two_traces": ("gsph_rtnn.exe", 1, 0),
    "morton_two_traces":    ("gsph_rtnn.exe", 0, 0),
}


def run(folder, name, frames, frozen, transposed, replay=None, capture=None, stages=False, scene=SCENE):
    exe, first_hit, capacity = CONFIGS[name]
    env = dict(os.environ, GSPH_RTNN_FIRST_HIT=str(first_hit), GSPH_RANGE_TRANSPOSED=str(int(transposed)),
               GSPH_RTNN_CACHE=str(capacity), GSPH_RANGE_ONLY=str(int(frozen)))
    env["GSPH_GRANIT_SKIN"] = "0.001" if name.endswith("_skin") else "0"
    env.pop("GSPH_AUDIT_COUNTS", None)
    env.pop("GSPH_CAPTURE", None)
    env.pop("GSPH_REPLAY", None)
    if capture:
        env["GSPH_CAPTURE"] = str(capture)
    if replay:
        env["GSPH_REPLAY"] = str(replay)
    p = subprocess.run([folder / exe, "--benchmark", str(frames), "--scene", scene],
                       text=True, errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       env=env, timeout=max(1200, 20 * frames) if "lbvh" in name else 1200)
    if p.returncode or f"{frames-5} measured + 5 warm-up" not in p.stdout:
        raise RuntimeError(f"{name} failed ({p.returncode})\n{p.stdout}")

    def read(pattern):
        m = re.search(pattern, p.stdout)
        if not m:
            raise RuntimeError(f"Missing {pattern} in\n{p.stdout}")
        return m[1]

    n = int(read(r"Number of particles: (\d+)"))
    if n <= 0 or (scene == SCENE and n != 3944312):
        raise RuntimeError(f"Unexpected particle count for {scene}: {n}")
    if ("Replaying fixed SPH input" in p.stdout) != bool(replay):
        raise RuntimeError(f"Unexpected replay mode in\n{p.stdout}")
    if name == "grid":
        if "RTNN OptiX" in p.stdout or (not frozen and "Hybrid split:" not in p.stdout):
            raise RuntimeError("Expected the hybrid grid backend")
    elif name in OTHER:
        if name == "dxr":
            marker = "RayTracedSPH DXR 1.1 inline RayQuery"
        else:
            marker = ("GRANIT SPH CUDA LBVH" if "lbvh" in name
                      else "GRANIT SPH OptiX hardware traversal")
            if float(read(r"CSR, skin ([.0-9eE+-]+)")) != float(env["GSPH_GRANIT_SKIN"]):
                raise RuntimeError("Unexpected GRANIT skin")
        if marker not in p.stdout or "Hybrid split:" in p.stdout:
            raise RuntimeError(f"Expected {marker}\n{p.stdout}")
    else:
        slots = min((n + 3) & ~3, 1280 if frozen else capacity)
        settings = (f"first hit {first_hit}, cache slots {slots}, "
                    f"transposed {int(transposed)}")
        if "RTNN OptiX exact radius" not in p.stdout or settings not in p.stdout:
            raise RuntimeError(f"Expected RTNN settings {settings} in\n{p.stdout}")
    if frozen:
        layout = "transposed" if transposed else "query-major"
        if f"Output layout: {layout}" not in p.stdout:
            raise RuntimeError(f"Expected {layout} range output")
    ms = float(read(r"Average (?:search|frame) time: ([.0-9eE+-]+) ms"))
    if not math.isfinite(ms) or ms <= 0:
        raise RuntimeError(p.stdout)
    total, overflow = "", ""
    sums = [""] * 5
    if frozen:
        total = int(read(r"Verified directed neighbors: (\d+)"))
        if total != 4648786440:
            raise RuntimeError("Unexpected neighbor count")
    else:
        sums = [float(v) for v in read(r"State checksum: (.+)").split(",")]
        if len(sums) != 5 or not all(map(math.isfinite, sums)) or sums[3] <= 0:
            raise RuntimeError(p.stdout)
        if name != "grid":
            tag = OTHER.get(name, "RTNN")
            total = int(read(rf"{tag} directed neighbors: (\d+)"))
            if capacity:
                overflow = int(read(r"RTNN retraced queries: (\d+)"))
    row = [name, frames, frames - 5, n, ms, total, overflow, *sums]
    if stages:
        for key in ("arrange/grid", "density", "force", "total kernel"):
            row.append(float(read(rf"  {key}\s*:\s*([.0-9eE+-]+) ms")))
    if name.startswith("granit"):
        row.extend(int(read(pattern)) for pattern in (
            r"GRANIT candidate edges: (\d+)", r"GRANIT builds: (\d+)",
            r"refits: (\d+)", r"reused: (\d+)"))
        if sum(row[-3:]) != frames or total > row[-4]:
            raise RuntimeError(f"Inconsistent GRANIT counters\n{p.stdout}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", default=ROOT / "build/local-rtnn/Release", type=Path)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=2)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--frozen", action="store_true")
    group.add_argument("--replay-after", type=int, metavar="N",
                       help="Take a snapshot after N frames, repeat a single full SPH step on it.")
    parser.add_argument("--source", choices=["grid", "morton_list"], default="grid",
                        help="Trajectory for --replay-after")
    parser.add_argument("--transposed", action="store_true")
    parser.add_argument("--stages", action="store_true",
                        help="Record CUDA-event averages for the 5 warm-up steps, separate from wall time.")
    parser.add_argument("--modes", nargs="+", choices=CONFIGS,
                        default=["grid", "first_hit_list", "morton_list"])
    args = parser.parse_args()
    if args.frames <= 5 or args.repeats < 1 or len(set(args.modes)) != len(args.modes):
        parser.error("Use more than 5 frames, positive repeats and distinct modes.")
    if (args.transposed or args.frozen) and any(n in OTHER for n in args.modes):
        parser.error("DXR and GRANIT require the SPH workload with their own storage.")
    if args.frozen and args.stages:
        parser.error("Stage events are only available for SPH.")
    if args.frozen and any(n.endswith("traces") for n in args.modes):
        parser.error("Frozen search always materializes full lists.")
    if args.replay_after is not None and args.replay_after <= 5:
        parser.error("Use a snapshot after more than 5 frames.")
    folder = args.bin.resolve(strict=True)
    mode = "range" if args.frozen else "sph"
    if args.replay_after:
        mode = f"replay_{args.source}_{args.replay_after}"
    if args.transposed:
        mode += "_transposed"
    times = {n: [] for n in args.modes}
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp, args.csv.open("x", encoding="utf-8", newline="") as f:
        replay = None
        if args.replay_after:
            replay = Path(temp) / "snapshot.bin"
            source = run(folder, args.source, args.replay_after, False, False, capture=replay)
            if replay.stat().st_size != source[3] * 44:
                raise RuntimeError("Unexpected snapshot size")
        w = csv.writer(f, lineterminator="\n")
        fields = ["warmup_arrange_ms", "warmup_density_ms", "warmup_force_ms", "warmup_total_ms"]
        extra = ["candidate_edges", "builds", "refits", "reused_frames"] if any(
            n.startswith("granit") for n in args.modes) else []
        w.writerow(["workload", "round", "backend", "iterations", "measured", "particles", "ms",
                    "final_directed_neighbors", "final_retraced_queries", "sum_x", "sum_y",
                    "sum_z", "sum_inverse_density", "weighted_position"] + (fields if args.stages else []) + extra)
        replay_sums = None
        for rep in range(args.repeats):
            for name in (args.modes if rep % 2 == 0 else reversed(args.modes)):
                row = run(folder, name, args.frames, args.frozen, args.transposed, replay, stages=args.stages)
                if replay:
                    # Compare only permutation-invariant aggregates on identical inputs.
                    sums = row[7:11]
                    if replay_sums is None:
                        replay_sums = sums
                    elif not all(math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-7)
                                 for a, b in zip(sums, replay_sums)):
                        raise RuntimeError(f"Replay state mismatch: {sums} vs {replay_sums}")
                if extra and not name.startswith("granit"):
                    row.extend([""] * len(extra))
                w.writerow([mode, rep + 1, *row])
                f.flush()
                times[name].append(row[4])
                print(mode, rep + 1, name, row[4], "ms", flush=True)
    means = {k: statistics.mean(v) for k, v in times.items()}
    for name, ms in means.items():
        ratio = f"  ratio to grid {ms / means['grid']:.3f}x" if "grid" in means else ""
        print(f"{name}: {ms:.4f} ms{ratio}")


if __name__ == "__main__":
    main()
