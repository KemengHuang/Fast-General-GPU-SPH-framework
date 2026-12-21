"""Run independent SPH trajectories. Sum device compute only, excluding five warm-up steps."""
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import mean

from profile_sph import CSR_PROFILES, PERI_PROFILES, HIP_PROFILES, MODES, ROOT, STAGES, STATS, profile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", type=Path, default=ROOT / "build/local-small/Release")
    p.add_argument("--scene", type=Path, default=ROOT / "assets/scene_1m.json")
    p.add_argument("--particles", type=int, default=1_000_000, help="Expected particle count for the scene.")
    p.add_argument("--frames", type=int, default=200)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--cache", type=int, default=4096)
    p.add_argument("--modes", nargs="+", choices=[*MODES, *HIP_PROFILES, *CSR_PROFILES, *PERI_PROFILES], default=MODES)
    p.add_argument("--logs", type=Path, help="Parent directory for CUPTI activity logs.")
    p.add_argument("--csv", type=Path, required=True)
    args = p.parse_args()
    if args.particles < 1 or args.frames <= 5 or args.rounds < 1 or args.cache <= 0 or args.cache % 4:
        p.error("Use >5 frames, positive rounds, and a positive multiple of four cache entries.")
    logs = (args.logs or args.bin.parent / "profiles") / args.csv.stem
    logs.mkdir(parents=True, exist_ok=True)
    scene = args.scene.resolve(strict=True)
    digest = hashlib.sha256(scene.read_bytes()).hexdigest()
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("x", newline="", encoding="utf-8") as f:
        times = [*STAGES, "total"]
        if any(mode in CSR_PROFILES or mode in PERI_PROFILES for mode in args.modes):
            times.append("excluded")
        fields = ["scene_sha256", "round", "mode", "frames", "measured", *times, *STATS]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for rep in range(1, args.rounds + 1):
            for name in (args.modes if rep % 2 else reversed(args.modes)):
                if hashlib.sha256(scene.read_bytes()).hexdigest() != digest:
                    raise RuntimeError("Scene changed during measurement")
                log = logs / f"run{rep}_{name}.log"
                rows, _, _, stats = profile(args.bin.resolve(), name, args.frames, None, log,
                                            scene=scene, particles=args.particles, cache=args.cache,
                                            single_pass=True)
                avg = {k: round(mean(r[k] for r in rows[5:]), 7) for k in times}
                writer.writerow(dict(scene_sha256=digest, round=rep, mode=name, frames=args.frames,
                                     measured=len(rows)-5, **avg, **stats))
                f.flush()
                print(rep, name, avg["total"], "GPU ms per step", flush=True)


if __name__ == "__main__":
    main()
