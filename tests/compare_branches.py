"""Interleave two Release binaries using the same scene and warm-up policy."""

import argparse
import csv
import math
from pathlib import Path
import re
import statistics
import subprocess


def run(executable, scene, frames):
    output = subprocess.run(
        [executable, "--benchmark", str(frames), "--scene", scene],
        capture_output=True, text=True, errors="replace", timeout=300,
    )
    log = output.stdout + output.stderr
    if output.returncode or f"{frames - 5} measured + 5 warm-up" not in log:
        raise RuntimeError(f"{executable} failed or has a different timing policy\n{log}")

    def match(pattern):
        result = re.search(pattern, log)
        if not result:
            raise RuntimeError(f"Expected {pattern!r} in\n{log}")
        return result[1]

    ms = float(match(r"Average frame time: ([0-9.eE+-]+) ms"))
    sums = [float(v) for v in match(r"State checksum: (.+)").split(",")]
    if not (math.isfinite(ms) and ms > 0 and len(sums) == 5
            and all(map(math.isfinite, sums)) and sums[3] > 0):
        raise RuntimeError(f"Invalid timing or state\n{log}")
    return [int(match(r"Number of particles: (\d+)")), ms, *sums,
            int(match(r"Hybrid split: (\d+) TRA")), int(match(r"(\d+) SMS tasks"))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if args.frames <= 5 or args.pairs < 2 or args.pairs % 2:
        parser.error("Use more than 5 frames and a positive even number of pairs.")
    scene = args.scene.resolve(strict=True)
    exes = {"old": args.old.resolve(strict=True), "main": args.main.resolve(strict=True)}
    if exes["old"].samefile(exes["main"]):
        parser.error("Expected two different executables.")

    times = {"main": [], "old": []}
    particles = None
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["version", "scene", "frames", "measured", "particles", "ms",
                         "sum_x", "sum_y", "sum_z", "sum_inverse_density",
                         "weighted_position", "tra_particles", "sms_tasks"])
        for name in ["old", "main", "main", "old"] * (args.pairs // 2):
            row = run(exes[name], scene, args.frames)
            if particles is not None and row[0] != particles:
                raise RuntimeError("The two runs produced different particle counts.")
            particles = row[0]
            times[name].append(row[1])
            writer.writerow([name, scene.name, args.frames, args.frames - 5, *row])
            stream.flush()
            print(f"{name:4} {row[1]:8.4f} ms   {particles} particles   {row[-2]} TRA", flush=True)

    old, current = (statistics.mean(times[v]) for v in ("old", "main"))
    print(f"old {old:.4f} ms ({1000/old:.2f} FPS), main {current:.4f} ms "
          f"({1000/current:.2f} FPS), speedup {old/current:.4f}x, "
          f"frame time reduction {100*(1-current/old):.2f}%")


if __name__ == "__main__":
    main()
