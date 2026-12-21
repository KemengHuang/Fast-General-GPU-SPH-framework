"""Reproduce both GPU controls and their audits, serially, in a new directory."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def execute(script, *args):
    command = [sys.executable, "-B", HERE/script, *map(str, args)]
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True, cwd=ROOT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bin", type=Path, default=ROOT/"build/local-cun/Release")
    p.add_argument("--million-snapshots", type=Path, help="Reuse this 1M input directory.")
    p.add_argument("--default-snapshots", type=Path, help="Reuse this 3.94M input directory.")
    p.add_argument("--cpu", type=Path, help="Directory of optional TreeNSearch after{6,49,199}.counts.")
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    bins = args.bin.resolve(strict=True)
    for name in ("gsph", "gsph_grid_csr", "gsph_cunsearch", "gsph_treens_cuda"):
        (bins / (name + ".exe")).resolve(strict=True)
    for k in ("GSPH_CAPTURE", "GSPH_REPLAY", "GSPH_AUDIT_IDS", "GSPH_AUDIT_COUNTS", "GSPH_CSR_REORDER"):
        os.environ.pop(k, None)
    sample = out/"sample"
    execute("../hiprt/make_sample.py", sample)
    small = ROOT/"assets/scene_1m.json"
    full = ROOT/"assets/scene_default.json"
    inputs = {}
    for label, scene, after, source in (("1m", small, [6, 49, 199], args.million_snapshots),
                                        ("default", full, [199], args.default_snapshots)):
        folder = source.resolve(strict=True) if source else out/label
        digest = hashlib.sha256(scene.read_bytes()).hexdigest()
        snapshots = [folder/f"{digest}-after{i}.bin" for i in after]
        if not source:
            folder.mkdir()
            for i, snapshot in zip(after, snapshots):
                subprocess.run([bins/"gsph.exe", "--scene", scene, "--benchmark", str(i)], check=True,
                               env=dict(os.environ, GSPH_CAPTURE=str(snapshot)), stdout=subprocess.DEVNULL)
        for snapshot in snapshots:
            snapshot.resolve(strict=True)
        counts = [args.cpu.resolve()/f"after{i}.counts" for i in after] if args.cpu and label == "1m" else []
        inputs[label] = (scene, snapshots, counts, ["--after", *after, "--snapshot-dir", folder, "--reuse-snapshots"])
    inputs["sample"] = (sample/"amd.json", [sample/"amd.bin"], [sample/"amd.counts"],
                        ["--initial-state", sample/"amd.bin"])

    for ordered in (False, True):
        suffix, prefix = ("_sorted", "ordered_") if ordered else ("", "")
        modes = ["grid", "grid_csr", "cunsearch"+suffix, "treens_cuda"+suffix]
        for label, (scene, snapshots, counts, options) in inputs.items():
            execute("verify.py", "--bin", bins, "--scene", scene, "--snapshots", *snapshots,
                    *(["--sorted"] if ordered else []), *(["--counts", *counts] if counts else []),
                    "--csv", out/f"{prefix}check_{label}.csv")
            rounds = 4 if label == "sample" or (ordered and label == "default") else 2
            steps = {"1m": 15, "default": 10, "sample": 40}[label]
            execute("../profile_sph.py", "--bin", bins, "--scene", scene, *options, "--rounds", rounds,
                    "--steps", steps, "--modes", *modes, "--logs", out/"logs",
                    "--csv", out/f"{prefix}replay_{label}.csv")
        for label, scene, n in (("1m", small, 1000000), ("default", full, 3944312)):
            if label == "default" and not ordered:
                continue
            execute("../continuous_sph.py", "--bin", bins, "--scene", scene, "--particles", n,
                    "--frames", 200, "--rounds", 4 if ordered and label == "1m" else 2,
                    "--modes", *modes, "--logs", out/"logs", "--csv", out/f"{prefix}continuous_{label}.csv")
    execute("summarize.py", "--folder", out, "--csv", out/"summary.csv")


if __name__ == "__main__":
    main()
