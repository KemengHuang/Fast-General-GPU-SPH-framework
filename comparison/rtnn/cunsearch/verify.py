"""Audit neighbor counts, order-independent input-ID fingerprints, and one-step states."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hiprt.audit_inputs import compare
from profile_sph import CSR_PROFILES, PERI_PROFILES, peri_environment

ROW = np.dtype([("input", "<u4"), ("count", "<u4"), ("sum", "<u8")])


def run(folder, mode, scene, source, tmp):
    ids = tmp / f"{mode}.ids"
    out = tmp / f"{mode}.state"
    n, rem = divmod(source.stat().st_size, 44)
    if rem or not n:
        raise ValueError(f"Invalid replay file {source}")
    env = dict(os.environ, GSPH_REPLAY=str(source), GSPH_CAPTURE=str(out),
               GSPH_AUDIT_IDS=str(ids), GSPH_CSR_REORDER=str(int(mode.endswith("_sorted"))), GSPH_TREE_CAP="1000", GSPH_RANGE_ONLY="0")
    env.pop("GSPH_AUDIT_COUNTS", None)
    if mode in PERI_PROFILES:
        config, marker = peri_environment(mode, False)
        env.update(config)
        exe, label = "gsph_peridyno.exe", "PeriDyno"
    else:
        exe, label = f"gsph_{mode.split('_sorted')[0]}.exe", CSR_PROFILES[mode]
    log = subprocess.check_output([folder / exe, "--scene", scene, "--benchmark", "1"],
                                  env=env, stderr=subprocess.STDOUT, timeout=180, text=True, errors="replace")
    if mode in PERI_PROFILES and marker not in log:
        raise ValueError(f"Wrong PeriDyno mode {mode}")
    if mode.endswith("_sorted") and "CSR physical reordering: 1" not in log:
        raise ValueError("Missing CSR physical reorder")
    rows = np.fromfile(ids, dtype=ROW)
    state = np.fromfile(out, dtype="<f4")
    if ("Replaying fixed SPH input" not in log or len(rows) != n
            or len(state) != n * 11 or not np.isfinite(state).all()):
        raise ValueError(f"Invalid capture for {mode}")
    total = int(re.search(rf"^{label} directed neighbors: (\d+)", log, re.M)[1])
    if total != int(rows["count"].sum()):
        raise ValueError(f"Inconsistent CSR size for {mode}")
    if not np.array_equal(rows["input"], np.arange(n)):
        order = rows["input"].argsort()
        rows = rows[order]
        if not np.array_equal(rows["input"], np.arange(n)):
            raise ValueError("Not a permutation of the input")
        for part, width in ((state[:4*n], 4), (state[4*n:7*n], 3), (state[7*n:], 4)):
            part[:] = part.reshape(n, width)[order].ravel()
    return rows, state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", type=Path, required=True)
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--snapshots", type=Path, required=True, nargs="+")
    p.add_argument("--counts", type=Path, nargs="+", help="Optional corresponding CPU uint32 count files.")
    p.add_argument("--sorted", action="store_true", help="Test the physical reordering control.")
    p.add_argument("--modes", nargs="+", choices=[*PERI_PROFILES, *CSR_PROFILES],
                   help="Check selected modes against grid_csr, which is always included.")
    p.add_argument("--csv", type=Path, required=True)
    args = p.parse_args()
    if args.modes and (args.sorted or "grid_csr" in args.modes or len(set(args.modes)) != len(args.modes)):
        p.error("Supply distinct candidate modes without --sorted or grid_csr.")
    if args.counts and len(args.counts) != len(args.snapshots):
        p.error("Expected a count file per snapshot")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("x", newline="", encoding="utf8") as out:
        writer = None
        for index, path in enumerate(args.snapshots):
            source = path.resolve(strict=True)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            cpu = np.fromfile(args.counts[index], "<u4") if args.counts else None
            with tempfile.TemporaryDirectory() as temp:
                reference = None
                suffix = "_sorted" if args.sorted else ""
                modes = args.modes or ["cunsearch" + suffix, "treens_cuda" + suffix]
                for mode in ["grid_csr", *modes]:
                    rows, state = run(args.bin.resolve(), mode, args.scene.resolve(), source, Path(temp))
                    if reference is None:
                        reference, baseline = rows, state
                    mismatches = int(np.count_nonzero(rows != reference))
                    if cpu is not None and len(cpu) != len(rows):
                        raise ValueError("CPU count length mismatch")
                    cpu_diff = int(np.count_nonzero(rows["count"] != cpu)) if cpu is not None else ""
                    info = dict(source=path.name, sha256=digest, mode=mode, n=len(rows),
                                edges=int(rows["count"].sum()), max_degree=int(rows["count"].max()),
                                differing_rows=mismatches, cpu_count_differences=cpu_diff,
                                **compare(state, baseline))
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=info, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(info)
                    out.flush()
                    print(path.name[-18:], mode, info["edges"], "rows differing", mismatches,
                          "CPU", cpu_diff, "max xyz", info["xyz_max_abs"], flush=True)
                    if mismatches:
                        raise ValueError(f"{mode} Neighbor count or fingerprint differs from grid_csr")


if __name__ == "__main__":
    main()
