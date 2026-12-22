"""Compare the direct port and optimized variants on identical large particle states."""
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
from profile_sph import HIP_PROFILES, ROOT


def run(exe, scene, snapshot, folder, mode, counted):
    out = folder / f"{mode}_{int(counted)}.bin"
    ids = out.with_suffix(".counts")
    env = dict(os.environ, GSPH_RANGE_ONLY="0", GSPH_REPLAY=str(snapshot),
               GSPH_CAPTURE=str(out), GSPH_GRANIT_SKIN="0", GSPH_HIPRT_TIMED=str(int(not counted)))
    env.pop("GSPH_AUDIT_COUNTS", None)
    if counted:
        env["GSPH_AUDIT_COUNTS"] = str(ids)
    if mode in HIP_PROFILES:
        a, b, c = HIP_PROFILES[mode]
        env.update(GSPH_HIPRT_FUSED=str(a), GSPH_HIPRT_FAST_TRACE=str(b), GSPH_HIPRT_MORTON=str(c))
    output = subprocess.check_output([exe, "--scene", scene, "--benchmark", "1"], env=env,
                                     text=True, errors="replace", stderr=subprocess.STDOUT, timeout=180)
    if "Replaying fixed SPH input" not in output or out.stat().st_size != snapshot.stat().st_size:
        raise ValueError(output)
    if mode in HIP_PROFILES and f"diagnostics {int(counted)}," not in output:
        raise ValueError(output)
    data = np.fromfile(out, "<f4")
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite replay result")
    counts = None
    if counted:
        counts = np.fromfile(ids, "<u4")
        total = int(re.search(r"directed neighbors: (\d+)", output)[1])
        if len(counts)*11 != len(data) or counts.sum() != total:
            raise ValueError("Invalid native-order hit buffer")
    return data, counts


def compare(a, b):
    n = len(a)//11
    fields = [("xyz", a[:4*n].reshape(-1,4)[:,:3], b[:4*n].reshape(-1,4)[:,:3]),
              ("inverse_density", a[3:4*n:4], b[3:4*n:4]),
              ("velocity", a[4*n:7*n], b[4*n:7*n]),
              ("evaluated", a[7*n:].reshape(-1,4)[:,:3], b[7*n:].reshape(-1,4)[:,:3]),
              ("pressure", a[7*n+3::4], b[7*n+3::4])]
    stats = {}
    for k, left, right in fields:
        err = left.astype(np.float64) - right
        stats[k + "_max_abs"] = np.max(np.abs(err))
        stats[k + "_rms"] = np.sqrt(np.mean(err*err))
    return stats


def ensure_audit_inputs(args, temp_root):
    amd = args.sample_dir.resolve()
    if not (amd / "amd.json").is_file() or not (amd / "amd.bin").is_file() or not (amd / "amd.counts").is_file():
        amd = temp_root / "hip-sample"
        subprocess.run([sys.executable, "-B", Path(__file__).with_name("make_sample.py"), amd],
                       check=True, cwd=ROOT)
    small_bin = args.small_bin.resolve()
    full_bin = args.default_bin.resolve()
    if not (full_bin / "gsph_granit_lbvh.exe").is_file() and (small_bin / "gsph_granit_lbvh.exe").is_file():
        # Fallback if a single 2-pass build directory holds all targets.
        full_bin = small_bin
    cases = [("sample", 1, amd / "amd.json", amd / "amd.bin", amd / "amd.counts", small_bin)]
    specs = [
        ("million", "scene_1m.json", args.million_snapshots.resolve(), small_bin, [7, 50, 200]),
        ("default", "scene_default.json", args.default_snapshots.resolve(), full_bin, [200]),
    ]
    for kind, scene_name, directory, control_bin, steps in specs:
        scene = ROOT / "assets" / scene_name
        key = hashlib.sha256(scene.read_bytes()).hexdigest()
        for step in steps:
            snap = directory / f"{key}-after{step-1}.bin"
            if not snap.is_file():
                gen_dir = temp_root / f"snapshots-{kind}"
                gen_dir.mkdir(parents=True, exist_ok=True)
                snap = gen_dir / snap.name
                if not snap.is_file():
                    grid_exe = (args.bin.resolve() / "gsph.exe")
                    if not grid_exe.is_file():
                        grid_exe = control_bin / "gsph.exe"
                    env = dict(os.environ, GSPH_CAPTURE=str(snap), GSPH_RANGE_ONLY="0")
                    for k in ("GSPH_REPLAY", "GSPH_AUDIT_COUNTS", "GSPH_AUDIT_IDS"):
                        env.pop(k, None)
                    subprocess.run([grid_exe, "--scene", scene, "--benchmark", str(step - 1)],
                                   env=env, stdout=subprocess.DEVNULL, check=True, timeout=600)
            cases.append((kind, step, scene, snap, None, control_bin))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=ROOT/"build/local-hiprt-clean/Release")
    parser.add_argument("--small-bin", type=Path, default=ROOT/"build/local-small/Release",
                        help="Release folder containing gsph_granit_lbvh.exe for 1M/sample inputs.")
    parser.add_argument("--default-bin", type=Path, default=ROOT/"build/local-kernels/Release",
                        help="Release folder containing two-pass gsph_granit_lbvh.exe for the 3.94M scene.")
    parser.add_argument("--sample-dir", type=Path, default=ROOT/"build/hip-sample")
    parser.add_argument("--million-snapshots", type=Path, default=ROOT/"build/local-small/snapshots")
    parser.add_argument("--default-snapshots", type=Path, default=ROOT/"build/local-hiprt-clean/default-input")
    parser.add_argument("--modes", choices=HIP_PROFILES, nargs="+",
                        default=["hip_reference", "hip_fused_build", "hip_fused"])
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    hip = args.bin.resolve() / "gsph_hiprt_optix.exe"
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as shared_tmp, args.csv.open("x", encoding="utf8", newline="") as f:
        cases = ensure_audit_inputs(args, Path(shared_tmp))
        writer = None
        for kind, step, scene, source, cpu_counts_path, control in cases:
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                ref, counts = run(control/"gsph_granit_lbvh.exe", scene, source, folder, "lbvh", True)
                if kind == "sample" and not np.array_equal(counts, np.fromfile(cpu_counts_path, "<u4")):
                    raise ValueError("CPU count mismatch")
                for mode in args.modes:
                    state, hits = run(hip, scene, source, folder, mode, True)
                    diff = int(np.count_nonzero(hits != counts))
                    if diff:
                        raise ValueError(f"{kind} {step} {mode}: {diff} rows disagree with CUDA LBVH")
                    timed, _ = run(hip, scene, source, folder, mode, False)
                    changed = int(np.count_nonzero(timed != state))
                    if changed and not np.allclose(timed, state, rtol=1.e-5, atol=1.e-6):
                        raise ValueError("Enabling counters changed physical results")
                    info = dict(scene=kind, step=step, sha256=digest, mode=mode, particles=len(hits),
                                hits=int(hits.sum()), differing_rows=diff, changed_floats=changed,
                                **compare(timed, ref))
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=info, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(info)
                    f.flush()
                    print(kind, step, mode, int(hits.sum()), diff, changed, info["xyz_max_abs"], flush=True)
                    del timed, state


if __name__ == "__main__":
    main()
