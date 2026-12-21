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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=ROOT/"build/local-hiprt-clean/Release")
    parser.add_argument("--modes", choices=HIP_PROFILES, nargs="+",
                        default=["hip_reference", "hip_fused_build", "hip_fused"])
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    hip = args.bin.resolve() / "gsph_hiprt_optix.exe"
    amd = ROOT/"build/hip-sample"
    cases = [("sample", 1, amd/"amd.json", amd/"amd.bin", ROOT/"build/local-small/Release")]
    for kind, scene, directory, control, steps in [
            ("million", "scene_1m.json", "local-small/snapshots", "local-small", [7, 50, 200]),
            ("default", "scene_default.json", "local-hiprt-clean/default-input", "local-kernels", [200])]:
        scene = ROOT/"assets"/scene
        key = hashlib.sha256(scene.read_bytes()).hexdigest()
        for step in steps:
            cases.append((kind, step, scene, ROOT/"build"/directory/f"{key}-after{step-1}.bin",
                          ROOT/"build"/control/"Release"))
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("x", encoding="utf8", newline="") as f:
        writer = None
        for kind, step, scene, source, control in cases:
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                ref, counts = run(control/"gsph_granit_lbvh.exe", scene, source, folder, "lbvh", True)
                if kind == "sample" and not np.array_equal(counts, np.fromfile(amd/"amd.counts", "<u4")):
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
