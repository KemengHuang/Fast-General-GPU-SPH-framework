"""Verify pinned comparison reference trees in reference/, or optionally clone full upstream git repos."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MANIFEST_PATH = HERE / "manifest.json"

TARGETS = [
    {
        "name": "rtnn",
        "repo": "https://github.com/horizon-research/rtnn.git",
        "commit": "5532e7031d0c8268ffa555972f074f8882b379b5",
        "license": "MIT AND BSD-3-Clause",
        "cmake_option": "GSPH_BUILD_RTNN",
        "cmake_root_var": "RTNN_ROOT",
        "adapter_path": "comparison/rtnn",
        "sparse_paths": [],
        "required_files": [
            "LICENSE",
            "include/optix.h",
            "src/samplepc.txt",
            "src/optixNSearch/aabb.cu",
            "src/optixNSearch/camera.cu",
            "src/optixNSearch/geometry.cu",
            "src/optixNSearch/helper_mortonCode.h",
            "src/optixNSearch/main.cpp",
            "src/optixNSearch/optix.cpp",
            "src/optixNSearch/sort.cpp",
        ],
    },
    {
        "name": "GRANIT",
        "repo": "https://github.com/thutang23/GRANIT.git",
        "commit": "fd6fb20cd39200c71e2021adb7253ade654bafaa",
        "license": "BSD-3-Clause",
        "cmake_option": "GSPH_BUILD_GRANIT",
        "cmake_root_var": "GRANIT_ROOT",
        "adapter_path": "comparison/rtnn/granit",
        "sparse_paths": ["src/core/neighbor", "src/core/sph", "include", "cmake", "licenses"],
        "required_files": [
            "LICENSE",
            "src/core/neighbor/neighbor_types.h",
            "src/core/neighbor/sph_pair.cuh",
            "src/core/neighbor/rt/rt_backend.h",
            "src/core/neighbor/rt/rt_device.cu",
            "src/core/neighbor/lbvh/lbvh_types.h",
            "src/core/neighbor/lbvh/lbvh_kernels.cu",
            "src/core/neighbor/lbvh/lbvh_leaf_bounds.cuh",
            "src/core/neighbor/lbvh/lbvh_sph.cuh",
            "src/core/neighbor/lbvh/lbvh_sph_pair_query.cuh",
        ],
    },
    {
        "name": "cuNSearch",
        "repo": "https://github.com/InteractiveComputerGraphics/cuNSearch.git",
        "commit": "9575b429e4f51ff2b706f09ef062681247799089",
        "license": "MIT",
        "cmake_option": "GSPH_BUILD_CUNSEARCH",
        "cmake_root_var": "CUNSEARCH_ROOT",
        "adapter_path": "comparison/rtnn/cunsearch",
        "sparse_paths": [],
        "required_files": [
            "LICENSE",
            "include/cuNSearch.h",
            "include/DeviceNeighborList.h",
            "include/PointSet.h",
            "src/cuNSearch.cu",
            "src/cuNSearchDeviceData.cu",
            "src/cuNSearchKernels.cu",
            "src/cuNSearchKernels.cuh",
            "src/PointSet.cu",
            "src/PointSetImplementation.cu",
            "src/PointSetImplementation.h",
            "Utils/cuda_helper.cu",
            "Utils/IDFactory.cpp",
            "Utils/Timing.cpp",
        ],
    },
    {
        "name": "TreeNSearch",
        "repo": "https://github.com/InteractiveComputerGraphics/TreeNSearch.git",
        "commit": "61cf111f65c01f1d71fb5023ac72ce6bb0e8d6f9",
        "license": "MIT",
        "cmake_option": "standalone (comparison/rtnn/cunsearch/cpu_oracle)",
        "cmake_root_var": "TREENSEARCH_ROOT",
        "adapter_path": "comparison/rtnn/cunsearch/cpu_oracle",
        "sparse_paths": [],
        "required_files": [
            "LICENSE",
            "TreeNSearch/CMakeLists.txt",
            "TreeNSearch/include/TreeNSearch",
            "TreeNSearch/source/TreeNSearch.cpp",
            "TreeNSearch/source/TreeNSearch.h",
            "TreeNSearch/source/NeighborList.h",
        ],
    },
    {
        "name": "peridyno",
        "repo": "https://github.com/peridyno/peridyno.git",
        "commit": "6bb01b4af32566d0f2a15e930e511481ade8c31f",
        "license": "Apache-2.0",
        "cmake_option": "GSPH_BUILD_PERIDYNO",
        "cmake_root_var": "PERIDYNO_ROOT",
        "adapter_path": "comparison/rtnn/peridyno",
        "sparse_paths": [
            "src/Topology/Cuda",
            "src/Dynamics/Cuda/ParticleSystem",
            "src/Core/Backend/Cuda/Array",
            "examples/Cuda/SPH",
        ],
        "required_files": [
            "LICENSE",
            "src/Topology/Cuda/Topology/GridHash.h",
            "src/Topology/Cuda/Topology/GridHash.cu",
            "src/Topology/Cuda/Collision/NeighborPointQuery.h",
            "src/Topology/Cuda/Collision/NeighborPointQuery.cu",
            "examples/Cuda/SPH/GL_ParticleFluid/main.cpp",
        ],
    },
    {
        "name": "optix-dev",
        "repo": "https://github.com/NVIDIA/optix-dev.git",
        "commit": "f60c1e44f18426f426a2ed948f28515b3cf67b8a",
        "license": "NVIDIA OptiX SDK License (with distribution rights)",
        "cmake_option": "GSPH_BUILD_HIPRT_OPTIX",
        "cmake_root_var": "GSPH_OPTIX8_ROOT",
        "adapter_path": "comparison/rtnn/hiprt",
        "sparse_paths": [],
        "required_files": [
            "LICENSE.txt",
            "include/optix.h",
            "include/optix_device.h",
            "include/optix_host.h",
            "include/optix_stubs.h",
            "include/optix_types.h",
        ],
    },
    {
        "name": "HIPRTSDK",
        "repo": "https://github.com/GPUOpen-LibrariesAndSDKs/HIPRTSDK.git",
        "commit": "9ad0fe9c2243248b25f0fe328d2240dd4bae75e0",
        "license": "MIT (tutorials)",
        "cmake_option": "reference-only (ported in GSPH_BUILD_HIPRT_OPTIX)",
        "cmake_root_var": "N/A",
        "adapter_path": "comparison/rtnn/hiprt",
        "sparse_paths": ["tutorials/16_fluid_simulation", "tutorials/common"],
        "required_files": [
            "LICENSE",
            "tutorials/16_fluid_simulation/main.cpp",
            "tutorials/common/TutorialKernels.h",
        ],
    },
    {
        "name": "RayTracedSPH",
        "repo": "https://github.com/StarsX/RayTracedSPH.git",
        "commit": "11b663a4624189f33dbdabe42ad05f56df95cf57",
        "license": "MIT",
        "cmake_option": "reference-only (ported in GSPH_BUILD_DXR)",
        "cmake_root_var": "N/A",
        "adapter_path": "comparison/rtnn/dxr",
        "sparse_paths": ["RayTracedSPH/Content"],
        "required_files": [
            "LICENSE",
            "RayTracedSPH/Content/FluidEZ.cpp",
            "RayTracedSPH/Content/Shaders/RQCommon.hlsli",
            "RayTracedSPH/Content/Shaders/RQDensity.hlsl",
            "RayTracedSPH/Content/Shaders/RQForce.hlsl",
        ],
    },
]


def normalized_sha256(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def write_manifest() -> None:
    entries = []
    for target in TARGETS:
        base = HERE / target["name"]
        checksums = {}
        for rel in target["required_files"]:
            fp = base / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing required file: {fp}")
            checksums[rel] = normalized_sha256(fp)
        entry = dict(target)
        entry["required_sha256_lf"] = checksums
        entries.append(entry)
    payload = {
        "schema_version": 1,
        "description": "Pinned upstream reference trees vendored under reference/ for reproducible SPH comparisons.",
        "targets": entries,
    }
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {MANIFEST_PATH} ({len(entries)} targets).")


def verify(root: Path) -> int:
    if not MANIFEST_PATH.is_file():
        print(f"ERROR: Missing manifest {MANIFEST_PATH}", file=sys.stderr)
        return 1
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    failures = 0
    checked_files = 0
    for target in manifest["targets"]:
        name = target["name"]
        base = root / name
        for rel, expected in target["required_sha256_lf"].items():
            fp = base / rel
            checked_files += 1
            if not fp.is_file():
                print(f"[MISSING] {name}/{rel}", file=sys.stderr)
                failures += 1
                continue
            actual = normalized_sha256(fp)
            if actual != expected:
                print(f"[MISMATCH] {name}/{rel}: expected {expected}, got {actual}", file=sys.stderr)
                failures += 1
        print(f"[OK] {name:<14} @ {target['commit'][:10]} ({len(target['required_sha256_lf'])} key files verified)")
    if failures:
        print(f"Verification FAILED with {failures} issue(s).", file=sys.stderr)
        return 1
    print(f"All {len(manifest['targets'])} reference targets ({checked_files} key files) verified successfully.")
    return 0


def clone_full(dest_root: Path, names: list[str] | None) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    dest_root.mkdir(parents=True, exist_ok=True)
    selected = set(names) if names else {t["name"] for t in manifest["targets"]}
    for target in manifest["targets"]:
        if target["name"] not in selected:
            continue
        out = dest_root / target["name"]
        if out.exists():
            print(f"[SKIP] {out} already exists.")
            continue
        sparse = target.get("sparse_paths") or []
        if sparse:
            subprocess.run(["git", "clone", "--filter=blob:none", "--sparse", target["repo"], str(out)], check=True)
            subprocess.run(["git", "-C", str(out), "sparse-checkout", "set", *sparse], check=True)
        else:
            subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", target["repo"], str(out)], check=True)
        subprocess.run(["git", "-C", str(out), "checkout", "--detach", target["commit"]], check=True)
        print(f"[CLONED] {target['name']} @ {target['commit']} -> {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Verify LF-normalized SHA-256 checksums (default).")
    parser.add_argument("--root", type=Path, default=HERE, help="Reference directory to verify (default: reference/).")
    parser.add_argument("--write-manifest", action="store_true", help="Regenerate reference/manifest.json.")
    parser.add_argument("--clone-full", type=Path, metavar="DIR",
                        help="Optional: clone upstream git repositories at pinned commits into DIR.")
    parser.add_argument("--targets", nargs="+", help="Subset of target names for --clone-full.")
    args = parser.parse_args()
    if args.write_manifest:
        write_manifest()
    if args.clone_full:
        clone_full(args.clone_full.resolve(), args.targets)
        return 0
    return verify(args.root.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
