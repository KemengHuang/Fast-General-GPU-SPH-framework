# GPU SPH & Neighbor-Search Comparison Suite (`comparison/`)

This directory contains the reproducible GPU benchmark harnesses, adapter implementations,
correctness validators, and measured CSV results comparing the production **hybrid SMS/TRA uniform
grid** (`gsph`) against **seven external GPU/RT/octree neighbor-search approaches**.

All pinned upstream reference sources live under [`../reference/`](../reference/README.md) (no
external clones inside `build/` are needed). All comparison targets remain **off by default** in
standard `gsph` builds so the production solver binary stays clean.

---

## 1. Experiment Catalog & Key Findings (RTX 5090, CUDA 13.2, `sm_120`)

All full-step SPH comparisons use identical particle initializations (`FluidLattice`), identical SPH
equations (poly6 density with analytic self-term, 7th-power Tait EOS, spiky pressure gradient,
viscosity, surface tension, and `knIntegrateVelocityE` boundary/limiter rules), and identical support
(`1e-12f <= r^2 <= h^2`). Active GPU compute timings sum CUPTI concurrent-kernel durations, same-stream
OptiX launch/build events, and D3D12 hardware queue timestamps while excluding host I/O, JIT, and
snapshot restore.

| Suite | Report & Detailed CSVs | Compared Methods | Workload / Scene | Headline RTX 5090 Result |
|---|---|---|---|---|
| **1. Adaptive vs. Fixed Search Grid** | [`rtnn/ADAPTIVE_GRID.md`](rtnn/ADAPTIVE_GRID.md)<br>[`rtnn/results/adaptive_grid/`](rtnn/results/adaptive_grid/) | Fixed full-domain grid (`GSPH_ADAPTIVE_GRID=OFF`) vs. dynamic cropped particle-bounds window (`ON`, default) | 1.03M sparse `2x1x2` domain, compact `0.552^3` control, 1M (`scene_1m.json`) & 3.94M (`scene_default.json`) | **8.43x** speedup on sparse large domain (`8.030 -> 0.952 ms/step`, micro-grid scan `6.60 -> 0.21 ms`); ~`1.00–1.01x` parity on dense domains with exact state match |
| **2. RTNN Full SPH, Snapshot Replay & Frozen Lists** | [`rtnn/README.md`](rtnn/README.md)<br>[`rtnn/results/`](rtnn/results/) | Production SMS/TRA Grid vs. RTNN (OptiX 7.1 Morton + 1,536-slot cache, first-hit reorder, or two-trace list-free) | 3.94M default dam-break (200-frame continuous, step-200 snapshot replay, & static 4.65B-edge list materialization) | **18.41x** faster continuous 200f SPH (`15.54` vs. `286.15 ms/frame`); **3.65x** faster query-major frozen list write (`42.46` vs. `155.14 ms`) |
| **3. RTNN Native CLI & Sparse-to-Dense Crossover** | [`rtnn/basic/README.md`](rtnn/basic/README.md)<br>[`rtnn/basic/SCALE.md`](rtnn/basic/SCALE.md) | `gsph_range` vs. native `optixNSearch` CLI (`auto`, `-ac 0`, `plain`, `direct`, `split`) | `samplepc.txt` (8 pts) and synthetic 3D point clouds (`16K`–`1.05M` pts, mean neighbors `1.1`–`1,115`, `K=50`) | RTNN wins on ultra-sparse clouds (`<= ~3` neighbors/pt, or `~8.9` warm query-only at 1M); Hybrid Grid wins across all denser regimes (up to **10.27x** warm query at `D=1200`) |
| **4. Five-Way GPU SPH Backends (3.94M Scene)** | [`rtnn/SPH_BACKENDS.md`](rtnn/SPH_BACKENDS.md)<br>[`rtnn/results/fourway/`](rtnn/results/fourway/) | SMS/TRA Grid vs. RTNN vs. RayTracedSPH (D3D12 DXR 1.1 inline `RayQuery`) vs. GRANIT OptiX BVH vs. GRANIT CUDA LBVH | Identical frozen snapshots at steps `7`, `50`, `200` on `scene_default.json` (3.94M particles, ~4.73B directed edges) | Step 200 GPU compute: **SMS/TRA `14.29 ms`** vs. RTNN `264.28 ms` (`18.5x`), DXR `511.91 ms` (`35.8x`), GRANIT OptiX `725.74 ms` (`50.8x`), GRANIT CUDA LBVH `3,033.64 ms` (`212.3x`; hardware BVH is **4.18x** faster than software LBVH) |
| **5. 1M-Particle Single-Pass GRANIT & 5-Way Continuous SPH** | [`rtnn/ONE_MILLION.md`](rtnn/ONE_MILLION.md)<br>[`rtnn/results/one_million/`](rtnn/results/one_million/) | All 5 backends above, with GRANIT restored to upstream **single-pass** `ContactPair` + pair-to-CSR expansion (`GSPH_GRANIT_SINGLE_PASS=ON`) | `assets/scene_1m.json` (1,000,000 particles, ~1.15B directed edges, 200-step continuous + snapshot replays) | Continuous 200f GPU mean: **SMS/TRA `3.44 ms`** vs. RTNN `46.75 ms` (`13.6x`), DXR `126.79 ms` (`36.9x`), GRANIT OptiX `178.15 ms` (`51.8x`), GRANIT LBVH `421.49 ms` (`122.5x`); single-pass saves `18–21%` (OptiX) and `35–36%` (LBVH) over two-pass |
| **6. GPU Explicit-List Neighbor Search (`cuNSearch` & Octree)** | [`rtnn/cunsearch/README.md`](rtnn/cunsearch/README.md)<br>[`rtnn/cunsearch/cpu_oracle/README.md`](rtnn/cunsearch/cpu_oracle/README.md) | Production list-free SMS/TRA vs. `Grid + CSR` vs. `cuNSearch + CSR` vs. `CUDA Adaptive Octree + CSR` (+ CPU `TreeNSearch` oracle) | 1M & 3.94M continuous SPH, frozen replays, and 131K sparse sample | 3.94M continuous: **SMS/TRA `16.06 ms`** vs. CUDA Octree+CSR `88.80 ms` (`5.53x`), Grid+CSR `94.56 ms` (`5.89x`), cuNSearch+CSR `110.18 ms` (`6.86x`); proves **on-the-fly warp streaming without materializing an 18.9 GB CSR table** is the primary speedup driver |
| **7. PeriDyno CUDA Uniform Grid & Empty-Cell Analysis** | [`rtnn/peridyno/README.md`](rtnn/peridyno/README.md)<br>[`rtnn/results/peridyno/`](rtnn/results/peridyno/) | Production SMS/TRA vs. `Grid + CSR` vs. `PeriDyno CSR` vs. list-free `PeriDyno Direct` & `PeriDyno Tiled` | 1M & 3.94M dense scenes + PeriDyno `GL_ParticleFluid` 1.03M sparse cube in compact `0.552^3` vs. `2x1x2` domain | Dense 3.94M: **SMS/TRA `15.32 ms`** vs. PeriDyno CSR `126.03 ms` (**8.23x** faster); sparse `2x1x2` with fixed full grid exposed `6.62 ms` empty-cell CUB scan cost, directly motivating `GSPH_ADAPTIVE_GRID=ON` (`0.952 ms`, Suite 1) |
| **8. GPUOpen HIPRT List-Free SPH Ported to OptiX 8** | [`rtnn/hiprt/README.md`](rtnn/hiprt/README.md)<br>[`rtnn/results/hiprt_optix/`](rtnn/results/hiprt_optix/) | SMS/TRA Grid vs. OptiX 8 ports of AMD GPUOpen Tutorial 16 (`reference` any-hit, `fused` intersection, `fast_build` vs `fast_trace`, `Morton` ray order) vs. RTNN cached | 1M continuous 200f, 131K AMD sample, 1M & 3.94M frozen snapshots | Fused intersection + Morton ray order cuts list-free OptiX 8 time by **30.9%** (`113.98 -> 78.81 ms/step` on 1M), yet **SMS/TRA (`3.42 ms`) remains 23.05x faster** (`13.61x` vs. cached RTNN `46.66 ms`) |

---

## 2. Directory Layout

All shared replay, CUPTI/OptiX/D3D12 timing infrastructure, and backend sub-modules reside under
`comparison/rtnn/` because RTNN was the first comparison harness and later backends were integrated
into the same snapshot-replay and validation framework:

```text
comparison/
├── README.md                     This master experiment overview & reproduction guide
└── rtnn/
    ├── CMakeLists.txt            Entry point included by root CMake when any GSPH_BUILD_* comparison is ON
    ├── sph_backends.cmake        Target definitions & CTest wiring for GRANIT, DXR, cuNSearch, Octree, GridCSR, PeriDyno, HIPRT
    ├── kernel_timing.cmake       Optional CUDA 13.2 CUPTI & D3D12 queue timestamp instrumentation (GSPH_KERNEL_TIMING)
    ├── replay.h / gpu_timing.*   Shared deterministic FP32 snapshot capture/replay & CUPTI activity collector
    ├── compare.py                Wall-clock & warm-up stage benchmark runner (grid, RTNN, DXR, GRANIT)
    ├── profile_sph.py            Active GPU compute profiler on identical frozen snapshots across all backends
    ├── continuous_sph.py         Multi-round order-balanced continuous 200-step GPU compute runner
    ├── grid_benchmark.py         Fixed vs. adaptive search-grid benchmark runner (ADAPTIVE_GRID.md)
    ├── validate.py / check_backends.py / audit.py
    │                             Small-scene CPU exact checks & multi-million-particle per-row audits
    ├── basic/                    Standalone RTNN point-cloud CLI (native/) & synthetic scale/density sweep
    ├── granit/                   GRANIT OptiX hardware BVH & CUDA software LBVH SPH adapters
    ├── dxr/                      RayTracedSPH native D3D12 DXR 1.1 inline RayQuery HLSL + CUDA-D3D12 interop adapter
    ├── cunsearch/                cuNSearch library build-tree patcher, CUDA adaptive octree, Grid CSR, & CPU TreeNSearch oracle
    ├── peridyno/                 PeriDyno uniform-grid CSR extractor, FP32 boundary fix, & list-free direct/tiled controls
    ├── hiprt/                    GPUOpen Tutorial 16 list-free SPH ported to NVIDIA OptiX 8
    └── results/                  Archived CSV measurements backing every Markdown report
```

---

## 3. Portable CMake Presets & Quick Build Guide

First verify that all 8 pinned reference trees in [`reference/`](../reference/README.md) are intact:

```powershell
python -B reference/setup_references.py --verify
```

[`CMakePresets.json`](../CMakePresets.json) provides ready-to-use Windows VS2022 presets for every
comparison suite. Set `CUDA_PATH` and `VCPKG_ROOT` in your shell (or copy
[`CMakeUserPresets.example.json`](../CMakeUserPresets.example.json) to `CMakeUserPresets.json` and
adjust your paths and GPU `CMAKE_CUDA_ARCHITECTURES`, e.g. `120` for RTX 5090 or `89` for RTX 4090):

| Preset Name | Targets Built | Required Host Capabilities |
|---|---|---|
| `vs2022-compare-rtnn` | `gsph`, `gsph_rtnn`, `gsph_range` | CUDA + OptiX-capable NVIDIA driver |
| `vs2022-compare-backends` | `gsph`, `gsph_rtnn`, `gsph_dxr`, `gsph_granit`, `gsph_granit_lbvh` (two-pass, CUPTI enabled) | CUDA 13.2 (CUPTI) + Windows SDK `dxc.exe` + OptiX driver |
| `vs2022-compare-backends-1m` | Same as above with `GSPH_GRANIT_SINGLE_PASS=ON` (for `<= 1M` scenes) | Same as above |
| `vs2022-compare-cunsearch` | `gsph`, `gsph_grid_csr`, `gsph_cunsearch`, `gsph_treens_cuda` (`GSPH_ADAPTIVE_GRID=OFF`, CUPTI) | CUDA 13.2 (CUPTI) only — no OptiX or DXR needed |
| `vs2022-compare-peridyno` | `gsph`, `gsph_grid_csr`, `gsph_peridyno` (`GSPH_ADAPTIVE_GRID=OFF`, CUPTI) | CUDA 13.2 (CUPTI) only — no OptiX or DXR needed |
| `vs2022-compare-hiprt` | `gsph`, `gsph_rtnn`, `gsph_hiprt_optix` (OptiX 8 + CUPTI) | CUDA 13.2 (CUPTI) + OptiX 8-capable NVIDIA driver |

Example build + CTest verification on any Windows workstation:

```powershell
$env:CUDA_PATH = "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2"
$env:VCPKG_ROOT = "D:/VCPKG/vcpkg"

# Example: cuNSearch + CUDA Octree + Grid CSR comparison suite (CUDA-only)
cmake --preset vs2022-compare-cunsearch -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build --preset vs2022-compare-cunsearch
ctest --test-dir build/vs2022-compare-cunsearch -C Release --output-on-failure --no-tests=error

# Example: 5-way SPH backends (Grid, RTNN, DXR, GRANIT OptiX & LBVH)
cmake --preset vs2022-compare-backends -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build --preset vs2022-compare-backends
ctest --test-dir build/vs2022-compare-backends -C Release --output-on-failure --no-tests=error
```

> **VRAM Note for Other Workstations:** Materializing explicit neighbor tables on the 3.94M default
> scene (`~4.73B` directed edges) requires **>22–28 GB VRAM** (tested on a 32 GB RTX 5090). On
> 12–24 GB GPUs (e.g., RTX 4090 24 GB or RTX 4080 16 GB), run explicit-CSR / cached-RTNN benchmarks
> on `assets/scene_1m.json` (1,000,000 particles, `~1.15B` edges) or run list-free modes (`grid`,
> `dxr`, `hiprt_optix`, `morton_two_traces`, `peri_direct_morton`, `peri_tiled_morton`).
