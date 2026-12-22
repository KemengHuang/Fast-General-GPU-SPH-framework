# Cross-Machine Agent Handoff Guide

Read this document (together with [`../AGENTS.md`](../AGENTS.md)) when taking over work on a new
workstation. Everything needed to build the production solver, verify numerical parity, and run all
seven external GPU/RT/octree comparison suites is self-contained inside this Git repository—**no
files in temporary `build/` folders are required**.

---

## 1. Current Project State & Milestone History

| Milestone | Commit | Summary |
|---|---|---|
| Historical Physics Reference | `e8e65e62` | Canonical 3.94M-particle dam-break physics baseline (`1.0f / sqrtf(limit)` wall-impact damping against stiff `2e7` boundary spring). |
| 256-Thread Lock-Free Hilbert SMS & Arrange Overhaul | `c6c0afb` | `kHybridBlockThreads = 256` (`8` warps/CTA, zero `BAR.SYNC`), `4x4x4` micro-cell 3D Hilbert `self` ordering, `SmsWarpSharedNeighborStream` (95/64 density, 79/48 force), `arrangeHybridFrame()` overhaul (`0.98 -> 0.66 ms`), `>340 MB` RAM/VRAM savings, `runtime_path.h` + `--scene`, restored `e8e65e62` numerical parity (`1.47x–1.71x` whole-frame speedup on RTX 5090). |
| Hilbert Median Split, Strided Cursor & GPU Init | `f81c4a1` | `sm_80+` longest-axis median split on aligned same-cell Hilbert task pairs, shared strided Y/Z row cursor, GPU `FluidLattice` initializer (`1,896 B` upload for 3.94M particles), `d_sort_pairs_` scratch reuse (`-31.55 MB`), and `tests/hybrid_regression.py` (`16.54 -> 15.69 ms` on 3.94M; `54.44 -> 52.12 ms` on 5.36M). |
| Adaptive Search Grid & External GPU Comparisons | `e3a8617` | `GSPH_ADAPTIVE_GRID=ON` (cropped active coarse-cell window with outer-layer escape retry: **8.43x** speedup on sparse `2x1x2` domain, `~15.26 ms` GPU compute on 3.94M), `tests/adaptive_grid.py`, `assets/scene_1m.json`, and 7 external GPU/RT/octree comparison suites under `comparison/rtnn/`. |
| Self-Contained `reference/` & Cross-Machine Handoff | `HEAD` | Moved all 8 pinned upstream reference trees (`rtnn`, `GRANIT`, `cuNSearch`, `TreeNSearch`, `peridyno`, `optix-dev`, `HIPRTSDK`, `RayTracedSPH`, `<6 MB` total) out of `build/references/` into tracked [`reference/`](../reference/README.md), added `reference/setup_references.py`, `CMakeUserPresets.example.json`, `vs2022-compare-*` presets, [`comparison/README.md`](../comparison/README.md), and this handoff guide. |

---

## 2. Five-Minute Bootstrap on a New Windows Machine

### Step 2.1 — Required Toolchain
1. **Visual Studio 2022 (v143 C++ toolset, MSVC 19.44)** + Windows 10/11 SDK (`10.0.22621+`; SDK `dxc.exe` is required only when building `GSPH_BUILD_DXR=ON`).
   - **CRITICAL:** If Visual Studio 2026 (MSVC 14.52) is also installed on the machine, **do not** use the VS2026 generator or `--allow-unsupported-compiler`—CUDA 13.2 `cudafe++` crashes on MSVC 14.52. Always use the `Visual Studio 17 2022` presets (`-T v143,host=x64,cuda=...`), which work even without installing CUDA MSBuild files into VS2022.
2. **CUDA Toolkit 12.4+ or 13.2+** (`13.2` is required only when enabling `-DGSPH_KERNEL_TIMING=ON` for CUPTI concurrent-kernel profiling; normal builds and `--benchmark` wall-clock timings work on CUDA 12.x and 13.x).
3. **CMake >= 3.21** (Visual Studio 2022 bundles CMake 3.31 under `Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe`).
4. **vcpkg packages (`x64-windows`):**
   ```powershell
   # Headless compute & all comparison suites only need jsoncpp:
   vcpkg install jsoncpp --triplet x64-windows
   # Optional interactive OpenGL GUI also needs glew and freeglut:
   vcpkg install glew freeglut jsoncpp --triplet x64-windows
   ```
5. **Python 3.8+** (for `ctest` regression scripts and benchmark runners; install `pip install numpy scipy` if running the large-scale per-particle comparison audits in `comparison/`).

### Step 2.2 — Create Your Local Machine Preset (`CMakeUserPresets.json`)
Copy [`CMakeUserPresets.example.json`](../CMakeUserPresets.example.json) to `CMakeUserPresets.json`
(gitignored) and set three machine-specific fields:
- `CUDA_PATH` / `CUDA_PATH_V13_2`: your CUDA toolkit directory (forward slashes)
- `VCPKG_ROOT`: your vcpkg directory (forward slashes)
- `CMAKE_CUDA_ARCHITECTURES`: your GPU's native SM version (`"120"` for RTX 5090, `"89"` for RTX 4090 / L40S, `"86"` for RTX 3090, `"80"` for A100)

```powershell
Copy-Item CMakeUserPresets.example.json CMakeUserPresets.json
# Edit CMakeUserPresets.json for this machine's CUDA_PATH, VCPKG_ROOT, and CMAKE_CUDA_ARCHITECTURES
```

### Step 2.3 — Verify Reference Sources, Build & Run Regression Tests
Run from the repository root in PowerShell:

```powershell
# 1. Verify all 8 pinned reference trees in reference/ (SHA-256 check, <0.2s)
python -B reference/setup_references.py --verify

# 2. Configure & build the production headless solver and shared-memory reference
cmake --preset local-headless
cmake --build --preset local-headless
cmake --preset local-shared
cmake --build --preset local-shared

# 3. Run the fast 11-scene CUDA & CPU all-pairs density regression suite
ctest --test-dir build/local-headless -C Release --output-on-failure
ctest --test-dir build/local-shared -C Release --output-on-failure

# 4. Smoke-test the 3.94M default dam-break scene (6 frames)
build/local-headless/Release/gsph.exe --benchmark 6
```

Expected 6-frame aggregate checksum on `assets/scene_default.json` (`3,944,312` particles):
- `sum_x ≈ 1752259.45`, `sum_y ≈ 1744953.75`, `sum_z ≈ 1752259.45`, `sum_inverse_density ≈ 1416.53`
  (first 4 fields are permutation-invariant; the 5th index-weighted field varies slightly across runs due to atomic micro-cell sorting).

---

## 3. Non-Negotiable Architecture & Physics Invariants

Before modifying any solver or grid code, keep these invariants intact:

1. **`position_d.w` stores reciprocal density (`1 / rho`), NOT `rho`.** Density writes `__fdividef(1.0f, stored_density)`; force and integration multiply by `.w`.
2. **Velocity/acceleration limiters (`src/solver/integration_kernels.cu`) must remain `1.0f / sqrtf(limit)`** (matching `e8e65e62`). Changing them to `sqrtf(limit / speed)` breaks wall-impact damping against the `2e7` boundary penalty spring and causes ~107k airborne spray particles.
3. **Lock-free 256-thread (`8`-warp) SMS CTAs (`GSPH_USE_REGISTER_SMS=ON`).** Each warp processes 1 task (`32` particles) through warp-private shared ring tiles (`SmsWarpSharedNeighborStream`, 95/64 in density, 79/48 in force) with **zero `__syncthreads()`**. Do not add software-pipelined batch prefetching (pushes force to ~96 regs and halves FPS). Check `cuobjdump -res-usage` after any kernel edit (`STACK:0 LOCAL:0`, ~40 regs density, ~60 regs force).
4. **Adaptive search grid (`GSPH_ADAPTIVE_GRID=ON`, default).** World-space coordinates, `kDevSysPara.grid_size`, and wall bounds stay fixed; `SearchGrid` crops only the coarse/micro indexing window (`origin`, `size`) with 2-cell padding and retries automatically from the preserved input buffer if any particle lands in a non-boundary outer-shell cell. Always obtain coarse-grid view pointers (`d_cell_offset_`, `d_cell_nump_`) **after** `arrangeHybridFrame()` because buffer growth can relocate `d_cell_offset_M`.
5. **Historical `judgeTask` pairing & GUI task colors.** Keep `judgeTask` solely matching `cellid` on globally aligned pairs `(2k, 2k+1)` (no spatial-volume heuristic), and preserve cyan (`isSame` SMS), yellow (independent SMS), and magenta (TRA) colors in GUI builds (`!GSPH_HEADLESS`).

---

## 4. Running or Extending Comparison Experiments

See [`../comparison/README.md`](../comparison/README.md) for the complete experiment matrix and
[`../reference/README.md`](../reference/README.md) for the 8 pinned reference trees.

### Ready-to-Use Comparison Presets (`CMakePresets.json`)
If `CUDA_PATH` and `VCPKG_ROOT` are exported in your environment, configure and build any comparison
suite directly (append `-DCMAKE_CUDA_ARCHITECTURES=<arch>` to match the local GPU):

```powershell
# Suite A: RTNN SPH & range search (gsph, gsph_rtnn, gsph_range)
cmake --preset vs2022-compare-rtnn -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build --preset vs2022-compare-rtnn

# Suite B: 5-way GPU SPH backends with CUPTI/D3D12 kernel timing
# (gsph, gsph_rtnn, gsph_dxr, gsph_granit, gsph_granit_lbvh)
cmake --preset vs2022-compare-backends -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build --preset vs2022-compare-backends

# Suite C: 1M-particle single-pass GRANIT + 5-way SPH (GSPH_GRANIT_SINGLE_PASS=ON)
cmake --preset vs2022-compare-backends-1m -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build --preset vs2022-compare-backends-1m

# Suite D: CUDA-only cuNSearch + Adaptive Octree + Grid CSR (GSPH_ADAPTIVE_GRID=OFF)
cmake --preset vs2022-compare-cunsearch -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build --preset vs2022-compare-cunsearch

# Suite E: CUDA-only PeriDyno uniform grid + list-free direct/tiled controls
cmake --preset vs2022-compare-peridyno -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build --preset vs2022-compare-peridyno

# Suite F: GPUOpen HIPRT list-free SPH ported to NVIDIA OptiX 8
cmake --preset vs2022-compare-hiprt -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build --preset vs2022-compare-hiprt
```

Standalone auxiliary targets:
- **Native RTNN point-cloud CLI (`optixNSearch.exe`):** `comparison/rtnn/basic/native/CMakeLists.txt` (reads `reference/rtnn`).
- **CPU TreeNSearch exact count oracle (`tree_oracle.exe`):** `comparison/rtnn/cunsearch/cpu_oracle/CMakeLists.txt` (reads `reference/TreeNSearch`, requires OpenMP + AVX2).

### Important Hardware / VRAM Notes When Switching Computers
- **VRAM budget:** The 3.94M default scene (`assets/scene_default.json`) has `~4.65B–4.73B` directed neighbor edges (`~18.9 GB` just for 32-bit CSR neighbor IDs, `~22.6 GiB` for RTNN's 1,536-slot cache). Explicit-list runs on `scene_default.json` require a **32 GB GPU** (such as RTX 5090).
- **Running on 12–24 GB GPUs (e.g., RTX 4090 / 4080 / 3090):**
  - The production solver `gsph.exe` uses `< 1.1 GB` VRAM on `scene_default.json` and runs on any modern CUDA GPU.
  - For explicit-CSR and cached-RTNN comparisons on `<= 24 GB` GPUs, use `--scene assets/scene_1m.json` (`1,000,000` particles, `~1.15B` edges) or run the list-free comparison backends (`grid`, `dxr`, `hiprt_optix`, `morton_two_traces`, `peri_direct_morton`, `peri_tiled_morton`).
- **Output CSV safety:** Every benchmark Python script opens output CSVs in exclusive-create mode (`"x"`) so archived results in `comparison/rtnn/results/` are never accidentally overwritten. Always pass a fresh `--csv` or `--out` path under `build/` when running new measurements.
- **Nsight Compute vs CUPTI:** On drivers that restrict hardware perf counters to admin users, `ncu` may fail unless launched elevated; `-DGSPH_KERNEL_TIMING=ON` uses the CUDA 13.2 CUPTI Activity API (`comparison/rtnn/gpu_timing.cpp`) and D3D12 timestamp queries (`comparison/rtnn/dxr/dxr.cpp`) without requiring admin privileges.

---

## 5. Quick File Map

- **Production entry & CLI:** [`src/main.cpp`](../src/main.cpp), [`src/simulation/sph_hybrid_system.cpp`](../src/simulation/sph_hybrid_system.cpp), [`src/core/runtime_path.h`](../src/core/runtime_path.h)
- **Adaptive grid, micro-cell sort & Hilbert task builder:** [`src/core/search_grid.h`](../src/core/search_grid.h), [`src/grid/sph_arrangement.h`](../src/grid/sph_arrangement.h), [`src/grid/sph_arrangement.cu`](../src/grid/sph_arrangement.cu)
- **Hybrid SMS/TRA CUDA kernels:** [`src/solver/kernel_common.cuh`](../src/solver/kernel_common.cuh), [`src/solver/density_kernels.cu`](../src/solver/density_kernels.cu), [`src/solver/force_kernels.cu`](../src/solver/force_kernels.cu), [`src/solver/integration_kernels.cu`](../src/solver/integration_kernels.cu)
- **Regression tests:** [`tests/hybrid_regression.py`](../tests/hybrid_regression.py), [`tests/adaptive_grid.py`](../tests/adaptive_grid.py)
- **Pinned reference sources & verifier:** [`reference/README.md`](../reference/README.md), [`reference/manifest.json`](../reference/manifest.json), [`reference/setup_references.py`](../reference/setup_references.py)
- **Comparison suite & reports:** [`comparison/README.md`](../comparison/README.md), [`comparison/rtnn/SPH_BACKENDS.md`](../comparison/rtnn/SPH_BACKENDS.md), [`comparison/rtnn/ONE_MILLION.md`](../comparison/rtnn/ONE_MILLION.md), [`comparison/rtnn/ADAPTIVE_GRID.md`](../comparison/rtnn/ADAPTIVE_GRID.md), [`comparison/rtnn/cunsearch/README.md`](../comparison/rtnn/cunsearch/README.md), [`comparison/rtnn/peridyno/README.md`](../comparison/rtnn/peridyno/README.md), [`comparison/rtnn/hiprt/README.md`](../comparison/rtnn/hiprt/README.md)
- **Deep architectural & optimization history:** [`code_analysis.md`](code_analysis.md), [`optimization_report.md`](optimization_report.md), [`known_issues.md`](known_issues.md)
