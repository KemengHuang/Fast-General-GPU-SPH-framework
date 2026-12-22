# Agent Notes: Fast-General-GPU-SPH-framework

This document contains agent-focused context for working on the project.

## Project Overview

A GPU SPH (Smoothed Particle Hydrodynamics) framework that uses a uniform-grid neighbor search
with a hybrid SMS/TRA scheduling strategy. The codebase mixes C++ host code, CUDA device code,
GLUT/GLEW rendering, JSON-based scene configuration, and an opt-in multi-backend GPU neighbor-search
comparison suite (`comparison/` + pinned upstream sources in `reference/`).

> **Cross-Machine Agent Handoff:** When onboarding on a new machine, read
> [`agent_docs/HANDOFF.md`](agent_docs/HANDOFF.md) first for the 5-minute bootstrap, `CMakeUserPresets.json`
> setup, `python -B reference/setup_references.py --verify` check, VRAM guidance, and comparison
> suite presets (`vs2022-compare-*`).

## Repository Layout

| Path | Purpose |
|------|---------|
| `src/main.cpp` | Common CLI entry point (`--benchmark N` / `--headless N`, `--scene <path>` / `-s <path>`); dispatches headless or optional GUI mode |
| `src/` | All project source and headers |
| `src/core/` | Shared utilities: CUDA helpers, math, parameters, `SearchGrid` adaptive window (`search_grid.h`), runtime asset path resolver (`runtime_path.h`), timers |
| `src/cuda_prescan/` | Prefix-sum helpers used by `grid/sph_arrangement.cu` (`scan.cu` is compiled; `prefix_sum.cu` is header-guarded and included by `scan.cu`) |
| `src/grid/` | Uniform-grid construction and particle sorting (`sph_arrangement`) |
| `src/io/` | GPU model loader/reader and statistics I/O |
| `src/particle/` | Particle buffer definitions and management (`particle_buffer`) |
| `src/render/` | Optional GLUT/GLEW GUI, camera state, screenshot, textures, CUDA-GL bridge |
| `src/simulation/` | High-level simulation class, marching cubes, PCISPH factor helpers |
| `src/solver/` | CUDA SPH kernels split by physics: density, force, integration, PCI-SPH, plus device context and host dispatch |
| `assets/` | Runtime JSON scenes (`scene_default.json` 3.94M, `scene_1m.json` 1.00M, `scene_default1.json` 5.36M), statistics files, `ball32.png` |
| `reference/` | Pinned, unmodified upstream reference sources (`rtnn`, `GRANIT`, `cuNSearch`, `TreeNSearch`, `peridyno`, `optix-dev`, `HIPRTSDK`, `RayTracedSPH`) + `manifest.json` and `setup_references.py` |
| `comparison/` | Reproducible GPU/RT/octree SPH & neighbor-search benchmark suite (`comparison/README.md`, `comparison/rtnn/*`) and archived CSV results |
| `tests/` | CUDA & CPU all-pairs regression suites (`hybrid_regression.py`, `adaptive_grid.py`) |
| `agent_docs/` | Architecture walkthrough, chronological optimization report, known issues, and cross-machine `HANDOFF.md` |
| `shaders/` | GL vertex/fragment shaders (currently `particle.vs` / `particle.fs`) |
| `third_party/lodepng/` | Third-party PNG loader |
| `data/` | Empty placeholder for runtime output |
| `build/` | CMake/Visual Studio build tree (ignored by git; never store permanent reference checkouts here) |

## Build Environment

- **Recommended local workflow after the 2026-10-26 VS2026 upgrade:**
  `cmake --preset local-release` followed by `cmake --build --preset local-release`.
  `local-headless` and `local-shared` select the two benchmark builds. These ignored user
  presets specify CUDA/vcpkg paths and architecture `120`; the shared `vs2022-*` presets select
  VS2022/v143 and read `CUDA_PATH`/`VCPKG_ROOT`. They use isolated `build/<preset-name>` folders.
  VS2026/MSVC 14.52 made CUDA 13.2's compiler probe crash; do not reuse the old VS2026 cache or
  add `--allow-unsupported-compiler`. An explicit CUDA toolset directory loads the integration
  files from the toolkit itself, without copying them into the VS2022 installation.
- **OS:** Windows 10/11
- **IDE:** Visual Studio 2022 Community
- **CUDA:** 12.x / 13.x (tested with 12.4.131 and 13.2.51)
- **CMake:** >= 3.18 (>= 3.21 for `CMakePresets.json`)
- **MSBuild:** Visual Studio 2022 toolset
- **vcpkg packages:** `jsoncpp`; GUI builds also need `glew` and `freeglut` (x64-windows)

### Configure

```bash
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
```

For a compute-only build with no GL dependencies or render sources:

```bash
cmake -S . -B build-headless -G "Visual Studio 17 2022" -A x64 ^
  -DGSPH_HEADLESS=ON
```

If vcpkg is not on the default search path, pass the toolchain file:

```bash
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 ^
  -DCMAKE_TOOLCHAIN_FILE=C:/path/to/vcpkg/scripts/buildsystems/vcpkg.cmake
```

### Build

```bash
cmake --build build --config Release
```

The executable is `build/Release/gsph.exe` (or `build/<preset-name>/Release/gsph.exe` when using
presets). The VS startup project is set to `gsph` and `VS_DEBUGGER_WORKING_DIRECTORY` points to
`${CMAKE_CURRENT_SOURCE_DIR}` (the project root).

## Runtime Assets

`src/core/runtime_path.h` (`sph::resolveRuntimePath`) resolves relative asset paths against the
compile-time `GSPH_PROJECT_ROOT_DIR` first during local development (so editing JSON files under
`<project-root>/assets/` takes effect immediately without rebuilding), falling back to the current
working directory and the executable directory for standalone packaged distributions.
`CMakeLists.txt` also copies `assets/` (and `shaders/` for GUI builds) next to `gsph.exe` at
`POST_BUILD` time for portable packaging:

- `scene_default.json`
- `scene_default1.json`
- `ball32.png`
- `insts_latency.json`
- `sph_sms_arti_block_statistics.json`
- `sph_tra_arti_block_statistics.json`
- `shaders/particle.vs`
- `shaders/particle.fs`

Default paths are defined in:

- `src/simulation/sph_hybrid_system.cpp` (`kDefaultSceneFileName`, resolved via `resolveRuntimePath`; override at runtime with `--scene <path>` or `-s <path>`)
- `src/render/sph_hybrid_system_gl.cpp` (`assets/ball32.png`, resolved via `resolveRuntimePath`)
- `src/io/gpu_model.cu` / `src/io/gpu_model_reader.cpp` (statistics JSONs, resolved via `resolveRuntimePath`)

## Important Implementation Notes

- **`GSPH_HEADLESS=ON` is a compile-time graphics boundary.** CMake skips GL/GLEW/GLUT lookup
  and linking, excludes `src/render/` and lodepng, defines `GSPH_HEADLESS=1`, omits all
  GL/CUDA-GL members and calls from `HybridSystem`, and skips allocating unused device
  `final_position` and `color` buffers. Both headless and GUI executables accept
  `--benchmark N` / `--headless N` and `--scene <path>` / `-s <path>`; the headless executable
  defaults to a 200-frame benchmark. Scene JSON files may optionally override `kernel`,
  `time_step`, `rest_density`, `gas_constant`, `viscosity`, and `wall_damping`, and omit
  `xx`/`yy`/`zz` (auto-derived from `fluid_block` bounds).
- **CUDA textures were removed.** Older versions used `tex1Dfetch`; the current code reads
  particle data directly from global memory (`buff_list.position_d[idx]`,
  `buff_list.evaluated_velocity[idx]`). Do not reintroduce texture references.
- **Default scene is heavy.** `assets/scene_default.json` generates ~3.94M particles and may
  take a while to initialize. For quick iteration, pass `--scene <smaller-scene.json>`.
- **Grid-cell lookup uses precomputed reciprocals and safe boundary clamping.**
  `ParticlePos2CellPos*` and `ParticlePos2CellIdx*` take `inv_cell_size` (multiplication) and
  clamp coordinates into `[0, grid_limit - 1]` to prevent negative-float-to-`ushort` UB and
  out-of-bounds `-1` histogram writes; `CellPos2CellIdx*` continue to return `kInvalidCellIdx`
  for out-of-domain neighbor-cell queries.
- **`position_d.w` stores 1/density, not density.** The density pass writes the reciprocal
  (after the SMS-side clamp); the force pass and the integration kernels multiply by it
  (`a * w` instead of `a / w`), eliminating the per-neighbor-pair reciprocal. Any new consumer
  that needs the actual density must invert it at the use site.
- **Do not hand-pipeline the SMS register-path loops with prefetching**: it pushes the force
  kernel to 96 registers and roughly halves throughput (measured 2026-08-27).
- **Production SMS CTA & traversal architecture (`GSPH_USE_REGISTER_SMS`).**
  Tasks are fixed at 32 particles (`1` warp) per task. The legacy shared-memory baseline
  (`GSPH_USE_REGISTER_SMS=OFF`) uses 64 threads (`2` tasks) per block, whereas the default
  register/hybrid path (`GSPH_USE_REGISTER_SMS=ON`) uses lock-free **256-thread (`8`-warp /
  `8`-task) CTAs** (`kHybridBlockThreads = 256`) with zero cross-warp `BAR.SYNC` stalls:
  - `knBuildHilbertSmsIndices` starts from the `4x4x4` Hilbert order (`kHilbert64`).
    On sm_80+ a stable longest-axis median split may regroup the 64 self indices in
    a globally aligned, full same-cell task pair. Keep leading odd tasks and partial
    tails in Hilbert order. The split affects neither physical storage nor neighbor
    accumulation order. Its integer coordinates are for scheduling only.
  - Each warp streams tight AABB-culled neighbors through constant-base warp-private shared tiles
    (`SmsWarpSharedNeighborStream`: 95-slot / 64-batch in density, 79-slot / 48-batch in force).
  - The historical `judgeTask` kernel remains the sole `isSame` classification/coloring authority
    on globally aligned task pairs (`kSmsTasksPerBlock = 2`), packing combined bounds into
    `paired_bounds` and padding an odd tail. Do not add a spatial-volume heuristic to `judgeTask`.
- **Preserve the historical task colors.** The density pass colors `isSame` SMS tasks cyan,
  independent SMS tasks yellow, and TRA particles magenta. These colors are a visual scheduler
  diagnostic, not merely presentation styling. GUI builds retain all three writes; headless
  builds compile out render-only color and `final_position` work because neither has a consumer.
- **Broken legacy kernels are kept but marked.** `knComputeDensitySMS/SMS64`,
  `knComputeForceSMS/SMS64` have uninitialized `cell_id` (assignments commented out) — launching
  them is undefined behavior. They are not on the live path; do not call them without restoring
  the missing pieces.
- **Screenshot capture runs before `glutSwapBuffers`** (back buffer is undefined after a swap)
  and creates the `screenshot/` directory on demand.
- **CMake recursively collects simulation sources under `src/`.** GUI builds add `src/render/`
  and `third_party/lodepng/`; headless builds filter both out. `prefix_sum.cu` is header-guarded
  and is pulled in by `scan.cu`; the glob only makes it visible in the IDE tree.
- **Unused dependencies were removed from CMake.** `Eigen3`, `cublas`, `cusparse`, and
  `cusolver` are not linked anymore because they are not used in the source.

## Coding Conventions

- Line endings are normalized to LF (see `.gitattributes`).
- Indent with 4 spaces (see `.editorconfig`).
- Source files should be UTF-8.
- Keep comments in English; remove or translate garbled/non-ASCII comments.
- Prefer minimal changes; large kernel-file splits and renderer refactors are out of scope for
  light cleanups.

## Performance Notes

- **CUDA architecture is pinned to the local GPU.** `CMakeLists.txt` sets
  `CMAKE_CUDA_ARCHITECTURES` to `89` for the RTX 4090 workstation. Reconfigure after pulling
  changes so the cache entry is updated. Pass `-DCMAKE_CUDA_ARCHITECTURES=120` explicitly for
  the RTX 5090 benchmark workstation.
- **Optimized builds enable IPO/CUDA device LTO by default.** `GSPH_ENABLE_IPO=ON` applies to
  Release and RelWithDebInfo. On RTX 5090 / CUDA 13.2 it improved 500-frame wall time by about
  2%; disable it only for toolchain compatibility or a controlled A/B.
- **MSVC `/O2` is only added in Release/RelWithDebInfo.** Debug builds keep the default `/Od`
  and `/RTC1`; this avoids the "/O2 and /RTC1 are incompatible" error when building the
  `Debug` configuration in Visual Studio.
- **CUDA-GL interop is used for rendering.** `HybridSystem::drawParticles()` registers the
  position/color VBOs with CUDA and copies `final_position`/`color` directly from device memory
  into the VBOs with a small kernel (`copyParticleDataToVBOs`). This avoids the previous
  synchronous D2H + `glBufferData` host round-trip.
- **Per-frame CUDA event creation was removed.** Timing events are created once and reused.
  The detailed timing path still synchronizes on the last event, so turn off
  `get_detailed_time_` for maximum throughput.
- **The leftover benchmark file** (`combine666...txt`) and its locked file handle were removed;
  the file is no longer opened at startup.
- **Adaptive search grid (`GSPH_ADAPTIVE_GRID=ON`).** Keep world-space particle positions,
  `kDevSysPara.grid_size` and wall bounds fixed. `SearchGrid` supplies a coarse-cell origin and
  local dimensions. Quantize before subtracting the origin. Restore global integer coordinates
  before multiplying by cell size for geometric culling. Validate the outer layer before physics.
  `d_cell_offset_M` owns all coarse grid views. Obtain the pointers after `arrangeHybridFrame()`
  because an expanding window may move them.
- **Scalar D2H data is contiguous and overlapped with tail setup.** The first three slots in
  `d_hybrid_counts_` store TRA count, SMS task count and active SMS cells. Adaptive mode adds
  six extrema and a scratch area for warp reductions. Read the first nine ints (36 bytes) in
  adaptive mode or the first two (8 bytes) in fixed mode with a single asynchronous copy to
  pinned `h_hybrid_counts_pinned_`. Record `counts_ready_event_` before `judgeTask` and
  `knBuildHilbertSmsIndices` so the host wakeup overlaps GPU work.
- **Hybrid kernel launch sizing.** The density/force hybrid kernels read the TRA/SMS split
  point (`d_middle_value_`) and the SMS task count (`d_num_cta_`) directly from device memory
  and size their own branch split; the CMake option `HYBRID_DEVICE_GRID_SIZING`
  selects the host-side strategy. `0` (default) keeps one pinned async readback + event sync
  in ordinary frames and launches exact grids. `1` over-provisions and skips the task-count
  sync. Adaptive mode then requires a separate six-int bounds readback each step.
- **Tuned launch bounds are enabled on the hybrid kernels:** for `GSPH_USE_REGISTER_SMS=ON`
  (`kHybridBlockThreads = 256`), density uses `__launch_bounds__(256, 6)` and force uses
  `__launch_bounds__(256, 4)`. On RTX 5090 / `sm_120`, both builds are spill-free (`STACK:0
  LOCAL:0`): mixed density uses 40 registers and 13,760 B shared (6 CTAs/SM = 100%
  occupancy), force uses 60 registers and 21,824 B shared (4 CTAs/SM = 32 warps/SM). Recheck
  with `cuobjdump -res-usage` after kernel edits or when changing the target architecture.
- **Invariant SPH coefficients are precomputed on the host.** The live kernels consume
  `inv_rest_density`, `density_scale`, `half_spiky_value`, `viscosity_visco_value`,
  `grad_color_scale`, and `lplc_color_scale`; do not re-expand these into per-particle products
  or division.
- **Streamlined `arrangeHybridFrame()` and reduced memory footprint (>340 MB saved).**
  `sortCurrentGrid()` uses `__match_any_sync` warp-aggregated atomics, packed 64-bit
  `uint2` `(micro_cell, offset)` pairs, in-place `cub::DeviceScan::ExclusiveSum` on
  `d_cell_offset_M` (eliminating the separate 40.3 MB `d_cell_nump_M`), and `.cs` streaming
  loads/stores in `CountingSort_Result_M` (keeping sorted `position_d` L2-resident and omitting
  scattered `hash_new` writes). `knBuildCoarseCellsAndBlockReqs` fuses coarse-cell info with
  6-neighbor task estimation, and `knArrangeSmsTasks` fuses single-pass TRA stream compaction
  (eliminating the 4-kernel `CountingSortCUDA_Two9_M`), active SMS cell compaction, and binary
  search on `d_cell_offset_M`. The two index arrays are disjoint views of `d_sort_pairs_`
  after scatter. Only the allocation owner may be freed. Keep the next sort ordered after
  both physics passes. GUI double-buffering shares a single `color` buffer.
- **Thrust has been removed.** All scans and legacy key/pair sorts use CUB. `Arrangement`
  maintains one `d_cub_temp_` buffer sized on capacity growth to the maximum of every
  `DeviceScan`/`DeviceRadixSort` request, plus persistent index alternate buffers. Do not
  reintroduce per-frame CUB temp queries/allocations or Thrust headers.
- **The same-cell pair-force prototype is experimental and off by default.**
  `GSPH_ENABLE_SAME_CELL_PAIR_FORCE=ON` computes same-cell pairs once using shared atomics, but
  measured ~35.5 ms/frame versus ~22.8 ms for the normal gather force. It is retained only as a
  reproducible research path, not as an optimized configuration.
- **Scene initialization.** `FluidLattice` samples each axis using FP32 addition. The CUDA
  initializer expands the Cartesian product in Z-fastest order and borrows the inactive
  scatter position buffer for the axis upload. `recomm_nump` is a legacy hint. Only the GUI
  fallback needs a pinned host particle buffer.
- **Experimental force staging.** Pair-once and cooperative force staging require
  `kForceBlockThreads = 64`. Keep the host launch count and device task indexing in sync.
  The default register kernels still use 256 threads. Run `ctest --test-dir build/local-headless
  -C Release --output-on-failure` for the small scheduling and density regression cases.
- **Velocity/acceleration limiters match reference commit `e8e65e62`.** `knIntegrateVelocityE`
  and `knIntegrateVelocitySimWave` scale over-limit accelerations/velocities (`speed > acc_limit`
  or `speed > vel_limit`, where `limit` is squared magnitude) by `1.0f / sqrtf(limit)`, matching
  `e8e65e62` wall-impact damping against the stiff `alpha = 2e7` boundary penalty spring. Do not
  change this back to `sqrtf(limit / speed)` without retuning wall parameters: doing so causes
  violent wall-rebound spray (~107k airborne TRA particles instead of ~3.7k at frame 200).
- **Benchmark timing.** `runBenchmark` takes stage averages from up to five warm-up frames.
  The measured loop retains the exact-grid count wait but drops the end-of-frame timing wait
  and drains with a final `cudaDeviceSynchronize`. The fourth checksum is the sum of reciprocal
  densities. The fifth is order-dependent.
- **Detailed timing is off by default.** Set `get_detailed_time_ = true` in
  `src/simulation/sph_hybrid_system.h` only when you need per-stage timing; it still inserts a
  per-frame `cudaEventSynchronize`.

## Common Issues

- If Visual Studio has the `.vs` database open, `rm -rf build` may fail. Reconfigure in place
  with `cmake -S . -B build ...` instead.
- Missing DLLs (`freeglut.dll`, `glew32.dll`, `jsoncpp.dll`) must be placed next to the
  executable or on `PATH`.
