# Code Analysis — Fast-General-GPU-SPH-framework

This walkthrough describes the working tree following `c6c0afb`. Historical measurements and
the original issue numbers are preserved below.

## 1. Architecture Overview

GPU SPH fluid solver using a uniform-grid neighbor search with a hybrid **SMS/TRA** scheduling
strategy. C++17 host code + CUDA device code + optional fixed-function GLUT/GLEW rendering + JSON
scene files. Targets: Windows / VS2022 (`v143`) / CUDA 12.x & 13.x / RTX 4090 (`sm_89`) and
RTX 5090 (`sm_120`).

### Per-frame live path (`HybridSystem::tick`, `src/simulation/sph_hybrid_system.cpp`)

| Stage | What runs |
|---|---|
| Arrange | `Arrangement::arrangeHybridFrame()` (`src/grid/sph_arrangement.cu`): `__match_any_sync` warp-aggregated micro-cell histogram + packed `uint2` sort pairs → in-place `cub::DeviceScan::ExclusiveSum` on `d_cell_offset_M` → `.cs`-streamed physical particle scatter (`CountingSort_Result_M`) → fused coarse-cell info & 6-neighbor task estimation (`knBuildCoarseCellsAndBlockReqs`) → CUB task-offset scan → fused single-pass TRA compaction, active SMS cell compaction, and binary-searched `BlockTask` generation (`knArrangeSmsTasks`) → combined counts and bounds `cudaMemcpyAsync` + `counts_ready_event_` overlapped with `judgeTask` and `4x4x4` 3D Hilbert `self` index building (`knBuildHilbertSmsIndices`) |
| Density | `computeDensityHybridKernel` — one fused launch; TRA gathers sparse particles through `compact_indices`; default register SMS (`GSPH_USE_REGISTER_SMS=ON`) runs lock-free **256-thread (`8`-warp / `8`-task) CTAs** over Hilbert-ordered `sms_self_indices`, streaming tight AABB-culled neighbors through warp-private shared tiles (`SmsWarpSharedNeighborStream`, 95-slot / 64-batch) and writing `1/rho` to `position_d.w` |
| Force | `computeForceHybridKernel` — same 256-thread (`8`-warp) lock-free CTA layout and Hilbert `sms_self_indices`, streaming surviving `(pos, vel_press)` pairs through 79-slot / 48-batch warp-private shared tiles with `0-ULP` FP32 neighbor accumulation order |
| Integrate | `knIntegrateVelocityE` — pure-FP32 leapfrog velocity/position update with reference `e8e65e62` wall-impact damping (`1.0f / sqrtf(limit)`); headless builds skip the unused render-space `final_position` transform/write |
| Render (GUI only) | `render/particle_vbo_copy.cu` writes `final_position`/`color` directly into CUDA-registered GL VBOs. `GSPH_HEADLESS=ON` excludes this kernel, all GL code, unused `final_position`/`color` VRAM buffers, and density-pass color writes. |

The historical scheduler colors are retained in GUI builds: `isSame` SMS tasks are cyan,
independent SMS tasks are yellow, and TRA particles are magenta.

Neighbor search: coarse cell size = kernel radius `h` (`27` neighbor cells); both paths iterate 9
x-major rows (`y, z in {-1, 0, 1}`) and merge 3 x-adjacent cells into one contiguous index range.
The micro-grid refinement subdivides each coarse cell into `4x4x4 = 64` micro-cells (`0.25h`) so
partial x-ranges at row ends and warp AABB bounds are resolved directly from `d_cell_offset_M`.

Everything outside this path — plain `SMS`/`SMS64`/`TRA` kernels, PCISPH, multiphase, marching
cubes, and `cuda_prescan/` — is **dead at runtime**.

## 2. Module Notes

### `src/core/` — parameters, math, runtime paths
- `runtime_path.h` (`sph::resolveRuntimePath`) resolves relative `assets/...` paths against the
  compile-time `GSPH_PROJECT_ROOT_DIR` first during local development (so editing
  `<project-root>/assets/scene_default.json` takes effect immediately without rebuilding), falling
  back to the current working directory and executable directory for standalone distributions.
- `sph_utils.cuh` sets `kHybridBlockThreads = 256` (`8` tasks/block) when `GSPH_USE_REGISTER_SMS=1`
  (`64` when `0`), and clamps `ParticlePos2CellPos*` / `ParticlePos2CellIdx*` coordinates into
  `[0, grid_limit - 1]` (`clampScaledCoord`) to eliminate negative-float-to-`ushort` UB and
  out-of-bounds `-1` histogram `atomicAdd` writes.

### `src/solver/` — CUDA kernels
- The default per-frame physics kernels are `computeDensityHybridKernel`,
  `computeForceHybridKernel` and `knIntegrateVelocityE`. Physics constants broadcast via
  `__constant__ SystemParameter kDevSysPara`.
- `SmsWarpSharedNeighborStream::stageBatch` centralizes warp AABB filtering and ordered
  compaction. `nextBatch` directly indexes a consecutive group of 32 when the current
  segment has room. It walks segments only for split batches and the tail.
- Short cuts in Y and Z may cost more than scanning the full interval. Each warp uses
  the candidate count per X slice to select a contiguous range or strided ranges.
  A packed cursor tracks the remaining ranges, Z steps and micro-cell width.
  The per-particle distance checks still determine actual support. SMS density clamps
  the poly6 difference at zero and excludes near-zero distances before adding the
  analytic self contribution.
- `SharedSmsNeighbors<WithVelocity>` supplies the two shared reference aliases. Its
  bounded cursor skips empty Z slices. Independent warps synchronize locally and
  paired warps synchronize across their 64-thread block.
- The experimental force iterators use two tasks per block. The host and CUDA code
  both select `kForceBlockThreads`, independently of the density block size.
- `transSysParaToDevice` in `device_context.cu` uploads `kDevSysPara`.
- `knComputeDensitySMS/SMS64`, `knComputeForceSMS/SMS64` remain **broken** (`cell_id` uninitialized,
  staging calls commented out) and marked with `WARNING` comments; do not launch them.
- `pcisph_kernels.cu` consists of empty stubs; `predictionCorrectionStep*` hardcodes
  `max_predicted_density = 1000.0f`.

### `src/grid/sph_arrangement.cu` — sorting / task generation
- `arrangeHybridFrame()` uses a cropped `SearchGrid` by default. The first sort uses the
  current particle bounds. Ordinary frames use the last occupied range plus two coarse cells
  of padding and reduce the next bounds in the coarse and task kernels. If a nonempty cell
  touches an interior edge, the original input buffer is swapped back and the frame rebuilt
  from current bounds. This prevents a clamped provisional sort from reaching physics.
  See [the performance and test notes](../comparison/rtnn/ADAPTIVE_GRID.md).
  - `sortCurrentGrid()` uses `__match_any_sync` warp-aggregated micro-cell atomics, packed
    64-bit `uint2` `d_sort_pairs_`, in-place `cub::DeviceScan::ExclusiveSum` on `d_cell_offset_M`
    (eliminating the 40.3 MB `d_cell_nump_M` buffer), and `.cs` cache-streaming loads/stores in
    `CountingSort_Result_M` (keeping sorted `position_d` L2-resident and dropping 15.8 MB scattered
    `hash_new` writes). After scatter, `d_index_` and `d_index_alt_` reuse disjoint
    halves of the same `d_sort_pairs_` allocation. Free only the owning pointer.
  - `knBuildCoarseCellsAndBlockReqs` fuses coarse-cell offset/count generation, 6-neighbor task
    estimation, and resetting `d_middle_value_` / `d_num_sms_cells_`, returning early on empty
    coarse cells.
  - `knArrangeSmsTasks` fuses single-pass warp-scanned TRA compaction (replacing the 4-kernel
    `CountingSortCUDA_Two9_M` pass), active SMS cell compaction (`d_active_sms_cells_`), binary
    search on `d_cell_offset_M` for micro-cell bounds, and clamping
    `sms_particle_count = min(particle_count, task_count * 32)`. Note on `(nump_self + 27) >> 5`:
    when a sparse hybrid cell (`33–36` particles, 7-cell neighborhood `< 60`) receives `1` SMS
    task (`32` particles), particles at `offset >= 32` are routed to TRA compaction so TRA and SMS
    cleanly partition the cell without overlap or stale density.
  - `judgeTask` (1 thread per pair, preserving historical `isSame` classification and odd-tail
    padding) and grid-stride `knBuildHilbertSmsIndices` (`4x4x4` 3D Hilbert curve `kHilbert64` over
    `d_active_sms_cells_`) execute while the combined `cudaMemcpyAsync` + `counts_ready_event_` wakes
    the host.
  - On sm_80+ the Hilbert builder can refine two full, globally aligned tasks in one
    cell with a stable median split. Eight ballots per half locate the pivot on the
    longest axis using integer bins. Ties keep their original Hilbert order. A split
    must reduce the sum of the six box side lengths. Odd leading tasks and partial
    tails are untouched, so the original `judgeTask` colors remain valid.
- Legacy non-hybrid buffers (`d_hash_`, `d_p_offset_`, `d_p_offset_p`, `d_hash_p`) are
  allocated lazily via `ensureLegacyBuffersAllocated()` only if legacy methods are called, and
  `resetNumParticle()` reallocates every capacity-dependent buffer cleanly.

### `src/particle/` & `src/simulation/` — buffers & scene loading
- `ParticleBufferList` default-initializes all 19 raw pointers to `nullptr`; `ParticleBufferObject::free()`
  guards and nulls every pointer.
- Headless builds (`GSPH_HEADLESS=1`) skip allocating unused `final_position` and `color` device
  buffers (saving 78.9 MB VRAM on 3.94M particles); GUI `allocateSubBuffer()` shares a single
  `color` buffer across double-buffered scatter buffers (saving 15.8 MB VRAM).
- `FluidLattice` samples each axis with repeated FP32 addition. `initializeFluidBlockKernel`
  uses those coordinates to fill the particle buffers in the original nested-loop order.
  The inactive position buffer provides temporary coordinate storage. Only the GUI fallback
  allocates `host_buff_` on the live path, and stages the first frame even when paused.
- `main.cpp` and `HybridSystem` support `--scene <path>` / `-s <path>` alongside `--benchmark N` /
  `--headless N`. `readSceneFromJsonFile()` reads optional JSON physics overrides (`kernel`, `time_step`,
  `rest_density`, `gas_constant`, `viscosity`, `wall_damping`) and `initializeSPHParameters()` derives domain bounds
  (`xx`, `yy`, `zz`) from `fluid_block` extents when omitted (`assets/scene_default1.json`).

### `src/render/` — optional GUI
- GUI-only subtree excluded when `GSPH_HEADLESS=ON`.
- `shutdownGraphics()` unregisters CUDA-GL resources and deletes GL VBOs (`glDeleteBuffers`), and
  `PNGTexture::~PNGTexture()` deletes its GL texture handle (`glDeleteTextures`). FreeGLUT returns
  cleanly from `glutMainLoop()` on window close (`GLUT_ACTION_GLUTMAINLOOP_RETURNS`).
- `screenshot.cpp` sets `GL_PACK_ALIGNMENT = 1` and writes 4-byte-padded BMP rows so arbitrary
  window widths never corrupt captures.

## 3. Historical Issues Found and Fixed

### Initial pass (2026-08-27, commit `efb8c0a`; line numbers reference `e6afc64`)

| # | Location | Issue | Fix |
|---|----------|-------|-----|
| A1 | `cuda_call_check.h:22,34` | `exit(0)` before `std::cerr` — CUDA errors exited silently with code 0 | print first, then `exit(EXIT_FAILURE)` |
| A2 | `particle_buffer.h:127` | deleted `operator=(const ParticleBufferList&)` instead of `ParticleBufferObject` | delete `operator=(const ParticleBufferObject&)` |
| A3 | `sph_hybrid_system.h:37` | `Scene::x/y/z` uninitialized when JSON lacks `xx/yy/zz` | default-initialize and auto-derive bounds from `fluid_block` |
| A4 | `sph_hybrid_system.cpp:142` | `3 / 4` integer division → `self_lplc_color` always 0 (unused field) | kept for behavior, documented in comment |
| A5 | `sph_hybrid_system.cpp` dtor | `arrangement_` never deleted — leaked all grid buffers | `delete arrangement_` |
| A6 | `sph_hybrid_system.cpp:245` | lazy tick-event creation leaked stream + 2 events on re-entry | `createPersistentCudaResources` made idempotent |
| A7 | `sph_arrangement.cu:363` | thread-0 `*mid_val = -1` raced the transition write | reset before transition write; in-kernel race removed |
| A8 | `device_context.cu:19` | host `printf` read host stub of `__constant__` symbol | removed |
| A9 | `integration_kernels.cu:292-302` | limiters scaled over-limit vectors by `1/sqrt(limit)` (`efb8c0a` changed to `sqrt(limit / speed)`) | **2026-12-20 update (`c6c0afb`):** restored `1.0f / sqrtf(limit)` to match reference commit `e8e65e62` wall-impact damping (`sqrt(limit / speed)` caused violent wall-rebound spray against the stiff `2e7` wall spring) |
| A10 | `main.cpp` + `screenshot.cpp` | screenshot read back buffer after `glutSwapBuffers` and missed `screenshot/` dir | capture before swap; create directory on demand |
| A11 | `main.cpp:130` vs `:279` | near plane `10.0` in `init()` vs `0.001` in `reshape()` | unified to `0.1` |
| A12 | `gl_texture.h` | uninitialized members; default copy double-freed `data_` | member init, `default:` case, copy ops deleted |
| A13 | `main.cpp:124` | `glewInit()` return unchecked | check `GLEW_OK`, abort with message |

### System audit & reference parity pass (2026-12-20, commit `c6c0afb`)

- Clamped `ParticlePos2CellPos*` / `ParticlePos2CellIdx*` coordinates into `[0, grid_limit - 1]`,
  eliminating negative-float-to-`ushort` UB and OOB `d_cell_offset_M[-1]` histogram writes.
- Default-initialized all `ParticleBufferList` pointers to `nullptr`, removed dead
  `device_buff_data_` and unused `sms_stream`, replaced `static int frame_index` in `tick()` with
  member `frame_index_`, and completed `Arrangement::resetNumParticle()` reallocation.
- Restored missing `return 0;` in legacy `SimDenSharedData128`/`SimForSharedData128::read32Data`
  and removed global `--diag_suppress=implicit_return_from_non_void_function` from `CMakeLists.txt`.
- Converted unintended FP64 literals (`0.5`, `0.01`) and legacy `__umul24` indexing in
  `knIntegrateVelocityE` to pure FP32 (`0.5f`, `0.01f`) + 32-bit integer addressing, and restored
  `e8e65e62`'s `1.0f / sqrtf(limit)` velocity/acceleration damping.
- Added `src/core/runtime_path.h` project-root asset lookup, `--scene` CLI support, optional JSON
  physics parameter overrides, GL VBO/texture deletion on exit, and 4-byte-aligned BMP row output.

## 4. Remaining Landmines (dead code only)

- The four broken legacy kernels (`knComputeDensitySMS/SMS64`, `knComputeForceSMS/SMS64`) remain
  present in `src/solver/` with `WARNING` comments; do not call them without restoring `cell_id`
  and shared-memory staging initialization.
- `ParticleBufferList` still declares 13 pointer fields (`nullptr` by default) for dead
  PCI-SPH/multiphase paths; reviving those paths requires allocating those buffers first.
- `pcisph_factor.cpp`, `sph_marching_cube.cpp`, and `src/cuda_prescan/scan.cu` remain unused at
  runtime and retain their original research-prototype limitations (see `known_issues.md`).
