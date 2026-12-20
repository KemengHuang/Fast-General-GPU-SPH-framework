# Known Issues & Future Work

Tracked from the 2026-08-27 analysis pass (`efb8c0a`) and updated after the 2026-12-20 system
audit, `arrangeHybridFrame()` overhaul, and reference parity pass (`c6c0afb`).

## Resolved in `c6c0afb` (2026-12-20)

- **Grid coordinate clamping & negative-float-to-`ushort` UB (`src/core/sph_utils.cuh`):**
  `ParticlePos2CellPos*` and `ParticlePos2CellIdx*` now clamp scaled coordinates into
  `[0, grid_limit - 1]`, preventing out-of-bounds `d_cell_offset_M[-1]` `atomicAdd` corruption if a
  particle transiently overshoots a boundary wall.
- **`ParticleBufferList` raw pointers & `Arrangement::resetNumParticle`:** all 19 pointers in
  `ParticleBufferList` now default-initialize to `nullptr`; `resetNumParticle()` reallocates all
  capacity-dependent buffers (`d_sort_pairs_`, `d_index_`, `d_index_alt_`, and any lazily allocated
  legacy buffers) consistently.
- **Compiler return-value diagnostic restored (`CMakeLists.txt`, `src/solver/kernel_common.cuh`):**
  added explicit fallback `return 0;` to `SimDenSharedData128::read32Data` and
  `SimForSharedData128::read32Data` and removed global
  `--diag_suppress=implicit_return_from_non_void_function`.
- **Sparse hybrid cell TRA/SMS split (`src/grid/sph_arrangement.cu`):** when
  `knCalculateBlockRequirementHybridMode` assigns `1` SMS task (`32` particles) to a sparse cell
  with `33–36` particles (`(nump_self + 27) >> 5` when the 7-cell neighborhood has `< 60`
  particles), `knArrangeSmsTasks` routes tail particles (`offset >= 32`) into TRA compaction and
  clamps `sms_particle_count = min(particle_count, task_count * 32)`, ensuring clean,
  non-overlapping TRA/SMS coverage.
- **Memory footprint & `arrangeHybridFrame()` redundancy:** eliminated `CountingSortCUDA_Two9_M`
  (4 kernels/frame), eliminated `d_cell_nump_M` (40.3 MB VRAM via in-place CUB `ExclusiveSum`),
  lazily deferred unused legacy `Arrangement` buffers (>51 MB VRAM), omitted headless
  `final_position`/`color` allocations (78.9 MB VRAM), shared a single GUI `color` buffer (15.8 MB
  VRAM), and switched `host_buff_` to pageable initialization memory freed immediately after upload
  (173.5 MB pinned host RAM).
- **Integration FP64 promotion & reference `e8e65e62` physics parity (`src/solver/integration_kernels.cu`):**
  replaced double-precision `0.5`/`0.01` literals and `__umul24` in `knIntegrateVelocityE` with
  pure FP32 arithmetic, and restored `1.0f / sqrtf(limit)` velocity/acceleration damping so
  multi-frame (`6f`, `50f`, `200f`, `500f`) simulations match reference commit `e8e65e62`.
- **Runtime asset path resolution, CLI scene selection, and GL cleanup:** added
  `src/core/runtime_path.h` (prioritizing `<project-root>/assets/` during development), added
  `--scene <path>` / `-s <path>` and optional JSON physics overrides, freed GL VBOs/textures on
  shutdown, guarded `height == 0` in `reshape_func`, and fixed BMP `GL_PACK_ALIGNMENT` + 4-byte row
  padding in `screenshot.cpp`.

## Follow-up fixes

- The shared reference uses a bounded row cursor, including when every clipped Z slice
  is empty. Paired tasks synchronize across the block and independent tasks within a warp.
- The pair-once and cooperative force experiments use 64-thread force launches. Pair-once
  skips neighbors across the full physical cell, including a possible TRA tail.
- `BlockTask::p_offset` is now 32-bit. The 32-byte descriptor is fully copied for the
  odd tail. The 16-bit `isSame` field also removes the previously uninitialized padding
  byte in host diagnostic copies. Storage includes `ceil(capacity/32) + numc` entries
  plus block and pair padding.
- Invalid mass, density, spacing, lattice progress, and grid or particle index overflow
  are checked before particle allocation. The CPU density reference and small GPU cases
  live in `tests/hybrid_regression.py`.

## Remaining issues in inactive research paths

1. **Broken legacy SMS kernels remain present in `src/solver/`.** `knComputeDensitySMS/SMS64`
   (`src/solver/density_kernels.cu`) and `knComputeForceSMS/SMS64` (`src/solver/force_kernels.cu`)
   have `cell_id` uninitialized and staging calls commented out — launching them is undefined
   behavior. They are never called on the live path and are marked with `WARNING` comments.
2. **Unallocated `ParticleBufferList` PCI-SPH/multiphase pointers** (`src/particle/particle_buffer.h`):
   `predicted_pos`, `correction_pressure_force`, `pressure`, `predicted_density`, `densityError`,
   `correction_pressure`, `phase`, `vlfrt`, `mixV`, `Vm`, `mixP`, `mixM`, and `Mixden` are
   initialized to `nullptr` and never allocated. Reviving dead PCI-SPH or multiphase paths requires
   allocating them first.
3. **Dead `action1` particle insertion path** (`src/simulation/sph_hybrid_system.cpp`) still
   references `sys_para_.spacing_fluid`, which remains zero in the active configuration, and
   has no matching VBO resize. The keyboard toggle never invokes this path.
4. **PCI-SPH factor** (`src/simulation/pcisph_factor.cpp`) reads uninitialized device memory,
   performs per-call host/device allocations + synchronous full-array D2H, and calls `exit(0)` on a
   zero divisor. Dead code; implement properly or remove before calling.
5. **Marching cubes** (`src/simulation/sph_marching_cube.cpp`) is `O(nump * 9^3)` on CPU per call,
   leaks `density` on early return, has a grid-stride mismatch (`iso_radius/4` for sampling vs
   `kernel/4` for polygonization), and checks `vindex > w*h*d` instead of `>=`.
6. **`gpu_model.cu` hard-coded block counts** (`literal 5, 5, 7, 7`) must match the statistics JSON
   files; `recommended_times` entries outside those indices are unused.
7. **`scan.cu` legacy global state**: float/int scan variants in `src/cuda_prescan/scan.cu` share
   `g_numEltsAllocated` (mixing both asserts); the entire `cuda_prescan` module is unused on the
   live path because persistent CUB replaced it.

## Performance ideas (evaluated, deferred)

- **Active micro-cell windowing**: the 40.3 MB `cudaMemsetAsync` + 10.08M-int in-place CUB
  `ExclusiveSum` in `sortParticlesMicroGrid()` already runs in `<0.25 ms` on RTX 5090; restricting
  it to the occupied bounding box could shave a fraction of `arrangeHybridFrame()` (`~0.66 ms`
  total) at added min/max reduction complexity.
- **`float3` → `float4`** for `velocity`/`acceleration`/`final_position` would align 12-byte
  vectors to 16-byte loads/stores at `+4 B/particle` in `integration_kernels.cu` and scatter, with
  modest whole-frame impact because integration + scatter together are `<5%` of frame time.
- **Device-side grid sizing via fixed grid-stride loops**: `HYBRID_DEVICE_GRID_SIZING 1` currently
  over-provisions grids (~2% slower due to null-block scheduling), whereas `0` overlaps the single
  8-byte pinned `cudaMemcpyAsync` with `judgeTask` and `knBuildHilbertSmsIndices`.

## Cleanup debt (deliberately retained for historical archive)

- ~35–40% of the source tree consists of historical research paths: empty stubs in
  `pcisph_kernels.cu`, unused force/integration variants, legacy `Arrangement` sort routines,
  legacy shared-data iterators in `kernel_common.cuh`, `src/cuda_prescan/`, `initializeScene2`,
  `addParticle2`, `action1`, `sph_marching_cube.cpp`, and uncompiled GLSL shaders
  (`shaders/particle.vs`, `shaders/particle.fs`).
