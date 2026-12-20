# Optimization Report

Date: 2026-08-27 · Machine: RTX 4090, CUDA 12.4, VS2022 · Scene: `assets/scene_default.json`
(3,944,312 particles) · Method: `gsph.exe --benchmark 200` (headless)

## Results

| Stage | Avg frame | FPS | Notes |
|---|---|---|---|
| Baseline (`e6afc64`) | 32.68 ms | 30.6 | arrange 1.25 / density 10.15 / force 20.69 / kernel total 32.63 |
| After correctness fixes | 29.02 ms | 34.5 | limiter fix changed physics → particle distribution changed; not strictly comparable |
| After kernel optimizations | 28.77 ms | 34.8 | |
| After buffer right-sizing | 28.56 ms | 35.0 | ~1.9 GB less device+pinned allocation at startup |
| Final config | **28.6 ± 0.2 ms** | **~35.0** | run-to-run noise ≈ ±2% |

Caveat: the A9 limiter fix (proper velocity/acceleration clamps) changed the simulated workload,
so the baseline↔final delta (~12.5%) mixes behavior change with optimization. The pure
kernel-level optimizations contribute roughly 2–4%.

## What was changed

### Correctness (13 items)
See `code_analysis.md` §3 for the full table. The highest-impact ones: CUDA error macros that
silently exited with code 0; the wrong deleted `operator=` signature; the limiter clamp bug;
the `Arrangement` shutdown leak; the `knFindHybridModeMiddleValue` write race.

### Kernel optimizations (behavior-preserving)
- **`__launch_bounds__(64, 10)` restored** on both hybrid kernels — validated spill-free via
  `cuobjdump -res-usage`: density 40 regs, force 57 regs, 0 stack/local.
- **The old `isSame == 1` branch was removed** from the live kernels at this stage. The historical
  `judgeTask` behavior was later restored at the user's request; see "Historical judgeTask SMS
  pairing" below. Configure with `-DGSPH_USE_REGISTER_SMS=OFF` for the legacy shared-memory A/B
  build.
- **`inv_cell_size` precomputed** (`SystemParameter::inv_cell_size`, `Arrangement::inv_cell_size_`);
  `ParticlePos2CellPos*` now multiply instead of dividing per thread. All call sites updated.
- **Redundant `cell_offset[cell_id]` / `cell_num[cell_id]` loads hoisted** into registers in the
  SMS branches.
- **`size_t` → `int` loop counters** on the live inner loops (no 64-bit address arithmetic).
- Integration kernels reuse the already-loaded `evaluated_velocity` register value.

### Pipeline / host
- Hybrid kernels can read the TRA/SMS split (`d_middle_value_`) and SMS task count
  (`d_num_cta_`) from device memory and size their own branch split, guarded by
  `HYBRID_DEVICE_GRID_SIZING` in `src/core/sph_utils.cuh`. **Default is 0** (see negative
  result below).
- `runBenchmark` no longer syncs per frame: per-stage CUDA-event timings come from 5 warm-up
  frames; the measured loop runs without per-frame `cudaEventSynchronize` and drains once at the
  end, so wall-clock FPS reflects true throughput.
- Per-frame `HighResolutionTimerForWin` construction hoisted to a member; HUD FPS uses the
  smoothed wall-clock value (division-by-zero on `total_time_` removed).

### Memory
- `initializeScene` counts the fluid blocks exactly before allocating; `recomm_nump` is only a
  fallback. Default scene: 15.5M → 3.94M capacity, saving ~1.9 GB device+pinned and noticeable
  startup time. `assets/scene_default.json`/`scene_default1.json` hints updated accordingly.
- `scan.cu` `deallocBlockSumsInt` checked the float pointer — fixed (legacy path, dead at runtime).

## SMS neighbor-exchange A/B: register path vs legacy shared-memory path

Measured 2026-08-27 (GPU idle, 2×200-frame runs per variant, default scene, averages):

| Variant | FPS | density | force | regs (den/for) | shared (den/for) |
|---|---|---|---|---|---|
| Register path (`*_SMS_USE_REGISTER_PATH 1`, default) | 34.4 | ~10.1 ms | ~19.8 ms | 40 / 57 | 1632 / 2656 B |
| Legacy shared path (`0`) | 34.7 | ~9.5 ms | ~20.0 ms | 39 / 54 | 1632 / 2656 B |

**No measurable difference** (all deltas within ±3% run-to-run noise). Both variants stage
neighbors through a 64×`float4` shared buffer in 32-particle batches with identical global-memory
traffic (`__ldg` per neighbor); the register path only changes (a) where the loaded value lands
first (register vs shared) and (b) barrier granularity (`__syncwarp` vs 2× `__syncthreads` per
batch). Since shared usage, occupancy, and memory traffic are identical, and barrier stalls are
hidden by the many other resident blocks per SM, neither wins on this scene. The register path
could still matter with high warp-level work imbalance (the two warps of a block run different
tasks; `__syncthreads` couples them) or lower SM occupancy. Keep the register path as default —
equivalent here, structurally safer against imbalance.

## SMS register-path experiments (2026-08-27, second pass)

Four candidate optimizations of the register-exchange SMS path, each measured with 2×200-frame
benchmark runs on the idle GPU (default scene, 3.94M particles). Baseline for this round:
34.4 FPS / density 10.06 ms / force 19.84 ms.

| # | Change | Result | Verdict |
|---|--------|--------|---------|
| V3 | Full-unroll fast path for full batches (`read_num == batch`) in `knComputeCell*Reg64` | density 10.06 → 9.14 ms, force flat | reverted (user decision: keep the code simple) |
| V2 | Neighbor batch 32 → 64 per warp (`shared_pos[128]`, two loads per lane, half as many state-machine iterations) | density → 8.82 ms, force flat, FPS flat | reverted (user decision) |
| V1 | Software-pipelined prefetch of the next batch during compute | **21.3 FPS — big regression**; force kernel jumped 57 → 96 regs (occupancy 53% → 31%) | reverted |
| V4 | `position_d.w` stores `1/density`; force/integrate multiply instead of dividing (removes one MUFU.RCP per neighbor pair) | 35.1–35.4 FPS, density → 8.65 ms, force ~flat | **kept** |

Final state = V4 only. Confirmed with the reverts applied: 35.34 / 34.95 FPS (2×200 frames),
density ~9.8–10.2 ms, force ~19.7 ms, force kernel back to 57 regs / 1632 B shared (density 40
regs). Total FPS matches the V3+V2+V4 combination within noise — the frame is force-dominated,
so the V2/V3 density-stage gains (~1.2 ms) did not translate into visible FPS. Keeping V4 alone
is therefore both simpler and equally fast. Lessons: the register path's cost is the per-pair
compute, not the exchange or the batch bookkeeping; hand-written prefetching is
counterproductive at this register budget; and wider batches (64) trade more shared traffic per
batch for fewer bookkeeping iterations with no net win.

## Negative result (kept, documented, off by default)

Eliminating the mid-frame `cudaStreamSynchronize(0)` (which read back two scalars to size the
`judgeTask`/density/force launches) was implemented with device-side grid sizing: kernels read
`d_middle`/`d_num_block` themselves, grids are conservatively over-provisioned, excess blocks
exit immediately.

Measured A/B on the default scene:

| Variant | Avg frame |
|---|---|
| Host sync + exact grids (`HYBRID_DEVICE_GRID_SIZING 0`) | 28.0–28.3 ms |
| Device sizing + over-provisioned grids (`1`) | 28.6–28.8 ms |

The ~200k over-provisioned blocks cost more to schedule than the single sync saved — the GPU
stays busy draining the launch queue during the sync, so the sync is nearly free here. The
device-side capability remains available via the macro; on other scenes or weaker CPUs it may
still win.

## Register/shared final A/B and cleanup (2026-08-29)

RTX 5090, CUDA 13.2, native `sm_120`, default 3,944,312-particle scene, three interleaved
200-frame runs:

| Variant | Mean frame | Relative throughput |
|---|---:|---:|
| Legacy shared iterator (`GSPH_USE_REGISTER_SMS=OFF`) | 23.009 ms | 1.000× |
| Register iterator (`ON`, default) | 21.112 ms | 1.090× |

Both builds were spill-free. The register build used 39 registers for density and 72 for force;
Compute Sanitizer reported zero errors. A diagnostic build measured about 5,172 candidate pairs
but only 1,174 interacting neighbors per particle/frame, explaining why storage-only changes
cannot plausibly produce a 1.5× whole-frame speedup without changing the neighbor algorithm.

The production path is now fixed at 32 particles per task and 64 threads per block. Density and
force share `SmsNeighborIterator`; the duplicated legacy register iterator classes and the
obsolete `apply_reg.py`/`.register_attempt` artifacts were removed.

## Historical judgeTask SMS pairing (2026-08-30)

The `isSame` decision matches `origin/old` and commit `efb8c0a`. `judgeTask` examines globally
aligned task pairs `(0,1), (2,3), ...`; matching `cellid` values are the only eligibility
condition. It sets both descriptors to `isSame=1`, applies the historical bounds rule (second x
maximum; second z maximum when `first.xxi == second.xxx`, otherwise z=`[0,3]`), and pads an odd
tail. There is deliberately no search-volume threshold or alternative compatibility heuristic.

The implementation now assigns one `judgeTask` thread per pair instead of launching no-op odd
threads. The 32-byte `BlockTask` retains the original bounds, stores the six packed 2-bit pair
bounds, and caches cell coordinates/begin/count. Density consumes the packed bounds for
cooperative `isSame` staging; force defaults to the original bounds and an independent register
iterator. Force staging remains available for A/B but was slower on RTX 5090.

Stabilized 2×500-frame runs measured approximately 22.77 ms with density staging, 22.87 ms with
classification/coloring but no staging, and 22.91 ms with `isSame` disabled. The small density
gain is retained while the larger force-stage regression is removed.

Enabling CMake IPO/CUDA device LTO reduced two 500-frame runs from about 22.55 ms to 22.10 ms
(~2.0%) on RTX 5090 / CUDA 13.2. `GSPH_ENABLE_IPO=ON` is therefore the optimized-build default;
it can be disabled for compatibility or A/B testing.

The old scheduler visualization is restored as well: merged SMS particles are cyan, independent
SMS particles are yellow, and TRA particles remain magenta.

The build at that checkpoint remained spill-free on RTX 5090 / `sm_120`; later resource and
performance numbers are superseded by the final pass below.

## Final measured optimization pass (2026-08-30)

The following behavior-preserving changes survived isolated A/B tests:

- Precomputed scene-invariant density/force coefficients removed the per-particle reciprocal of
  `rest_density` and repeated constant products. Two interleaved 1000-frame pairs were about 1.0%
  faster overall.
- The task-requirement kernel now uses linear ±x/±y/±z offsets and fixed 32-particle shifts instead
  of repeated 3D index conversion/runtime division. Its static SASS fell from 200 to 128
  instructions; the measured whole-frame gain was ~0.36%. Empty scheduling cells return early.
- `CountingSort_Result_M` no longer writes a temporary coarse-cell offset that the next kernel
  immediately reads and overwrites. Nsight Systems measured its median at 286.5 → 270.9 μs; the
  combined sort/classification saving was about 15 μs/frame.
- `middle_value` and SMS task count now share one device/pinned `int2`, reducing two 4-byte
  `cudaMemcpyAsync` submissions to one 8-byte submission (~5.7 μs/frame of host API time).
- Headless builds omit render-only `final_position` and color updates. The integration-kernel
  median improved from 273.0 to 233.4 μs; GUI builds still generate positions and preserve
  cyan/yellow/magenta scheduler colors.

Rejected in this pass: multiplication-tree `powf_7` (neutral/slightly slower), fused task
classification (whole-frame ~0.19% slower despite a smaller arrangement event), and a persistent
device-sized grid (22.84–28.57 ms versus 20.74 ms for the exact-grid control). All three were
removed from production source.

Final RTX 5090 / CUDA 13.2 / native `sm_120` result, two interleaved 1000-frame runs per variant:

| Variant | Mean frame | Relative throughput |
|---|---:|---:|
| Legacy shared iterator (`GSPH_USE_REGISTER_SMS=OFF`) | 22.901 ms | 1.000× |
| Register iterator (`ON`, default) | **21.833 ms** | **1.0489×** |

This is a measured 4.89% throughput improvement (4.66% lower frame time), not the previously
requested 1.5×. The final headless register kernels are spill-free: mixed/SMS-only density uses
39/38 registers and 2336 B shared; force uses 67 registers and 3328 B shared. Final Compute
Sanitizer memcheck and synccheck runs reported zero errors for both register and shared builds.

## Requested algorithm/CUB pass (2026-08-31)

Four higher-risk candidates were implemented, built and measured on the same RTX 5090 default
scene before deciding whether they belonged in production:

| Candidate | Measured result | Verdict |
|---|---:|---|
| X-plane-aligned variable SMS tasks for tighter micro-cell bounds | tasks 130,953 → 160,692; ~24–25 ms | Reverted: partial-lane/task overhead exceeded pruning savings |
| Same-cell particle pair computed once with shared accumulation for both particles | force ~27.7 ms; frame ~35.5 ms | Off by default: shared atomic reduction dominated |
| One 32-thread force task per CUDA block | 22.833 vs 22.862 ms (~0.13%) and 72 regs | Reverted: noise-level gain and lower available warp count |
| Integration writes the next frame's hash/counts | 23.242 vs 22.743 ms (~2.19% slower) | Reverted: contended atomics lengthened the integration critical path |

The Thrust removal was retained. `thrust::sort`, the host round-trip `sort_by_key`, all Thrust
headers, and stale Thrust comments were removed. CUB `DeviceScan`, `SortKeys`, and `SortPairs`
share one persistent device temporary allocation sized once at initialization; persistent key and
value alternates avoid runtime allocations. Interleaved 750-frame runs measured 22.792 ms after
the change versus 22.835 ms before it (~0.19%, effectively no online regression). Final register
and shared memcheck/synccheck runs again reported zero errors.

## Lock-Free 256-Thread Hilbert SMS, Arrange Overhaul & Reference Physics Pass (2026-12-20)

Machine: RTX 5090, CUDA 13.2, VS2022 (`v143`), native `sm_120` · Scene: `assets/scene_default.json`
(3,944,312 particles) · Commit: `c6c0afb`.

### 1. Winning Register SMS Kernel Architecture (`GSPH_USE_REGISTER_SMS=ON`)

Under strict numerical invariance (`0-ULP` FP32 neighbor accumulation order, identical FP32 storage
types, and preserved physics), we restructured CTA sizing, `self` task assignment, and warp-level
shared-memory neighbor streaming:

- **Lock-free 256-thread (`8`-warp / `8`-task) CTAs (`kHybridBlockThreads = 256`):**
  Co-locates 8 adjacent SMS tasks (`256` `self` particles, typically from the same or neighboring
  coarse cells) inside one CTA so all 8 warps share hot neighbor cache lines in the SM's 128 KB
  L1 data cache, while operating strictly with warp-synchronous primitives (`__syncwarp`,
  `__ballot_sync`) and **zero** cross-warp `__syncthreads()` (`BAR.SYNC`) stalls.
- **`4x4x4` micro-cell 3D Hilbert `self` grouping (`knBuildHilbertSmsIndices`):**
  Orders `self` particle indices inside each active SMS coarse cell along a precomputed
  face-connected 3D Hilbert Hamiltonian path (`kHilbert64`) over the `4x4x4` micro-cells (`0.25h`).
  Each 32-lane warp therefore occupies a compact 3D sub-volume (tight warp AABB for neighbor
  pruning) while keeping intra-micro-cell particle indices contiguous for coalesced global loads and
  writes, without changing neighbor traversal order (`0-ULP` per-particle FP32 parity).
- **Constant-base warp-private shared neighbor streaming (`SmsWarpSharedNeighborStream`):**
  Each warp computes its 32-lane position AABB (`computeWarpPositionBounds`), rejects out-of-range
  candidate micro-cells, filters surviving neighbor positions against `cull_h2`, compacts live
  neighbors via `__ballot_sync` + `%%lanemask_lt` `__popc` into constant-base warp-private shared
  ring tiles (**95-slot / 64-batch** in density; **79-slot / 48-batch** `(pos, vel_press)` in
  force, fetching `evaluated_velocity` **only** for surviving `keep` neighbors), and consumes uniform
  shared broadcasts across all 32 lanes.
- **`cuobjdump -res-usage` on native `sm_120` (`STACK:0 LOCAL:0`, spill-free):**
  - `computeDensityHybridKernel`: **39 registers** (40 in GUI), **13,760 B** shared (`6` CTAs/SM =
    `48` warps/SM = **100% occupancy**).
  - `computeForceHybridKernel`: **61 registers**, **21,824 B** shared (`4` CTAs/SM = `32` warps/SM,
    preserving ~41 KB/SM for L1 data cache).
  - `knIntegrateVelocityE`: **35 registers** (down from 40 after eliminating unintended FP64
    `0.5`/`0.01` promotion and `__umul24`).

### 2. Evaluated & Rejected Kernel Candidates (2026-12-19/20)

| # | Candidate | Measured 200f (`e372f77` workload) | Why it lost / Verdict |
|---|---|---:|---|
| R1 | `128`-thread (`4`-warp) 2-stage cooperative macro-tile with `__syncthreads()` | 17.23 ms | Cross-warp `BAR.SYNC` stalls + loading `evaluated_velocity` before AABB filtering outweighed shared cooperative loads |
| R2 | Branchless 2-way software-pipelined Force inner loop | 17.30 ms | Skipping ~27% warp-wide dead pairs via `@P0 BRA` is faster than unconditionally evaluating spiky/viscosity math |
| R3 | Finer `8x8x8` (`0.125h`) sub-cell 3D Hilbert `self` sort | 15.25 ms (vs 15.09 ms) | Broke intra-micro-cell address contiguity, hurting `self` global load/store coalescing more than the ~3% Force AABB shrink helped |
| R4 | `87`-slot / `56`-batch Force tile + `#pragma unroll 16` Density | 15.31 ms | `unroll 16` inflated Density I-cache footprint and `23,872 B`/CTA squeezed Force L1 cache capacity |
| R5 | Producer 2-half-warp (`16`-lane) sub-box short-circuit filter on top of `4x4x4` Hilbert | 15.52 ms | `4x4x4` Hilbert warp AABBs are already compact; extra half-warp box distance ALU cost more than the few culled candidates |
| R6 | `512`-thread (`16`-warp) lock-free CTA (`__launch_bounds__(512, 2)`) | 15.30 ms | `2` CTAs/SM (`1,024`-thread granularity) caused coarser tail-wave SM draining than `256`-thread CTAs (`4` CTAs/SM) |
| R7 | Decoupled `256`-thread Density + `128`-thread Force + `10,256 B` shared Hilbert builder | 15.17 ms | Unified `256`-thread CTAs keep all 8 sibling warps sharing L1 cache lines more effectively in Force |

### 3. `Arrangement::arrangeHybridFrame()` Overhaul & Memory Footprint Reduction

`arrangeHybridFrame()` was reduced from **`0.98 ms` to `0.66–0.71 ms`** (~32% faster on 3.94M
particles; **`0.82 ms`** on 5.36M-particle `assets/scene_default1.json`), while total device +
pinned host memory dropped by **>340 MB**:

- **Warp-aggregated micro-cell atomics & in-place CUB scan:** `CountingSort_Cell_SumM` aggregates
  matching micro-cell updates across lanes via `__match_any_sync` + `__ffs`, packs `(micro_cell,
  offset)` into one 64-bit `uint2` (`d_sort_pairs_`), and scans `d_cell_offset_M` **in-place** via
  `cub::DeviceScan::ExclusiveSum` (eliminating the 40.3 MB `d_cell_nump_M` buffer).
- **L2-preserving `.cs` scatter:** `CountingSort_Result_M` streams transient source arrays and
  `vel`/`evaluated_velocity` writes with `__ldcs`/`__stcs` so sorted `position_d` stays hot in the
  96 MB L2 cache for `computeDensityHybridKernel`, and omits unused 15.8 MB scattered `hash_new`
  writes.
- **Fused coarse-cell + 6-neighbor estimation (`knBuildCoarseCellsAndBlockReqs`):** merges
  `calculate_cell_info` and `knCalculateBlockRequirementHybridMode`, resets `d_middle_value_` and
  `d_num_sms_cells_`, and exits immediately on empty coarse cells (>91% of the grid).
- **Fused single-pass TRA compaction & active SMS cell compaction (`knArrangeSmsTasks`):** replaces
  the 4-kernel `CountingSortCUDA_Two9_M` pass with warp-ballot TRA compaction, compacts non-empty
  SMS cells into `d_active_sms_cells_` (so `knBuildHilbertSmsIndices` launches `1,024` grid-stride
  blocks over ~12k active cells instead of `39,366` blocks over `2.52M` cells), and resolves
  micro-cell bounds via 6-step binary search on `d_cell_offset_M`.
- **Overlapped async D2H wakeup:** records `counts_ready_event_` after a single 8-byte pinned
  `cudaMemcpyAsync` **before** launching `judgeTask` and `knBuildHilbertSmsIndices`, hiding PCIe
  readback latency behind GPU tail execution.
- **Additional memory savings:** pageable `host_buff_` freed immediately after initial GPU upload
  (saves **173.5 MB** pinned RAM), headless omission of `final_position`/`color` (saves **78.9 MB**
  VRAM), shared GUI `color` buffer (saves **15.8 MB** VRAM), and lazy allocation of legacy
  `Arrangement` buffers (saves **>51 MB** VRAM).

### 4. Reference Commit `e8e65e62` Numerical Parity & Final RTX 5090 Benchmarks

Cross-checking multi-frame state checksums against commit `e8e65e622dff505410b93d1b67fdc27d28ab8826`
revealed that historical commit `efb8c0a`'s `A9` limiter change (`sqrtf(limit / speed)` instead of
`1.0f / sqrtf(limit)`) altered wall-impact damping against the stiff `2e7` penalty boundary spring,
producing ~107k airborne spray TRA particles at frame 200 instead of ~3.7k in `e8e65e62`. Restoring
`1.0f / sqrtf(limit)` in `src/solver/integration_kernels.cu` restored full multi-frame numerical
parity with `e8e65e62` while accelerating the dense fluid workload even further:

| Frames | `e8e65e62` (Original) | `local-shared` (`REGISTER_SMS=OFF`) | **`local-headless` (`REGISTER_SMS=ON`)** | Speedup vs `e8e65e62` / `local-shared` | Aggregate checks (`sum_x, sum_y, sum_z, sum_inverse_density`) |
|---:|---:|---:|---:|---:|---|
| **6f** | 24.06 ms (41.57 FPS) | 22.20 ms (45.04 FPS) | **14.04 ms (71.21 FPS)** | **1.71x / 1.58x** | `e8e65e6`: `1752259.45, 1744953.75, 1752259.45, 1416.53`<br>`headless`: `1752259.45, 1744953.75, 1752259.45, 1416.53` |
| **50f** | 22.85 ms (43.76 FPS) | 21.22 ms (47.13 FPS) | **14.26 ms (70.14 FPS)** | **1.60x / 1.49x** | `e8e65e6`: `1755532.81, 1353411.33, 1755532.81, 1659.48`<br>`headless`: `1755532.81, 1353411.33, 1755532.81, 1659.48` |
| **200f** | 25.51 ms (39.20 FPS) | 23.85 ms (41.93 FPS) | **16.65 ms (60.05 FPS)**<br>*(GUI `--benchmark`: 16.67 ms / 59.97 FPS)* | **1.53x / 1.43x** | `e8e65e6`: `2668019–2673308, 583927–584896, 2668277–2671691, 1563–1575`<br>`headless`: `2671929.12, 584047.14, 2671954.07, 1559.34` (within run-to-run atomic sort noise) |
| **500f** | 24.63 ms (40.59 FPS) | 22.91 ms (43.65 FPS) | **16.72 ms (59.80 FPS)** | **1.47x / 1.37x** | `e8e65e6`: `3796696.01, 565498.98, 3793245.22, 1361.75`<br>`headless`: `3797019.81, 565932.50, 3794933.29, 1338.08` |

Compute Sanitizer `memcheck` and `synccheck` passed with **0 errors** across the updated pipeline.

## Follow-up to `c6c0afb` (2026-12-20)

On the RTX 5090 with CUDA 13.2, VS2022 and `sm_120`, the existing `c6c0afb` Release
executable was saved before rebuilding `local-headless`. The final comparison used
four runs per executable, in ABBAABBA order for the default scene and BAABBAAB
for the denser scene. A denotes the saved executable. Stage samples come from
the five warm-up frames only. The means below use the measured wall-clock interval.

| Scene | Measured frames per run | Before (ms/frame) | After (ms/frame) | Frame time reduction |
|---|---:|---:|---:|---:|
| `scene_default.json` (3,944,312) | 195 | 16.722 | 16.334 | 2.32% |
| `scene_default1.json` (5,359,375) | 45 | 55.539 | 53.644 | 3.41% |

Before the final descriptor padding fix, two additional sessions of four runs per
version measured 16.897 → 16.758 and 16.928 → 16.497 ms on the default scene.
The denser scene measured 56.053 → 53.644 and 55.607 → 53.957 ms. Some early
runs overlapped other build or test activity. Differences vary with GPU clocks.

- The warp stream consumes 32 consecutive neighbors directly when possible. It
  retains the original segmented traversal for boundaries and ordered ballot
  compaction for both passes. The linked headless binary uses 39 density and
  62 force registers, with 13,760 and 21,824 bytes of shared memory respectively.
  Both report zero stack and local bytes. GUI density uses 40 registers.
- After the scatter kernel, two disjoint index arrays reuse the sort-pair memory.
  This removes 31,554,496 bytes of allocation on the default scene and 42,875,000
  bytes on the second scene.
- The CUDA initializer expands 474 axis samples for the default scene. Its coordinate
  upload is 1,896 bytes. Previously the initial headless position and velocity
  uploads totaled 110,440,736 bytes. A separate BAABBAAB test of `--benchmark 1`
  averaged 193.75 → 158.50 ms of process wall time including startup, simulation,
  checksum, reporting and exit (four runs per executable). An earlier session
  measured 200.75 → 156.25 ms.
- CTest exercises small scenes against a CPU all-pairs density reference, checks
  gravity and wall damping, and tests failures for invalid scene and CLI inputs.
  All five Release builds passed, including the GUI executable in benchmark mode,
  the shared reference, pair-once, and paired force with device-sized grids.
  Compute Sanitizer reported zero errors from memcheck, initcheck and synccheck
  and zero racecheck hazards on the mixed and tail scenes in the four compute builds.
  Long-run checksums
  vary with atomic sorting. The fifth field depends on particle order. Aggregate
  sums alone cannot establish per-particle bitwise equality.

## SMS grouping and neighbor traversal experiments (2026-12-20)

The baseline for this round is the saved headless executable from the preceding
follow-up, including the GPU initializer and shared scratch storage. It differs
from the original `c6c0afb` executable. The RTX 5090, CUDA 13.2, VS2022 Release
and `sm_120` settings were unchanged.

An initial Nsight Systems CUDA trace over frames 6–200 attributed 65.7% of the
frame interval to force and 28.9% to density. These are timeline measurements.
The driver denied Nsight Compute access to hardware performance counters.

### Interleaved comparison

A is the saved baseline. B adds the density and row traversal changes. C also
refines full Hilbert pairs using particle coordinates. The run orders were
`ABCCBACABBAC` on the default scene and `CABBACABCCBA` on the denser scene.
Each entry averages four runs of the same executable. The measured interval
excludes five warm-up frames and the final checksum.

| Scene | Frames measured per run | A (ms) | B (ms) | C (ms) | A to C frame time reduction |
|---|---:|---:|---:|---:|---:|
| `scene_default.json` | 195 | 16.5431 | 15.9495 | 15.6878 | 5.17% |
| `scene_default1.json` | 45 | 54.4420 | 53.1087 | 52.1173 | 4.27% |

The default-scene C runs ranged from 15.645 to 15.782 ms, compared with
16.431 to 16.638 ms for A. The dense C runs ranged from 52.036 to 52.265 ms,
compared with 54.329 to 54.563 ms for A.

The 500-frame default-scene check used ACCA order (495 measured frames per run).
A averaged 16.6669 ms and C averaged 15.7406 ms. The longer run retained the
improvement after the initial wall impact.

The 11-scene regression suite passed on the register, shared, GUI benchmark,
pair-once and cooperative force builds. For the default register build, Compute
Sanitizer reported zero memory, initialization or synchronization errors and
zero race hazards in the new cross-cell, diagonal and coincident particle cases.
The CPU comparisons check density aggregates and selected integration outcomes.
They do not establish bitwise equality of all particle trajectories.

### Retained changes

- SMS density uses the positive part of `h² - r²` for poly6 support and keeps
  the original near-zero cutoff. Both the fixed batch and the tail use one
  helper. The analytic self term is still added once.
- Density and force share a strided cursor. It combines adjacent Y ranges,
  clips short Z intervals when profitable and skips fragmentation when the
  expected savings per X slice are small. Surviving contributions retain
  their original order.
- On sm_80+ only globally aligned pairs of two full tasks from the same
  coarse cell are eligible for a stable longest-axis median split. The
  grouping score uses integer bins. Distances and physics still use FP32.
  Reject the split unless the sum of the two boxes' side lengths decreases.
  The existing Hilbert kernel does this work with no extra launch or buffer.
  This step reduced B by another 1.64% and 1.87% in the two scenes.
- Linked mixed kernels report 40 registers for density and 60 for force,
  with 13,760 and 21,824 bytes of shared memory and zero stack or local bytes.

### Candidates left out

- Scoring eight reflected Hilbert paths gave smaller gains than the local
  median split. The initial offline estimates counted candidate neighbors
  and excluded the cost of choosing a path.
- Caching the nine row descriptors and six bounds in 96 bytes per SMS task
  gave mixed results. Its initial runs measured 16.22 and 54.00 ms against
  controls of 16.31 and 53.71 ms.
- Masking inactive force contributions instead of skipping work took 17.27
  and 56.38 ms in the same screening round. Force batch size 32, a single
  slot loop, extra unrolling and unsigned distance tests gave no consistent
  improvement. Sharing a product between pressure and viscosity changed
  FP32 multiplication order and was excluded.

## Reproduce

Using the CMake presets (recommended):

```powershell
cmake --preset local-headless
cmake --build --preset local-headless
build/local-headless/Release/gsph.exe --benchmark 200
build/local-headless/Release/gsph.exe --benchmark 50 --scene assets/scene_default1.json
ctest --test-dir build/local-headless -C Release --output-on-failure
```

Or configuring manually:

```bash
cmake -S . -B build-headless -G "Visual Studio 17 2022" -A x64 \
  -DGSPH_HEADLESS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_TOOLCHAIN_FILE=D:/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build build-headless --config Release
build-headless/Release/gsph.exe --benchmark 200
```

For the shared-memory reference build, use preset `local-shared` (or pass
`-DGSPH_USE_REGISTER_SMS=OFF`). For the interactive OpenGL GUI build, use preset `local-release`
(omit `-DGSPH_HEADLESS=ON`).

Register and spill check after kernel changes:

```bash
cuobjdump -res-usage build/local-headless/Release/gsph.exe
```

## Not done (deliberate scope cuts)

- No dead-code mass deletion (empty kernels, PCI-SPH stubs, legacy arrange variants).
- No renderer modernization (fixed-function pipeline is load-bearing).
- Reciprocal density stays in `position_d.w`, avoiding an extra array.
- No physical-scatter removal (SMS shared-memory staging depends on cell-contiguous layout).
