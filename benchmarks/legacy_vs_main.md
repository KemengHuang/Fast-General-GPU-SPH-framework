# Legacy solver vs main

On 2026-12-20, the optimized `main` build at `f81c4a1` delivered **1.86× the
throughput** of the corrected legacy build on the default 200-frame benchmark.
That reduced the mean frame time by **46.27%**.

## Release results

| Scene | Particles | Total / measured frames | Runs per build | Old ms/frame | Main ms/frame | Old FPS | Main FPS | Speedup | Frame time reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Default | 3,944,312 | 50 / 45 | 2 | 26.5473 | 13.6858 | 37.67 | 73.07 | 1.94× | 48.45% |
| Default | 3,944,312 | 200 / 195 | 4 | 29.0222 | 15.5941 | 34.46 | 64.13 | 1.86× | 46.27% |
| Default | 3,944,312 | 500 / 495 | 2 | 28.3939 | 15.7051 | 35.22 | 63.67 | 1.81× | 44.69% |
| Dense | 5,359,375 | 50 / 45 | 4 | 102.3968 | 51.9755 | 9.77 | 19.24 | 1.97× | 49.24% |

The default 200-frame times ranged from 28.795 to 29.168 ms on old and from
15.513 to 15.644 ms on main. [All 28 runs](legacy_vs_main.csv) include measured
times, particle counts, final scheduling counts and state checksums.

## How the builds were compared

- Both headless binaries used an RTX 5090, driver 610.88, CUDA 13.2.51, MSVC
  19.44, Release IPO, fast math and native `sm_120`. No window or display
  readback was active. These results measure simulation throughput.
- The legacy build starts at `c8ed0fc`. It keeps the original 64-thread hybrid
  solver, Thrust scans, secondary counting sort and blocking count transfers.
  Current CUDA requires replacing the old texture references. This port reads
  the same particle arrays directly. The legacy project file targets CUDA 11.6.
- Both programs received the same absolute path to each saved `main` scene.
  The corresponding legacy JSONs differ only in the suggested capacity.
  The second scene omits domain dimensions. Both builds derive a unit cube.
- Each repetition launches a fresh process. The order is old, main, main, old,
  repeated twice for the four-run comparisons. The first five frames advance the
  simulation before timing. Wall time covers the remaining frames through a final
  GPU synchronization. Initialization, checksums and printing are excluded.
- Speedup is mean old time divided by mean main time. Frame time reduction is
  one minus the inverse of that ratio. FPS is 1000 divided by mean ms/frame.

## Correctness and interpretation

The corrected build uses the same 0.75 surface coefficient as main. A separate
`historical200` control set only that coefficient back to zero, reproducing the
integer division in the legacy source. Two runs per build gave 29.1062 vs
15.6898 ms/frame (1.8551×). The compatibility and safety fixes remained active.

The 50-frame default runs ended with 3 TRA particles and 131,624 SMS tasks in
both builds. The first four checksum fields agreed to at least three decimal
places. Atomic ordering and floating-point arithmetic can change trajectories
over longer runs. The fifth field weights positions by sorted index and is
order-sensitive. Aggregate checks do not establish bitwise particle parity.

See [build and comparison instructions](../README.md#running-the-legacy-solver-on-modern-cuda)
and [the benchmark runner](../tests/compare_branches.py).
