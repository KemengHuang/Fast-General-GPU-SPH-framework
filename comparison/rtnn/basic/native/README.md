# Running RTNN's point-cloud CLI on Windows

The standalone target builds the RTNN checkout at `reference/rtnn` without editing its sources.
It uses the original `main.cpp`, data reader, partitioning and sorting, OptiX setup and compaction,
CUDA kernels, Thrust helpers, first-hit traversal, radius program and host readback.
The compatibility layer compiles the host translation units with NVCC for CUDA 13's Thrust,
loads the two original device programs as precompiled PTX and works around legacy SDK and
Win32 header differences. KNN has the upstream compile-time value 5. The default radius
mode uses its own runtime limit of 50.
The build-tree copy of `sort.cpp` skips zero-length batches before allocation
and bounds the cell-mask kernel by the valid representative count from `unique_by_key`.
These guards leave the partitioning and search rules unchanged.

From the project root, for VS 2022, CUDA 13.2 and an RTX 5090:

```powershell
cmake -S comparison/rtnn/basic/native -B build/rtnn-native -G "Visual Studio 17 2022" -A x64 -T "v143,host=x64,cuda=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2" -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/rtnn-native --config Release -j 8
$exe = '.\build\rtnn-native\Release\optixNSearch.exe'
$cloud = 'reference/rtnn/src/samplepc.txt'
$env:RTNN_GRID_INFO_ONLY = '1'
& $exe -f $cloud
Remove-Item Env:RTNN_GRID_INFO_ONLY
$env:RTNN_QUERY_REPEATS = '1000'
& $exe -f $cloud -ac 0
```

- Upstream `-f $cloud` alone uses an automatic cell size based on total VRAM.
  This can consume most of the GPU memory even for this eight-point input.
  `RTNN_GRID_INFO_ONLY=1` stops before grid allocation, after printing the estimated
  cell count, dense grid bytes and current CUDA free bytes. The adapter also rejects grids
  above the unsigned 32-bit indexing limit or the free VRAM reported by CUDA.
  Extra scratch memory may still be needed.
- The upstream option `-ac 0` retains the default 8 cells per radius, sorting, query
  partitioning, automatic batching and first-hit ordering, bypassing the automatic cell-size
  heuristic. Report this option explicitly. Alternatively, upstream `-gmu <MiB>` can
  reserve memory when using automatic sizing.
- The upstream `time total search time` wall timer includes query sorting, partitioning,
  GAS build and compaction, first-hit reordering, query launches and D2H transfer.
  File I/O, CUDA and OptiX initialization, H2D upload and cleanup lie outside.
  Two CUDA events are recorded around each final launch for `query_ms`. Individual
  batch durations are summed, which may overcount if batches overlap.
- `warm_query_ms` is opt-in with `RTNN_QUERY_REPEATS`. After the upstream timer ends,
  each repetition launches every nonempty batch on its original stream. A shared start
  event follows ten warm-ups on all streams. The stop event waits for all streams,
  so the elapsed time divided by the repeat count includes overlap between batches.
  `active_batches` counts those batches. The fixed eight-point sample uses one batch.
  Repeated launch averages for tiny inputs include launch throughput effects.
- Replays overwrite each batch's own GPU buffer. Setting `RTNN_VALIDATE=1` checks the
  original host results against the sorted points and each batch's actual query positions
  outside both timing intervals.
- `hits` counts returned IDs. `pair qx qy qz px py pz` is printed after timing for inputs
  with at most 32 queries and 32 points, using the actual sorted device positions.
  RTNN's radius predicate is strict and includes self. The provided sample yields 16 hits.
