# TreeNSearch CPU count oracle

This standalone executable calls upstream TreeNSearch for correctness checks only.
The GPU benchmarks do not link or time it. Run from the project root on an
AVX2 machine with CMake and OpenMP. The default checkout is
`build/references/TreeNSearch`. Use `-DTREENSEARCH_ROOT=...` to override it.

```powershell
# If the upstream checkout is missing:
git clone https://github.com/InteractiveComputerGraphics/TreeNSearch.git build/references/TreeNSearch
git -C build/references/TreeNSearch checkout 61cf111f65c01f1d71fb5023ac72ce6bb0e8d6f9

cmake -S comparison/rtnn/cunsearch/cpu_oracle -B build/tree-oracle -G "Visual Studio 17 2022" -A x64
cmake --build build/tree-oracle --config Release
foreach ($frame in 6,49,199) {
    $inputFile = Get-Item "build/local-small/snapshots/*after$frame.bin"
    & build/tree-oracle/Release/tree_oracle.exe $inputFile.FullName 0.03 "build/tree-oracle/after$frame.counts"
}
```

`tree_oracle <snapshot.bin> <radius> <out.counts>` reads the initial array of
FP32 positions in a 44*N-byte `replay.h` snapshot. It writes one headerless
little-endian uint32 count per particle in snapshot order. The search uses
one fixed-radius set, a cell width of 1.5 times the radius, a recursion cap
of 1000 and at most six worker threads.

The upstream SIMD test accepts squared distance <= radius squared and
excludes the query's own index. Distinct coincident points count. The GPU
solver also rejects squared distances below 1e-12. FP32 fused multiply-add
can change a decision at the outer boundary. Check differing rows against
the original coordinates before attributing a difference to traversal.
Matching counts alone do not establish identical neighbor IDs.

## Reproduce the boundary audit

For each fixed snapshot use the **native input order** GPU counts from
`GSPH_AUDIT_COUNTS` on `gsph_treens_cuda` replay. Name these files
`build/tree-oracle/gpu{6,49,199}.counts`. The following offline check needs
Python, NumPy and the C runtime's `fmaf`. Choose a new CSV output path.

```powershell
$frames = 6,49,199
$snapshots = foreach ($f in $frames) { (Get-Item "build/local-small/snapshots/*after$f.bin").FullName }
$cpu = foreach ($f in $frames) { "build/tree-oracle/after$f.counts" }
$gpu = foreach ($f in $frames) { "build/tree-oracle/gpu$f.counts" }
python comparison/rtnn/cunsearch/cpu_oracle/audit_boundary.py --snapshots $snapshots --cpu $cpu --gpu $gpu --csv build/tree-oracle/boundary.csv
```

For every unequal count the script scans all input coordinates with a
conservative per-axis cutoff. It reproduces the upstream AVX2 arithmetic
and tests all six orderings of one FP32 multiplication followed by two
fused multiply-adds. The `matched_*` columns count differing rows explained
by each order. For example, `yxz` means `fmaf(dz,dz,fmaf(dx,dx,dy*dy))`.
Inspect `cuobjdump --dump-sass build/local-cun/Release/gsph_treens_cuda.exe`
to verify the final distance test in both `visitLeaves` variants. On the
tested sm_120 binary the instructions use `FMUL` on y, then `FFMA` on x
and z. Compiler versions and flags can change this order.

In [the million-particle audit](../../results/cunsearch/cpu_boundary.csv)
only `yxz` matches all 44 differing rows. Each count changed by one. The
`predicted_*` columns count directed edges inferred from the two arithmetic
models for these rows. The measured files contain counts only. Both error
columns use units of one FP32 step at h squared. `max_boundary_ulp` compares
the FP64 squared distance of the original coordinates to the FP32 cutoff.
`max_spread_ulp` compares the CPU and GPU rounded squared distances.
`witness` lists zero-based indices attaining the maximum boundary distance.
