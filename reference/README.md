# Pinned Comparison Reference Sources (`reference/`)

This directory holds the **pinned, unmodified upstream source subsets and headers** for all external
GPU/CPU neighbor-search and SPH baselines evaluated in [`comparison/`](../comparison/README.md).
Storing them under `reference/` (instead of temporary `build/` directories) keeps every comparison
target version-locked, offline-reproducible immediately after `git clone`, and safe across `build/`
cleanups.

> **Immutability rule:** Do **not** hand-edit upstream files inside `reference/<target>/`. All
> project adaptations (64-bit CSR row offsets for >4.6B directed edges, unified SPH support predicates,
> CUPTI timing markers, and Win32/CUDA 13 compatibility shims) are generated into `${CMAKE_BINARY_DIR}`
> at CMake configure/build time by the scripts under [`comparison/rtnn/`](../comparison/rtnn/).

## Included Reference Targets

| Folder | Upstream Repository | Pinned Commit / Tag | License | CMake Root Variable | Enabled By | Purpose in Comparisons |
|---|---|---|---|---|---|---|
| [`rtnn/`](rtnn/) | [`horizon-research/rtnn`](https://github.com/horizon-research/rtnn) | `5532e7031d0c8268ffa555972f074f8882b379b5` | MIT + BSD-3-Clause | `RTNN_ROOT` | `GSPH_BUILD_RTNN=ON` & `comparison/rtnn/basic/native` | PPoPP '22 RT-core radius search (`aabb.cu`, `camera.cu`, `geometry.cu`, Morton helpers, `samplepc.txt`, OptiX 7.1 headers) |
| [`GRANIT/`](GRANIT/) | [`thutang23/GRANIT`](https://github.com/thutang23/GRANIT) | `fd6fb20cd39200c71e2021adb7253ade654bafaa` | BSD-3-Clause | `GRANIT_ROOT` | `GSPH_BUILD_GRANIT=ON` | Hardware OptiX BVH (`src/core/neighbor/rt`) and CUDA software LBVH (`src/core/neighbor/lbvh`) SPH pair search (`two-pass` 3.94M & `single-pass` 1M) |
| [`cuNSearch/`](cuNSearch/) | [`InteractiveComputerGraphics/cuNSearch`](https://github.com/InteractiveComputerGraphics/cuNSearch) | `9575b429e4f51ff2b706f09ef062681247799089` | MIT | `CUNSEARCH_ROOT` | `GSPH_BUILD_CUNSEARCH=ON` | SPlisHSPlasH GPU sparse uniform-grid Morton neighbor list (`gsph_cun_lib` -> `gsph_cunsearch`) |
| [`TreeNSearch/`](TreeNSearch/) | [`InteractiveComputerGraphics/TreeNSearch`](https://github.com/InteractiveComputerGraphics/TreeNSearch) | `61cf111f65c01f1d71fb5023ac72ce6bb0e8d6f9` | MIT | `TREENSEARCH_ROOT` | `comparison/rtnn/cunsearch/cpu_oracle` | Official AVX2/OpenMP CPU adaptive octree neighbor-count oracle (`tree_oracle`) and reference for `gsph_treens_cuda` |
| [`peridyno/`](peridyno/) | [`peridyno/peridyno`](https://github.com/peridyno/peridyno) | `6bb01b4af32566d0f2a15e930e511481ade8c31f` | Apache-2.0 | `PERIDYNO_ROOT` | `GSPH_BUILD_PERIDYNO=ON` | PeriDyno CUDA `GridHash` and `NeighborPointQuery` uniform-grid dynamic CSR kernels + `GL_ParticleFluid` sample reference |
| [`optix-dev/`](optix-dev/) | [`NVIDIA/optix-dev`](https://github.com/NVIDIA/optix-dev) | `f60c1e44f18426f426a2ed948f28515b3cf67b8a` (`v8.0.0`) | NVIDIA OptiX SDK License (with distribution rights) | `GSPH_OPTIX8_ROOT` | `GSPH_BUILD_HIPRT_OPTIX=ON` | Official OptiX 8.0 headers used by the list-free GPUOpen HIPRT SPH port (`gsph_hiprt_optix`) |
| [`HIPRTSDK/`](HIPRTSDK/) | [`GPUOpen-LibrariesAndSDKs/HIPRTSDK`](https://github.com/GPUOpen-LibrariesAndSDKs/HIPRTSDK) | `9ad0fe9c2243248b25f0fe328d2240dd4bae75e0` | MIT (`tutorials/`) | *(reference-only)* | Ported in `comparison/rtnn/hiprt` | Upstream AMD GPUOpen tutorial `16_fluid_simulation` & `TutorialKernels.h` zero-length ray point-query SPH reference |
| [`RayTracedSPH/`](RayTracedSPH/) | [`StarsX/RayTracedSPH`](https://github.com/StarsX/RayTracedSPH) | `11b663a4624189f33dbdabe42ad05f56df95cf57` | MIT | *(reference-only)* | Ported in `comparison/rtnn/dxr` | Upstream D3D12 DXR 1.1 inline `RayQuery` SPH shaders (`RQCommon.hlsli`, `RQDensity.hlsl`, `RQForce.hlsl`) and host setup reference |

Large unrelated upstream binary assets (such as `RayTracedSPH`'s precompiled `Bin/` & `.pdb` files
and `GRANIT`'s 12.3 MB DEM gravity lookup table `data/g_table_v1.bin`) are intentionally omitted so
the entire `reference/` directory stays under `6 MB`.

## Integrity Verification & Optional Full Upstream Checkout

[`manifest.json`](manifest.json) records the exact upstream URL, commit SHA, CMake variables, and
LF-normalized SHA-256 digests of every build-critical source/header file. Verify all 8 reference
trees from the repository root with:

```powershell
python -B reference/setup_references.py --verify
```

If you ever want full upstream Git repositories (with complete Git history) cloned to a separate
external directory outside this repository, run:

```powershell
python -B reference/setup_references.py --clone-full C:/path/to/external-clones
```

You can override any reference path at CMake configure time via `-DRTNN_ROOT=...`,
`-DGRANIT_ROOT=...`, `-DCUNSEARCH_ROOT=...`, `-DTREENSEARCH_ROOT=...`, `-DPERIDYNO_ROOT=...`, or
`-DGSPH_OPTIX8_ROOT=...`.
