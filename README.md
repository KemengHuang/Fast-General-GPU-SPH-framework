# Fast-General-GPU-SPH-framework

This framework is a CUDA/C++17 implementation of Smoothed Particle Hydrodynamics (SPH) using a
uniform-grid neighbor search and hybrid SMS/TRA scheduling.

## Description

This project is the source code of
["Novel Hierarchical Strategies for SPH-centric Algorithms on GPGPU"](https://doi.org/10.1016/j.gmod.2020.101088)
and
["A General Novel Parallel Framework for SPH-centric Algorithms"](https://dl.acm.org/doi/10.1145/3321360).

It provides a research implementation and benchmark for uniform-grid GPU SPH scheduling,
neighbor exchange, and kernel optimization.

Source code contributors: [Kemeng Huang](https://kemenghuang.github.io), Jiming Ruan.

## Build & Run

### Requirements

- CMake >= 3.18 (>= 3.21 for the included presets)
- CUDA Toolkit 12.x or 13.x (tested with CUDA 12.4 and 13.2)
- A C++17 toolchain; Visual Studio 2022 with the v143 C++ tools is the recommended Windows setup
- jsoncpp; GUI builds additionally require GLEW and FreeGLUT. For example, via
  [vcpkg](https://vcpkg.io) (pick the triplet matching your platform):
  ```bash
  vcpkg install glew freeglut jsoncpp --triplet x64-windows
  ```

For a headless-only machine, `jsoncpp` is the only vcpkg dependency; OpenGL, GLEW, GLUT,
render sources, shaders, and lodepng are not included in that build.

**Platform note:** out-of-the-box builds target Windows. The timer, screenshot helper, GL setup,
and parts of the host code require platform adaptation before building on Linux or macOS.

### Configure

The Windows presets explicitly select VS2022/v143 and the CUDA toolkit directory. This also
works when the toolkit's MSBuild integration has not been installed into VS2022. Set the two
installation paths in PowerShell, then configure and build:

```powershell
$env:CUDA_PATH = "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2"
$env:VCPKG_ROOT = "D:/VCPKG/vcpkg"
cmake --preset vs2022-release
cmake --build --preset vs2022-release
```

Use `vs2022-headless` for the register benchmark or `vs2022-shared` for the headless
shared-memory reference. Each preset has its own directory under `build/`, so it does not reuse
an older VS2026 cache. Override the default architecture for RTX 5090 during configuration:

```powershell
cmake --preset vs2022-headless -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build --preset vs2022-headless
```

Machine-specific paths and architecture overrides can be stored in `CMakeUserPresets.json`
(copy from [`CMakeUserPresets.example.json`](CMakeUserPresets.example.json)), which is ignored by
Git. The local workstation presets are `local-release`, `local-headless`, and `local-shared`;
configure and build them with the matching `--preset` name. For onboarding an agent or developer on
a new workstation, see [`agent_docs/HANDOFF.md`](agent_docs/HANDOFF.md).

Executable paths are `build/<preset-name>/Release/gsph.exe`. For example:

```powershell
Push-Location build/vs2022-headless/Release
./gsph.exe --benchmark 6
Pop-Location
```

Manual configuration remains available. For Visual Studio without global CUDA integration,
append `"-Tv143,host=x64,cuda=$env:CUDA_PATH"` to the configure command in PowerShell. Run
single-config generators from a Visual Studio 2022 Developer Command Prompt so they use the
v143 compiler:

Standard single-config generators (Ninja, Makefiles):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

Visual Studio (multi-config):

```bash
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
```

Compute-only headless build:

```bash
cmake -S . -B build-headless -G "Visual Studio 17 2022" -A x64 \
  -DGSPH_HEADLESS=ON
```

If the dependencies are not on the default search path, point CMake at vcpkg:

```bash
cmake -S . -B build ... -DCMAKE_TOOLCHAIN_FILE=<vcpkg-root>/scripts/buildsystems/vcpkg.cmake
```

If an upgraded VS2026 installation fails before compiler detection, use the VS2022 presets
above. The 2026-10-26 workstation upgrade left an unregistered VS2026 instance and MSVC 14.52;
CUDA 13.2's `cudafe++` crashed while compiling CMake's minimal compiler probe with that host
compiler. VS2022/MSVC 14.44 and an explicit CUDA directory provide the verified configuration.
An existing build directory cannot switch generators or toolsets; use a fresh directory for a
different combination. Do not add `--allow-unsupported-compiler` to work around this crash.

### CMake options

| Option | Default | Purpose |
|---|---:|---|
| `GSPH_HEADLESS` | `OFF` | Exclude OpenGL, GLUT/GLEW, lodepng, shaders, and render sources |
| `GSPH_ADAPTIVE_GRID` | `ON` | Crop the hybrid neighbor index to occupied coarse cells. Use `OFF` for the original full-domain grid |
| `GSPH_USE_REGISTER_SMS` | `ON` | Select the optimized register SMS path; `OFF` builds the shared-memory reference |
| `GSPH_ENABLE_HISTORICAL_ISSAME` | `ON` | Preserve historical `judgeTask` pairing (`paired_bounds`) and GUI task colors |
| `GSPH_ENABLE_SMS_LOCAL_MERGE` | `ON` | Allow paired force staging when the experimental force flag is also enabled |
| `GSPH_ENABLE_SMS_LOCAL_MERGE_FORCE` | `OFF` | Legacy experimental paired force staging flag; slower on RTX 5090 |
| `GSPH_ENABLE_SAME_CELL_PAIR_FORCE` | `OFF` | Research prototype for pair-once same-cell force; substantially slower |
| `HYBRID_DEVICE_GRID_SIZING` | `OFF` | Over-provision the physics grids and defer count readback until the benchmark report |
| `GSPH_ENABLE_IPO` | `ON` | Enable host IPO and CUDA device LTO in optimized configurations |

The default CUDA architecture is `89`. Pass `-DCMAKE_CUDA_ARCHITECTURES=120` for a native RTX
5090 build. Example optimized headless configuration:

```bash
cmake -S . -B build-headless -G "Visual Studio 17 2022" -A x64 \
  -DGSPH_HEADLESS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_TOOLCHAIN_FILE=<vcpkg-root>/scripts/buildsystems/vcpkg.cmake
```

### Build

```bash
cmake --build build --config Release   # --config is only needed for multi-config generators
```

Or open the generated solution/project in your IDE and build the `Release` target. The
executable is `gsph` (`gsph.exe` on Windows) under `build/` or `build/Release/`, and the
runtime `assets/` directory is copied next to it automatically. GUI builds also copy `shaders/`;
headless builds copy the shared assets directory and omit the shader directory.

### Run

Launch the simulation from the project root or any build directory (`src/core/runtime_path.h`
resolves relative `assets/...` paths directly against the project root during local development,
falling back to the current working directory and executable directory for standalone packages):

```bash
build/local-release/Release/gsph.exe                     # default scene (assets/scene_default.json)
build/local-release/Release/gsph.exe --scene assets/scene_default1.json
```

The default scene (`assets/scene_default.json`) generates ~3.94 million particles. Pass
`--scene <path>` (or `-s <path>`) to load a custom scene JSON without recompiling; scene JSONs
also accept optional overrides for `kernel`, `time_step`, `rest_density`, `gas_constant`,
`viscosity`, and `wall_damping`. Use positive finite values for `mass`, `rest_density`,
`kernel` and `interval`. The loader checks spacing, particle count and the per-axis
coordinate range. Each world axis may contain up to 16,384 coarse cells. The search
window must fit the signed 32-bit micro-cell scan, including its sentinel.

### Adaptive search grid

The solver keeps the wall positions defined by `xx`, `yy` and `zz`. At startup it
measures the particle bounds on the GPU. Subsequent steps reuse the occupied
coarse cells from the previous sort, with two extra cells on each side where
possible. Only this window is cleared, scanned and scheduled. Coordinates on the
original lattice determine particle order and physical distances.

If a particle reaches a cropped edge, the solver restores the unsorted input,
measures fresh bounds and builds the grid again before computing density or force.
Cell buffers grow on demand and retain their capacity. The benchmark reports
the world dimensions, last search origin and size, capacity in coarse cells, and
the number of retries. With `HYBRID_DEVICE_GRID_SIZING=ON` there is no scheduling
readback, so the solver measures the current bounds every frame.

See the [fixed versus adaptive tests](comparison/rtnn/ADAPTIVE_GRID.md) for
reproduction commands, timings and limits.

### Headless benchmark

See the [comparison suite overview](comparison/README.md) and [pinned reference sources](reference/README.md)
for all external baselines and ready-to-use `vs2022-compare-*` CMake presets. All eight pinned
reference trees (`rtnn`, `GRANIT`, `cuNSearch`, `TreeNSearch`, `peridyno`, `optix-dev`, `HIPRTSDK`,
and `RayTracedSPH`) are included directly under [`reference/`](reference/) (`python -B reference/setup_references.py --verify`),
so no separate external checkouts into temporary `build/` folders are needed.

The optional [RTNN comparison](comparison/rtnn/README.md) uses the same default scene
for full SPH runs, single-step replay and fixed-input radius searches. It requires an
OptiX-capable GPU and uses [`reference/rtnn`](reference/rtnn). The default build skips this comparison.
For [GPU computation times across all five SPH backends](comparison/rtnn/SPH_BACKENDS.md),
use the separate kernel timing build and the matched snapshot runner. The standard
headless benchmark reports elapsed wall time, which includes waits and data movement.
The [one-million-particle comparison](comparison/rtnn/ONE_MILLION.md) runs the upstream
GRANIT single-pass pair kernels. Use `--scene assets/scene_1m.json` to run this smaller
scene with the regular solver. The default scene is unchanged.

The [GPU neighbor-search comparison](comparison/rtnn/cunsearch/README.md) tests cuNSearch,
an independent CUDA octree prototype and the hybrid grid with full CSR output. Its
three headless targets use CUDA alone and run without the RTNN checkout. Timings
separate the cost of generating neighbor lists from the full SPH step.

The [PeriDyno comparison](comparison/rtnn/peridyno/README.md) evaluates the CUDA uniform
grid on the project scenes and the GL_ParticleFluid sample layout. It includes the
upstream dynamic neighbor kernels, two list-free experiments and a fixed-input
test for the cost of empty grid cells. Enable it with `GSPH_BUILD_PERIDYNO=ON`.

The [GPUOpen SPH port](comparison/rtnn/hiprt/README.md) adds an optional OptiX 8 target
for direct, list-free neighbor accumulation. Enable it with both `GSPH_BUILD_RTNN=ON`
and `GSPH_BUILD_HIPRT_OPTIX=ON` in a headless build. It leaves the OptiX 7.1 targets intact.

`GSPH_HEADLESS=ON` produces an executable with no OpenGL imports or render code. It runs 200
frames by default; override the frame count with `--benchmark N` / `--headless N` and the scene
with `--scene <path>`:

```bash
build/local-headless/Release/gsph.exe --benchmark 200
build/local-headless/Release/gsph.exe --benchmark 200 --scene assets/scene_default1.json
```

The normal GUI build also accepts the same benchmark arguments and bypasses window creation at
runtime, but it remains linked to the graphics libraries. Use the CMake option when graphics
dependencies must be absent entirely. Headless kernels also omit the render-only color and
`final_position` updates; GUI builds retain both.

The frame count includes up to five warm-up frames. Stage averages come from those frames.
For `--benchmark 200`, FPS covers the remaining 195 frames. For five frames or fewer the
program reports the mean warm-up kernel time. Exact grid sizing still waits for two counts
during each frame. The reported TRA/SMS split describes the last frame.

The five checksum fields are sums of X, Y, Z, reciprocal density and index-weighted position.
Density is evaluated before integration. The weighted sum depends on particle order, which
can vary across runs because of atomic sorting.

### Optimized SMS & Grid Pipeline

- **Lock-free 256-thread (`8`-warp) SMS CTAs (`GSPH_USE_REGISTER_SMS=ON`, default):** each warp
  owns one 32-particle task (`8` tasks per block, keeping co-located coarse-cell warps hot in the
  same SM L1 cache without cross-warp `BAR.SYNC` stalls). The legacy shared-memory reference
  (`GSPH_USE_REGISTER_SMS=OFF`) retains 64-thread (`2`-task) blocks.
- **Spatial grouping** starts with a 3D Hilbert path over the 64 micro-cells. On sm_80+
  each aligned pair of full tasks in the same cell can be split at the median along its
  longest axis. The split is accepted only when it reduces the combined span of both
  warp bounding boxes. Only self indices move. The neighbor order and task colors stay
  unchanged.
- **Constant-base warp shared neighbor streaming (`SmsWarpSharedNeighborStream`):** each warp
  filters candidate micro-cells against its tight warp AABB and streams surviving neighbors
  through warp-private shared tiles (95-slot / 64-batch in density, 79-slot / 48-batch in force)
  for uniform broadcast consumption.
- **Grid construction** in `arrangeHybridFrame()` combines
  `__match_any_sync` warp-aggregated micro-cell atomics, packed 64-bit `uint2` sort pairs,
  in-place `cub::DeviceScan::ExclusiveSum` on `d_cell_offset_M`, `.cs` cache-streaming hints in
  particle scatter (keeping `position_d` L2-resident and omitting scattered `hash_new` writes),
  fused coarse-cell/task-requirement evaluation, single-pass TRA compaction fused into
  `knArrangeSmsTasks`, and async D2H event overlap with `judgeTask` and Hilbert index building.
- **Scene initialization** samples each axis once using the original FP32 increments.
  A CUDA kernel expands the Cartesian product in Z-fastest order. The default scene uploads
  474 coordinates (1,896 bytes) to generate 3,944,312 particle records.
- **Grid scratch reuse** saves 8 bytes per particle (31.55 MB for the default scene).
  After scatter, the two halves of the sort-pair allocation hold TRA indices and Hilbert
  SMS indices. The next sort can reuse them after both physics passes have finished.
- `BlockTask` caches coarse-cell coordinates, cell begin/count, particle offset, and historical
  paired bounds; `position_d.w` stores reciprocal density (`1/rho`).
- CUB scans and radix sorts share one persistent device temporary allocation sized at startup; no
  Thrust headers or calls remain in the source tree.

The optimized register SMS path is enabled by default. Configure an equivalent legacy shared
path build for A/B testing with:

```bash
cmake -S . -B build-shared -DGSPH_USE_REGISTER_SMS=OFF
```

The register build uses the project's historical `judgeTask` policy. Each globally aligned SMS
task pair `(0,1), (2,3), ...` gets `isSame=1` exactly when both tasks have the same coarse
`cellid`. The first descriptor stores the combined bounds, and an odd tail gets one
inactive partner. The default kernels use the actual warp AABB for traversal and keep
the historical classification for colors and diagnostics.

The 64-thread shared-memory reference uses `SharedSmsNeighbors` for density and force.
The two experimental force modes also use 64-thread force blocks, with density retaining
its own launch size. Both experiments are off by default.

These optional flags select the experimental variants.

```bash
-DGSPH_ENABLE_HISTORICAL_ISSAME=OFF       # disable judgeTask classification and cyan/yellow split
-DGSPH_ENABLE_SAME_CELL_PAIR_FORCE=ON     # pair-once research prototype (substantially slower)
```

Benchmark output reports the number and shape of paired tasks. In GUI builds the historical
density-pass coloring is preserved: `isSame` SMS tasks are cyan, independent SMS tasks are
yellow, and TRA particles remain magenta.

### Controls

- `Space` – pause / resume
- `w`/`s` – move forward / backward
- `a`/`d` – move left / right
- `q`/`e` – move down / up
- `o`/`u` – increase / decrease particle point size
- Arrow keys – move the light source
- `t` – advance one simulation step while paused (debug)
- `/` – toggle screenshot capture to `screenshot/`

## Project Layout

```
.
├── assets/          runtime JSON scenes and textures
├── shaders/         GL vertex/fragment shaders
├── src/             source code
│   ├── main.cpp         common CLI/headless entry point
│   ├── core/            shared utilities (CUDA helpers, math, parameters, timers)
│   ├── cuda_prescan/    legacy recursive prescan helpers; the live path uses persistent CUB
│   ├── grid/            uniform-grid construction and particle sorting
│   ├── io/              GPU model loader/reader and statistics I/O
│   ├── particle/        particle buffer definitions and management
│   ├── render/          optional GLUT/GLEW GUI, excluded from headless builds
│   ├── simulation/      high-level simulation, marching cubes, PCISPH helpers
│   └── solver/          CUDA SPH kernels split by physics, plus dispatch
├── third_party/     GUI-only third-party code (lodepng)
├── reference/       pinned upstream reference sources & SHA-256 verifier for all comparison targets
├── comparison/      GPU/RT/octree SPH & neighbor-search comparison suite and CSV results
├── tests/           CUDA & CPU all-pairs regression suites (hybrid_regression.py, adaptive_grid.py)
├── agent_docs/      handoff guide, code analysis, optimization reports, known issues
├── data/            placeholder for runtime output
├── CMakeLists.txt
├── CMakePresets.json
├── CMakeUserPresets.example.json
└── README.md
```

## Performance

The latest SMS traversal and grouping pass reduced mean frame time on the RTX 5090
from **16.54 to 15.69 ms** on the default scene and **54.44 to 52.12 ms** on the
denser scene. This compares the previous working build with the new one using four
interleaved headless runs per configuration. See the [measurement details](agent_docs/optimization_report.md#sms-grouping-and-neighbor-traversal-experiments-2026-12-20).

In the final interleaved RTX 5090 headless comparison against `c6c0afb`, the default scene
averaged **16.72 → 16.33 ms/frame** (200 frames) and the denser scene averaged
**55.54 → 53.64 ms/frame** (50 frames). Each mean covers four runs. The
[optimization report](agent_docs/optimization_report.md) gives the setup and variation.

Reference Release results at `c6c0afb` for `assets/scene_default.json` (3,944,312 particles, verified
numerical parity with commit `e8e65e62`):

| GPU / CUDA | Variant | 50f Mean / FPS | 200f Mean / FPS | 500f Mean / FPS |
|---|---|---:|---:|---:|
| RTX 4090 / CUDA 12.4 / `sm_89` | Historical register baseline | — | ~28.6 ms / ~35.0 | — |
| RTX 5090 / CUDA 13.2 / `sm_120` | Original commit `e8e65e62` | 22.85 ms / 43.76 | 25.51 ms / 39.20 | 24.63 ms / 40.59 |
| RTX 5090 / CUDA 13.2 / `sm_120` | Shared-memory reference (`local-shared`) | 21.22 ms / 47.13 | 23.85 ms / 41.93 | 22.91 ms / 43.65 |
| RTX 5090 / CUDA 13.2 / `sm_120` | **Optimized register SMS (`local-headless`)** | **14.26 ms / 70.14** | **16.65 ms / 60.05** | **16.72 ms / 59.80** |
| RTX 5090 / CUDA 13.2 / `sm_120` | **Optimized register GUI (`local-release --benchmark`)** | — | **16.67 ms / 59.97** | — |

On RTX 5090 (`sm_120`), the optimized register SMS + grid pipeline achieves **1.47x–1.71x**
whole-frame speedup over commit `e8e65e62` (**1.37x–1.58x** over the updated `local-shared`
shared-memory reference), with `arrangeHybridFrame()` reduced from `0.98 ms` to `0.66–0.71 ms`
(~32% faster).

Performance varies with driver state, clocks, scene evolution, and background GPU load. Use
interleaved runs and compare means rather than selecting a single best result. See
`agent_docs/optimization_report.md` for the complete history and rejected experiments.

## Validation

With a CUDA GPU and Python 3.8+ available at configure time, run the small regression suite
after a Release build. It checks scheduling and compares the first frame against an independent
all-pairs density calculation. Python is optional for building and running the solver.

```powershell
ctest --test-dir build/local-headless -C Release --output-on-failure
ctest --test-dir build/local-shared -C Release --output-on-failure
```

The original `c6c0afb` measurements above used the following checks.

- Register headless Release (`local-headless`, `GSPH_USE_REGISTER_SMS=ON`)
- Shared-memory headless Release (`local-shared`, `GSPH_USE_REGISTER_SMS=OFF`)
- GUI Release with CUDA-OpenGL interop (`local-release`)
- Multi-frame numerical parity (`6`, `50`, `200`, `500` frames) against commit `e8e65e62`
- Compute Sanitizer `memcheck` and `synccheck`: 0 errors
- `cuobjdump -res-usage` at `c6c0afb` on native `sm_120`: density 39 registers (40 GUI) / 13,760 B shared,
  force 61 registers / 21,824 B shared, no stack/local spills

Example sanitizer invocation:

```bash
compute-sanitizer --tool memcheck build/local-headless/Release/gsph.exe --benchmark 6
compute-sanitizer --tool synccheck build/local-headless/Release/gsph.exe --benchmark 6
```

## License

This project is licensed under the Mozilla Public License 2.0. See [LICENSE](LICENSE).

## BibTex

Please cite the following papers if this work helps your research.

```
@article{HUANG2020101088,
  title = {Novel hierarchical strategies for SPH-centric algorithms on GPGPU},
  journal = {Graphical Models},
  volume = {111},
  pages = {101088},
  year = {2020},
  issn = {1524-0703},
  doi = {https://doi.org/10.1016/j.gmod.2020.101088},
  url = {https://www.sciencedirect.com/science/article/pii/S152407032030028X},
  author = {Kemeng Huang and Zipeng Zhao and Chen Li and Changbo Wang and Hong Qin}
}
```

```
@article{10.1145/3321360,
  author = {Huang, Kemeng and Ruan, Jiming and Zhao, Zipeng and Li, Chen and Wang, Changbo and Qin, Hong},
  title = {A General Novel Parallel Framework for SPH-Centric Algorithms},
  year = {2019},
  issue_date = {May 2019},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  volume = {2},
  number = {1},
  url = {https://doi.org/10.1145/3321360},
  doi = {10.1145/3321360},
  journal = {Proc. ACM Comput. Graph. Interact. Tech.},
  month = {jun},
  articleno = {7},
  numpages = {16}
}
```
