# Fast-SPH-framework
This framework represents a fast general implementation of GPU SPH method utilizing the uniform grid approach.

[Comparison with main and raw timings](benchmarks/legacy_vs_main.md)

## Running the legacy solver on modern CUDA

This branch keeps the original Thrust scans, two-stage counting sort and
64-thread hybrid SMS/TRA solver. Use CMake for CUDA 12/13. The archived Visual
Studio project still targets CUDA 11.6 and an obsolete GPU architecture.

Install Visual Studio 2022 with v143, CMake 3.21+, the CUDA toolkit and vcpkg
`jsoncpp:x64-windows`. The viewer also needs `glew:x64-windows` and
`freeglut:x64-windows`. Set `CUDA_PATH` and `VCPKG_ROOT` to their installation
directories. For an RTX 5090, run these commands from the repository root.

```powershell
cmake --preset vs2022-headless -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build --preset vs2022-headless
ctest --test-dir build/old/vs2022-headless -C Release --output-on-failure
./build/old/vs2022-headless/Release/gsph.exe --benchmark 200
./build/old/vs2022-headless/Release/gsph.exe --benchmark 50 -s scene_default1.json
```

Use the `vs2022-release` preset for the viewer. Launch its executable without a
frame count and press Space to run. The matching local machine presets are
`local-headless` and `local-release` when `CMakeUserPresets.json` is available.
All old presets use `build/old/<preset>/Release` so the `main` binaries remain
available during branch comparisons.

The benchmark accepts `--scene` or `-s` and `--benchmark` or `--headless`.
Use more than five frames for wall-clock throughput. The first five frames
provide separate event timings. The measured interval includes the legacy
grid synchronization and solver launches and ends at a device synchronization.
It excludes initialization, window rendering, display readbacks and checksums.
The fourth checksum sums reciprocal densities to match `main`, though this
solver stores density directly.

The surface tension term uses 0.75 by default. For a diagnostic run with the
historical integer-division result, configure a separate build with
`-DGSPH_OLD_MATCH_SURFACE=OFF`. The other compatibility and safety fixes still
apply. The regression test runs when Python 3.8+ is available and the corrected
coefficient is enabled.

To compare two saved builds, supply both executables and one shared scene. The
script alternates order and saves one row per run. Use a fresh CSV path.

```powershell
python tests/compare_branches.py --old build/old/local-headless/Release/gsph.exe --main build/local-headless/Release/gsph.exe --scene sph_fastest/Hybrid_Fluid_Simulation/scene_default.json --frames 200 --pairs 4 --csv build/old/run1.csv
```

DESCRIPTION
===========
This project is the source code of ["Novel Hierarchical Strategies for SPH-centric Algorithms on GPGPU"](https://doi.org/10.1016/j.gmod.2020.101088)
and ["A General Novel Parallel Framework for SPH-centric Algorithms"](https://dl.acm.org/doi/10.1145/3321360). 

This project offers fast optimization strategies based on uniform grid. When compared to a well-optimized GPU SPH method based on the uniform grid, the method proposed in the papers demonstrates a significant speed improvement of up to 3.5 times. As a result, it serves as an excellent benchmark for conducting further research on GPU SPH and facilitates meaningful comparisons.


Source code contributor: [Kemeng Huang](https://kemenghuang.github.io), Jiming Ruan

**Note: this software is released under the MPLv2.0 license. For commercial use, please email authors for negotiation.**

## BibTex 

Please cite the following papers if it helps. 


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
