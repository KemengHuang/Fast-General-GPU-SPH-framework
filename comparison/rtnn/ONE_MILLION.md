# 100 万粒子 SPH 对照

在 [scene_1m.json](../../assets/scene_1m.json) 上，五种方法都完成了两轮连续 200 步模拟。GRANIT 在两个后端都恢复了上游单遍生成粒子对的做法。硬件 BVH 用时为 178.15 ms/步，软件 LBVH 为 421.49 ms/步，**硬件版吞吐量是软件版的 2.37 倍**。

## 连续模拟，仅 GPU 计算

同一初态，每种方法独立演化，串行运行两轮，第二轮反序。每轮先预热 5 步，统计第 6–200 步。表中为每种方法 390 步的均值，单位 ms/步。最后一列为该方法计算耗时除以网格耗时。[逐轮数据](results/one_million/continuous.csv)和[汇总表](results/one_million/summary.csv)保留所有分段。

| 方案 | 第一轮 | 第二轮 | 均值 | 相对网格耗时 |
| --- | ---: | ---: | ---: | ---: |
| 本项目 SMS/TRA | 3.44 | 3.44 | **3.44** | 1.00× |
| RTNN | 46.57 | 46.94 | 46.75 | 13.59× |
| RayTracedSPH DXR | 126.50 | 127.08 | 126.79 | 36.85× |
| GRANIT 硬件 BVH | 178.13 | 178.18 | 178.15 | 51.78× |
| GRANIT 软件 LBVH | 421.13 | 421.84 | 421.49 | 122.50× |

两种 GRANIT 每轮都是 20 次完整建树、180 次更新，禁用跨步邻域复用。核对两轮设备日志，每种后端都有 400 次配对遍历、400 次行计数和 400 次填表，没有重试。独立轨迹的浮点累加顺序不同，末帧三个坐标总和和密度倒数总和各自相对本轮网格版的偏差均小于 0.053%。下方同一快照回放更适合核对算法本身。

| GRANIT 分段 | 硬件 BVH | 软件 LBVH |
| --- | ---: | ---: |
| 准备并建树或更新 | 0.35 | 0.14 |
| 单次遍历并输出粒子对 | 126.65 | 355.80 |
| 邻接表行计数和前缀和 | 11.43 | 12.89 |
| 邻接表填充 | 20.83 | 34.05 |
| 密度、力和积分 | 18.89 | 18.61 |

主要差距在搜索和写出候选对。硬件版的配对遍历比软件版少用约 229 ms/步。两种方法共用相同的邻接表消费核，物理计算时间相近。在本项目网格算法中，邻居访问直接在密度和力核中完成，省去了全局粒子对和 CSR 的生成，因此整步耗时比不能解释为单独的遍历速度比。

## 固定输入下的单步成本

每个时刻都用本项目网格版生成一份快照，分别恢复位置、速度和评估速度。每个后端在同一批输入上预热 5 次，实测 4 次，第二轮反序，取共 8 次的平均值。所有后端都从头构建索引，不复用上一步的树。表中时间单位为毫秒。

| 方法 | 第 7 步 | 第 50 步 | 第 200 步 |
| --- | ---: | ---: | ---: |
| 本项目 SMS/TRA | 3.42 | 3.29 | 3.00 |
| RTNN，Morton 排序与缓存 | 47.54 | 43.54 | 41.32 |
| RayTracedSPH，DXR 1.1 | 109.61 | 98.02 | 94.43 |
| GRANIT，OptiX 硬件 BVH | 139.29 | 122.79 | 113.51 |
| GRANIT，CUDA 软件 LBVH | 376.65 | 367.13 | 345.02 |

### 恢复单次遍历的收益

为区分缩小场景和恢复单次遍历的影响，用**同一份百万粒子快照**补测了之前的双遍方案。两组文件按快照 SHA-256、有效邻居总数与候选数匹配。对照数据见[单遍](results/one_million/single_pass.csv)和[双遍](results/one_million/two_pass.csv)。两组各自正序、倒序运行，先完成双遍，再测单遍。

| 时刻 | 单次遍历输出的候选对 | 硬件双遍 → 单遍 | 耗时降低 | 软件双遍 → 单遍 | 耗时降低 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第 7 步 | 557,749,590 | 169.61 → 139.29 | 17.88% | 582.71 → 376.65 | 35.36% |
| 第 50 步 | 500,337,396 | 151.85 → 122.79 | 19.14% | 575.87 → 367.13 | 36.25% |
| 第 200 步 | 475,177,211 | 144.35 → 113.51 | 21.36% | 540.43 → 345.02 | 36.16% |

单遍消除了第二次树遍历，但需要生成和读取粒子对缓冲。以第 200 步为例，硬件版配对查询为 74.15 ms，按行计数、前缀和及填表又用去 28.59 ms。软件版相应为 293.48 ms 和 40.61 ms。单遍与双遍 CSV 的 `count`、`scan`、`scatter` 阶段工作不同，比较收益时应看完整计算之和。

## 规模、内存和校验

- [小场景](../../assets/scene_1m.json)相对[默认场景](../../assets/scene_default.json)只将液块三轴终点从 0.8 调至 0.54。起点均为 0.091，间距 0.0045，半径 0.03，质量 0.00027，时间步 0.003，容器边长 1.6。粒子间距与物理参数相同，液体总体积和总质量随粒子数下降，后期轨迹不再和大场景相同。
- 首帧独立枚举格点偏移得到 1,146,062,736 条有效有向邻接，平均每粒子 1,146.06 项，最大 1,236 项。573,031,368 个无序对低于有符号 32 位上限。按 12 字节粒子对与每对两个 4 字节 ID 计算，两类数据净量合计约 10.67 GiB。实际占用还包含预留容量、树、其他工作区和粒子数据。
- 开启 `GSPH_GRANIT_SINGLE_PASS` 后，[OptiX](sph_backends.cmake) 保留上游 any-hit 的全局原子分配，[软件 LBVH](granit/lbvh.cmake) 直接包含上游原版查询内核，保留 warp 合并的粒子对写入。两者使用 GRANIT 的真实 12 字节 `ContactPair`、原版逐行计数与填充核、64 位前缀和。配对池初始预留 768,000,000 项。容量不足会重试或明确报错，本次统计拒绝任何发生重试的结果。
- 各程序接入本项目的密度、压力、黏性、表面张力和积分。RTNN 按完整半径查找，缓存调整到每粒子 4,096 项。首帧、三个回放点及两轮连续运行的末步均未溢出。该计数只报告各次运行最后一步。DXR 保持原生硬件 RayQuery。上述结果对应统一物理方程后的算法适配，不代表各上游项目独立应用程序的帧率。
- [逐粒子校验](results/one_million/audit.csv)覆盖第 1、7、50、200 步。两种 GRANIT 后端共 400 万行有效邻居数全部一致，单步位置分量最大绝对差不超过 1.20×10⁻⁷。DXR 在第 50、200 步分别有 16 和 12 行的计数不同，CPU 重算可由临界半径附近的 FP32 乘加顺序解释。检验统计逐粒子数量和物理状态，未逐项核对每个邻居 ID。
- 设备计时沿用[五方对照的方法](SPH_BACKENDS.md)。CUDA 用 CUPTI，OptiX 用同流事件，DXR 用 D3D12 硬件时间戳。只累计算法内核和设备命令，不计加载、初次分配、显式拷贝和清零、主机同步、回读、渲染、跨 API 交接、恢复快照及独立校验。重排、建树、生成邻域表和核内显存访问属于算法成本。每个对照均在同一台 RTX 5090 上串行执行，未锁定频率。

## 复现

在仓库根目录操作。源码版本、外部仓库位置及首次构建依赖见[构建说明](SPH_BACKENDS.md#复现)。测试机使用 CUDA 13.2.51、MSVC 19.44、Windows SDK 10.0.26100、`sm_120`。计时版需要 CUPTI。审计还需要 NumPy、SciPy。以下命令为两套程序使用不同构建目录，计算后端模拟连续 200 步，固定快照另行保存以便复用。输出 CSV 和快照使用新目录，已有结果不会被覆盖。

```powershell
$scene = 'assets/scene_1m.json'
$out = 'build/local-small/measurements'
$snaps = 'build/local-small/input'
$common = @('-DGSPH_BUILD_RTNN=ON','-DGSPH_BUILD_GRANIT=ON','-DGSPH_BUILD_DXR=ON')
cmake --preset local-headless -B build/local-tree @common -DGSPH_KERNEL_TIMING=OFF
cmake --build build/local-tree --config Release --target gsph -j 6
cmake --preset local-headless -B build/local-kernels @common -DGSPH_KERNEL_TIMING=ON -DGSPH_GRANIT_SINGLE_PASS=OFF
cmake --build build/local-kernels --config Release -j 6
cmake --preset local-headless -B build/local-small @common -DGSPH_KERNEL_TIMING=ON -DGSPH_GRANIT_SINGLE_PASS=ON
cmake --build build/local-small --config Release -j 6
ctest --test-dir build/local-small -C Release --output-on-failure --no-tests=error

$bench = 'comparison/rtnn/profile_sph.py'
python -B $bench --scene $scene --after 6 49 199 --rounds 2 --steps 4 --snapshot-dir $snaps --bin build/local-kernels/Release --modes granit granit_lbvh --csv "$out/two_pass.csv"
python -B $bench --scene $scene --after 6 49 199 --rounds 2 --steps 4 --snapshot-dir $snaps --reuse-snapshots --bin build/local-small/Release --cache 4096 --single-pass --csv "$out/single_pass.csv"
python -B comparison/rtnn/audit.py --scene $scene --bin build/local-small/Release --snapshot-dir $snaps --after 0 6 49 199 --csv "$out/audit.csv"
python -B comparison/rtnn/continuous_sph.py --scene $scene --frames 200 --rounds 2 --cache 4096 --csv "$out/continuous.csv"
python -B comparison/rtnn/summarize_small.py $out
```

未开启单遍编译开关时仍采用原来的节省显存方案。不要把 394 万粒子的默认场景交给强制单遍版，该场景的无序对数已超出上游计数范围。
