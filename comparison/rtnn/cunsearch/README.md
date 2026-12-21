# GPU SPH 邻域搜索对照

在 RTX 5090 上，生产版 SMS/TRA 边遍历边求密度和力，避免向显存写出完整邻居表。要判断优势来自哪里，需分别比较完整 SPH 步、生成同一份邻居表，以及只计邻居数量的阶段。这里的三种搜索都用 CUDA 核执行，不调用 RT Core。

## 连续仿真

单位为 GPU ms/步。每次从相同场景重新初始化，跑 200 步，丢弃前 5 步，按正序、逆序交替启动独立进程。百万场景每种方法 4 轮共 780 步，默认场景 2 轮共 390 步。表中给出各轮均值的算术平均，倍数是对应方法的耗时除以生产版耗时。

| 方法 | 100 万粒子 | 耗时倍数 | 默认 3,944,312 粒子 | 耗时倍数 |
| --- | ---: | ---: | ---: | ---: |
| 生产版 SMS/TRA | **3.725** | 1.00× | **16.056** | 1.00× |
| 网格 + CSR | 22.126 | 5.94× | 94.561 | 5.89× |
| cuNSearch + CSR | 25.588 | **6.87×** | 110.177 | **6.86×** |
| CUDA 八叉树 + CSR | 21.940 | 5.89× | 88.797 | 5.53× |

[各轮百万数据](../results/cunsearch/ordered_continuous_1m.csv) · [各轮默认场景数据](../results/cunsearch/ordered_continuous_default.csv) · [总表与轮间范围](../results/cunsearch/summary.csv)

主测对三种显式邻居表都采用生产版的微网格物理排序。网格直接利用排序结果，另外两种方法仍各自构建索引。排序、转换、索引和写表均计时。对照组保留原输入顺序，百万粒子两轮中 cuNSearch 为 38.97 ms，CUDA 八叉树为 39.76 ms。物理排序显著改善了密度和力核的访存局部性。[保留原序的逐轮数据](../results/cunsearch/continuous_1m.csv)

默认场景的两轮中，生产版分别为 16.503 和 15.609 ms，cuNSearch 分别为 113.695 和 106.659 ms。两个配对加速比分别为 6.89× 和 6.83×。只看生成完整邻居表的耗时，网格、cuNSearch 和 CUDA 八叉树分别为 61.24、76.31、51.32 ms。

连续模拟中各方法的 FP32 累加次序不同，后续状态会逐渐分开。CSV 的 `directed_neighbors` 是最后一步的数量。判定搜索结果是否一致以同一份输入的单步回放为准。

## 同一份粒子状态

每次回放都恢复粒子位置、速度和估算速度的原始 FP32 数组，快照取自生产版跑完第 6、49、199 步后的状态。每个方法都重新建立索引和计算物理。小场景用 GPUOpen 示例的初始粒子布局与参数，所有方法都执行本项目的 SPH 方程。

| 固定输入 | 每种方法测量步数 | 生产网格 | 网格 + CSR | cuNSearch + CSR | CUDA 八叉树 + CSR |
| --- | ---: | ---: | ---: | ---: | ---: |
| [百万粒子第 7、50、200 步](../results/cunsearch/ordered_replay_1m.csv) | 3 × 2 × 15 | 3.21 | 18.60 | 21.93 | 18.50 |
| [默认场景第 200 步](../results/cunsearch/ordered_replay_default.csv) | 4 × 10 | 15.43 | 91.84 | 117.22 | 97.59 |
| [131,072 粒子稀疏样例首步](../results/cunsearch/ordered_replay_sample.csv) | 4 × 40 | 0.085 | 0.152 | 0.246 | 0.397 |

表中保留全部测量步。Windows 桌面负载和频率会影响内核持续时间，默认场景固定回放的波动尤其明显，四轮中 cuNSearch 为 101.95–139.35 ms，生产网格为 14.69–17.34 ms。请不要用几百分点的差异断言严格排名。低邻居数样例中每粒子只有约 17.4 个邻居，生产版与 cuNSearch 的完整步差距缩小到约 2.91 倍。

### 只比较相同输出

CSR 是按粒子紧密排列的邻居编号数组，另有一张行偏移表定位每个粒子的邻居。三种方法都输出完整有向邻接，使用相同的 64 位行偏移、32 位编号和[每行一个 warp 的物理核](../granit/gather.cu)。下表使用百万粒子的三个相同输入，单位为 ms。前两列为累计时间，第三列单列第二次遍历和写表的时间。

| 方法 | 排序、建索引至计数完成 | 至完整 CSR 可用 | 其中遍历写表 | 密度、力和积分 | 完整步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 网格 | 0.90 | 12.12 | 11.22 | 6.48 | 18.60 |
| cuNSearch | 2.59 | 15.37 | 12.78 | 6.56 | 21.93 |
| CUDA 八叉树 | 2.10 | 11.27 | 9.17 | 7.22 | 18.50 |

网格计数最快。生成完整表时，八叉树原型用时最短，网格相对 cuNSearch 的加速比约为 **1.27×**。若双方都先产出 CSR 再执行同一套物理核，网格对 cuNSearch 只有 **1.18×**。生产版对 cuNSearch 的 **6.83×** 是整体求解路径的优势，包含避免显式写表、读表以及不同的物理核调度。默认场景第 200 步有 4,727,353,230 条有向邻接，仅编号即占 18.91 GB，另外两次物理遍历还要读这些编号。

## 对象和适配

- [SPlisHSPlasH 的依赖配置](https://github.com/InteractiveComputerGraphics/SPlisHSPlasH/blob/043c373094728d599f4b3999a043fe6520bae662/CMake/NeighborhoodSearch.cmake#L3-L29) 固定了 [每粒子上限为 70 的旧 cuNSearch](https://github.com/InteractiveComputerGraphics/cuNSearch/blob/aba3da18cb4f45cd05d729465d1725891ffc33da/src/cuNSearchKernels.cuh#L6)。百万场景首帧平均约 1,146 个非自身邻居，直接使用旧库会截断。
- `gsph_cunsearch` 使用 [cuNSearch 9575b42](https://github.com/InteractiveComputerGraphics/cuNSearch/tree/9575b429e4f51ff2b706f09ef062681247799089) 的 GPU 稀疏网格、Morton 排序、计数和写表。使用 `find_neighbors_device` 和 `device_neighbor_list`，关闭主机邻居表。库仍有边界、活跃格数和总长度的少量回读。仅在构建目录的副本上[适配](library.cmake)距离判据、64 位前缀和及分配增长策略，插入计时标记。独立库以 FP32、sm_120、fast math 编译，主项目启用设备 LTO，独立库按上游分开编译。未计时 SPlisHSPlasH 整个应用。
- `gsph_treens_cuda` 是[独立 CUDA 原型](tree.cu)，参考 [TreeNSearch](https://github.com/InteractiveComputerGraphics/TreeNSearch/tree/61cf111f65c01f1d71fb5023ac72ce6bb0e8d6f9) 的自适应八叉树。叶阈值 1,000，最小单元边长 1.5h，最多每轴 1,024 个单元。原型按 Morton 区间精确计数分裂，以 warp 包围盒按需遍历相邻叶来找候选。上游 CPU 版用估算和递归复制边界单元。此列仅代表该 CUDA 原型。
- `gsph_grid_csr` 复用生产排序和 SMS/TRA 调度，分两次遍历计数、填表，中间用 CUB 算前缀和。生产版 `gsph` 保留原有即时累加路径，默认构建关闭所有比较选项。

## 校验和计时

1. 统一 FP32 条件 `1e-12f <= r² <= h²`，自身密度项单独加入。用相同 SPH 系数、时间步长、限幅、边界和积分器。小型测试覆盖重合、半径内外、恰好等于半径、近零、压力、黏性、墙面以及非对称运动。
2. 单独跑校验，先恢复每个粒子的原始编号，再按输入编号比较每行计数和无序 64 位邻居编号指纹。五组输入里两种布局均无差异，三种 CSR 方法间的单步坐标最大绝对差不超过 1.20e-7。指纹检验存在碰撞可能。生产版用前四项状态校验和与这些方法对照。[百万](../results/cunsearch/ordered_check_1m.csv) · [默认](../results/cunsearch/ordered_check_default.csv) · [稀疏](../results/cunsearch/ordered_check_sample.csv)
3. [官方 CPU TreeNSearch](cpu_oracle/README.md) 只用于正确性核对。百万粒子第 7、50、200 步的计数分别有 0、28、16 行差一个邻居。直接按原始坐标复算，44 行差异都能用 CPU 逐项舍入与 GPU 融合乘加在外半径处的差别解释。[边界复算](../results/cunsearch/cpu_boundary.csv)
4. Windows、RTX 5090、驱动 610.88、CUDA 13.2.51、VS2022 Release、无渲染。只加总 CUPTI 记录的计算内核持续时间。剔除前五步、标记核、初始化和扩容自动清零、CPU 等待、拷贝、快照恢复、结果校验及文件 I/O。算法实际需要的哈希表填充、CUB 和写邻居核计入。纯内核统计没有包含单独提交的 CUDA memcpy/memset 活动。CSV 中 `profiled_wall_mean_ms` 只作诊断。
5. 在独立的百万粒子第 100 步快照上，固定计数每查询 1 线程，测试写表每查询 1、2、4、8、16、32 个线程。两轮各 15 次，平均完整步分别为 35.08、32.54、31.67、34.33、45.52、44.92 ms。保留上游默认的 4 线程。[逐次记录](../results/cunsearch/sweep.csv)

## 构建和复现

以下命令固定使用当时的全域网格。项目现已默认开启[动态搜索网格](../ADAPTIVE_GRID.md)，复现实验时请保留 `GSPH_ADAPTIVE_GRID=OFF`。

在项目根目录运行。需要原有 CUDA、CMake、jsoncpp 和本地预设，计时还需 CUPTI，校验脚本需要 NumPy。CUDA 对照不需要 OptiX、RTNN 或 SPlisHSPlasH。默认场景的显式邻居表需要大显存，本机使用 32 GB 显卡。

```powershell
# Clone once. Keep the original checkout unmodified.
git clone https://github.com/InteractiveComputerGraphics/cuNSearch.git build/references/cuNSearch
git -C build/references/cuNSearch checkout 9575b429e4f51ff2b706f09ef062681247799089

cmake --preset local-headless -DGSPH_ADAPTIVE_GRID=OFF -B build/local-cun -DGSPH_BUILD_CUNSEARCH=ON -DGSPH_BUILD_TREENS_CUDA=ON -DGSPH_BUILD_GRID_CSR=ON -DGSPH_KERNEL_TIMING=ON
cmake --build build/local-cun --config Release -j 6
ctest --test-dir build/local-cun -C Release --output-on-failure

# New output directory. Generate inputs, audit and measure the two layouts.
python -B comparison/rtnn/cunsearch/benchmark.py --out build/cun-repeat
```

本机已保存的输入和 CPU 计数可以直接复用。复跑时选新目录，保持已有结果不变。重新生成的浮点轨迹可能因网格的原子排序改变，比较时请核对每个 CSV 的 SHA-256。

```powershell
python -B comparison/rtnn/cunsearch/benchmark.py --out build/cun-fixed --million-snapshots build/local-small/snapshots --default-snapshots build/local-hiprt-clean/default-input --cpu build/tree-oracle

# Shorter run with one million particles only.
python -B comparison/rtnn/continuous_sph.py --bin build/local-cun/Release --frames 200 --rounds 4 --modes grid grid_csr cunsearch_sorted treens_cuda_sorted --csv build/cun-1m.csv
```

只需核对分组配置时，可反复以 `-DCUNSEARCH_QUERY_GROUP=N` 配置另一个构建目录，编译目标 `gsph_cunsearch`，将各组可执行文件和依赖 DLL 放在 `build/cun-sweep/N/Release`。组 4 读取主构建目录。`sweep.py` 会检查 CUPTI 中实际模板参数和输出状态。

```powershell
$env:GSPH_CAPTURE = "$PWD/build/cun-sweep/after99.bin"
build/local-cun/Release/gsph.exe --scene assets/scene_1m.json --benchmark 99
Remove-Item Env:GSPH_CAPTURE
python -B comparison/rtnn/cunsearch/sweep.py --snapshot build/cun-sweep/after99.bin --csv build/cun-sweep-repeat.csv
```
