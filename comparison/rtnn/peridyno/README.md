# PeriDyno CUDA 邻域搜索与本项目 SPH

在本项目的高密度默认场景中，生产版 SMS/TRA 的完整一步比接入 PeriDyno 显式邻居表的版本快 **8.23 倍**。在 PeriDyno 示例的稀疏初始布局、相同计算域尺寸下，**PeriDyno 的显式邻居表版本快 6.07 倍**。缩小计算域后，后者的优势消失。两个实验分别暴露了生成大邻居表和扫描大量空网格的成本。

比较对象是 [PeriDyno 6bb01b4](https://github.com/peridyno/peridyno/tree/6bb01b4af32566d0f2a15e930e511481ade8c31f) 的 CUDA 搜索核接入本项目 SPH。使用同一套粒子状态、物理方程和积分器，上游原生 SISPH 迭代、碗形边界和渲染不在计时范围内。另有两项基于相同网格的本地无列表实验。

## 连续仿真

下表是 GPU ms/步。每种方式从相同初态独立运行 200 步，按正序、反序各一轮。每轮丢弃前 5 步，均值基于共 390 个测量步，括号内为两轮各自的均值。浮点累加顺序不同，长轨迹会逐渐分离。

| 方法 | [100 万粒子](../results/peridyno/continuous_1m.csv) | [默认 3,944,312 粒子](../results/peridyno/continuous_default.csv) |
| --- | ---: | ---: |
| 本项目生产版 | 3.425（3.327，3.524） | 15.317（15.517，15.117） |
| 本项目网格 + CSR | 19.397（19.350，19.444） | 89.368（91.170，87.567） |
| PeriDyno CSR | 30.001（30.005，29.998） | 126.030（128.292，123.767） |
| 直接累加实验 | 13.509（13.478，13.540） | 59.611（60.467，58.754） |
| 分块累加实验 | 6.996（6.929，7.063） | 25.211（25.529，24.893） |

主表中的 PeriDyno 路径都使用示例的 Morton 排序。另一个控制组固定采用本项目的粒子排序，数据见[各阶段汇总](../results/peridyno/summary.csv)中的 `*_micro`。百万粒子的分块累加实验使用微网格排序是 6.47 ms，使用 Morton 排序是 7.00 ms。默认场景连续仿真只用了 Morton 排序，固定输入回放则覆盖两种排序。

## 固定输入下的单步成本

每步从同一份 FP32 快照恢复所有位置、速度和估算速度，重新建网格和求解。百万场景第 7、50、200 步等权，默认场景为第 200 步。每个输入正反顺序各一轮，预热 5 步，密集场景每轮测 10 步，稀疏紧凑域每轮测 30 步，稀疏大域每轮测 20 步。

| 方法，GPU ms/步 | [百万粒子](../results/peridyno/replay_1m.csv) | [默认场景](../results/peridyno/replay_default.csv) | [稀疏，紧凑域](../results/peridyno/replay_sample.csv) | [稀疏，示例域尺寸](../results/peridyno/replay_domain.csv) |
| --- | ---: | ---: | ---: | ---: |
| 本项目生产版 | 3.219 | 15.294 | 0.980 | 8.140 |
| 本项目网格 + CSR | 18.789 | 89.957 | 1.474 | 8.590 |
| PeriDyno CSR | 29.424 | 128.075 | 1.357 | 1.341 |
| 直接累加实验 | 13.399 | 56.921 | 0.953 | 0.922 |
| 分块累加实验 | 7.261 | 24.892 | 1.254 | 1.273 |

### 密集场景的写表成本

默认场景的第 200 步有 **4,727,353,230** 条非自身有向邻接。单是 32 位邻居编号就占 18.91 GB。PeriDyno 的计数耗时 14.85 ms，第二次遍历并写表耗时 80.77 ms。

| 同样输出完整 CSR | 含排序、建索引、计数、前缀和、写表 | 密度和力 | 含积分的总耗时 |
| --- | ---: | ---: | ---: |
| 本项目网格 | 58.19 ms | 31.53 ms | 89.96 ms |
| PeriDyno 网格 | 96.41 ms | 31.44 ms | 128.08 ms |

输出同一份邻居表时，本项目网格快约 **1.66 倍**。生产版边遍历边计算，不写整张表，所以完整步快 **8.37 倍**。在 PeriDyno 网格上同样去掉邻居表并增加 warp 共享后，实验版只比生产版多用约 63% 时间。该实验也使用了本项目的分块思路，不能把它当作上游官方实现。

### 稀疏场景的空网格成本

[生成脚本](make_sample.py)重建示例的初始立方体，粒子间距 0.005，搜索半径 0.006，粒子数 101³，有向邻接 6,120,600，平均每粒子 5.94 个非自身邻居。为适配本项目零原点边界，点集经过精确平移，保持所有相对位移。两组都无初始墙面接触。示例域对照恢复场景的边长，不包含示例的绝对位置和碗形边界条件。

两组输入使用逐字节相同的粒子文件和相同的物理参数，只改变场景尺寸。PeriDyno 的动态网格取决于粒子包围盒，分格安全余量还随场景尺寸略变。两组中 PeriDyno CSR 用时分别为 1.357 和 1.341 ms。作为交叉检查，把大域的 Morton 排序切换成项目的微网格排序后，PeriDyno CSR 用时升到 7.996 ms。

| 本项目生产版 | 紧凑域 0.552³ | 示例域 2×1×2 |
| --- | ---: | ---: |
| 微网格数 | 49,836,032 | 1,192,310,528 |
| CUB 扫描，含扫描初始化 | 0.245 ms | 6.618 ms |
| 粗网格统计和任务估计 | 0.040 ms | 0.694 ms |
| 总准备时间 | 0.579 ms | 7.718 ms |
| 密度和力合计 | 0.370 ms | 0.385 ms |

[每步网格耗时](../results/peridyno/grid_costs.csv)表明，约 89% 的耗时增量来自两次前缀扫描。改进这类场景的优先方向是单独维护活跃粒子的索引范围，保留完整物理域和墙面约束，减少对空单元的扫描。

## 方法和改动

- [GL_ParticleFluid 示例](https://github.com/peridyno/peridyno/blob/6bb01b4af32566d0f2a15e930e511481ade8c31f/examples/Cuda/SPH/GL_ParticleFluid/main.cpp#L30-L55)开启 Morton 排序。[ParticleFluid](https://github.com/peridyno/peridyno/blob/6bb01b4af32566d0f2a15e930e511481ade8c31f/src/Dynamics/Cuda/ParticleSystem/ParticleFluid.cpp#L43-L95) 设置平滑长度倍数为 1.2，默认 SISPH 和黏性模块共享显式邻居表。[NeighborPointQuery](https://github.com/peridyno/peridyno/blob/6bb01b4af32566d0f2a15e930e511481ade8c31f/src/Topology/Cuda/Collision/NeighborPointQuery.h#L34-L45) 默认选择 UNIFORM，SizeLimit 为 0 表示动态完整列表。本次未使用固定邻居上限、BVH、八叉树或 RT Core。
- **PeriDyno CSR** 使用[上游建网格核](https://github.com/peridyno/peridyno/blob/6bb01b4af32566d0f2a15e930e511481ade8c31f/src/Topology/Cuda/Topology/GridHash.cu#L47-L139)及[上游计数和写表核](https://github.com/peridyno/peridyno/blob/6bb01b4af32566d0f2a15e930e511481ade8c31f/src/Topology/Cuda/Collision/NeighborPointQuery.cu#L80-L207)。每线程查询一个粒子，每块 64 线程，按原顺序两次遍历 27 个邻格。CSR 按粒子连续存储完整邻居编号。[构建脚本](backend.cmake)校验源文件摘要并只在构建目录提取和适配原核。
- [适配层](hash.cu)读取本项目 float4 中的 xyz。原版用 `norm() < h` 且包含自身，本测试统一使用 `1e-12f <= r² <= h²`，自身贡献单独加入。[原版总数和前缀和](https://github.com/peridyno/peridyno/blob/6bb01b4af32566d0f2a15e930e511481ade8c31f/src/Core/Backend/Cuda/Array/ArrayList.inl#L113-L144) 为 32 位，默认场景已超过范围，本次用 64 位行偏移和 32 位粒子编号。用持久 CUB 缓冲替换框架容器、扫描和归约，按需增长显存，省去已知总粒子数的重复归约。与本项目网格 CSR 共用[同一套物理核](../granit/gather.cu)。
- **FP32 分格修正**。三粒子回归用例中，一对距离略小于 h 的点会因取整分到相隔两格的位置。原先漏掉两个方向，修正后两者均能找到。只把候选网格的格宽由 h 改为 `h × (1 + 8 × FLT_EPSILON × (ceil(maxExtent/h) + 8))`，最终距离阈值保持不变。全部报告数据均使用修正版。[边界回归测试](../hiprt/validate.py)
- **直接累加**和**分块累加**是[两个本地实验](direct.cuh)。前者沿用同一网格和 27 格遍历，在访问邻居时直接计算密度和力。后者还让同一 warp 的粒子共享候选集合，按包围盒剔除，分批送入共享内存。两种都不写完整邻居表。
- [Morton 排序适配](morton.cu)保留[示例的量化步长 0.005](https://github.com/peridyno/peridyno/blob/6bb01b4af32566d0f2a15e930e511481ade8c31f/src/Dynamics/Cuda/ParticleSystem/ParticleFluid.cpp#L579-L590)，改用 CUB 排序并同步搬运所有活跃粒子字段。所有预排序均计时。

## 计时和校验

Windows，RTX 5090，驱动 610.88，CUDA 13.2.51，sm_120，VS2022 Release，无渲染。加总 CUPTI 记录的计算内核持续时间，计入边界归约、排序、建网格、搜索、写表、密度、力和积分。排除预热、校验、CPU 等待、快照恢复、文件读写和独立的 memcpy/memset。动态网格有 32 字节包围盒回读，CSR 有总长度回读。示例域尺寸下生产版每步还需清零约 4.77 GB 微网格偏移，单独提交的这次清零也未计入。表中时间仅表示 GPU 计算核，不能直接换算成端到端帧率。

计时和校验分开运行。排序前保存输入编号，按原始粒子顺序核对每行邻居数量及与顺序无关的 64 位编号指纹。六个 PeriDyno 组合在全部固定输入上相对本项目网格 CSR 均为零行不一致。指纹检验有碰撞可能。稀疏场景还逐行核对了独立 CPU 计数。单步坐标最大绝对差小于 1.20e-7，速度最大绝对差小于 9.30e-6。生产版用前四项状态校验和对照。直接与分块累加计时时不跟踪输入编号、不统计邻接数，计时 CSV 中对应列留空。

[百万核对](../results/peridyno/check_1m.csv) · [默认核对](../results/peridyno/check_default.csv) · [紧凑域核对](../results/peridyno/check_sample.csv) · [示例域尺寸核对](../results/peridyno/check_domain.csv)

## 构建和复现

以下命令固定使用当时的全域网格。项目现已默认开启[动态搜索网格](../ADAPTIVE_GRID.md)，复现实验时请保留 `GSPH_ADAPTIVE_GRID=OFF`。

在项目根目录使用本机 VS2022 / CUDA 13.2 预设和 Python + NumPy。需要 CUDA、CUPTI 和 jsoncpp，无需完整图形框架。默认场景仅邻居编号就需要约 18.9 GB，运行中邻居数和容量还会增长，测试显卡为 32 GB。

```powershell
# One-time checkout, without models and rendering assets.
git clone --filter=blob:none --sparse https://github.com/peridyno/peridyno.git build/references/peridyno
git -C build/references/peridyno sparse-checkout set src
git -C build/references/peridyno checkout 6bb01b4af32566d0f2a15e930e511481ade8c31f

cmake --preset local-headless -DGSPH_ADAPTIVE_GRID=OFF -B build/local-peri -DGSPH_BUILD_PERIDYNO=ON -DGSPH_BUILD_GRID_CSR=ON -DGSPH_KERNEL_TIMING=ON
cmake --build build/local-peri --config Release -j 6
ctest --test-dir build/local-peri -C Release --output-on-failure
python -B comparison/rtnn/peridyno/benchmark.py --out build/peri-repeat
```

仅复用本机已保存的固定输入可追加 `--million-snapshots build/local-small/snapshots --default-snapshots build/local-hiprt-clean/default-input`。每次使用一个新输出目录。新生成的状态可能受浮点累加顺序影响，固定输入 CSV 中保存了 SHA-256。

单独复现最有区分度的稀疏布局对照可使用以下命令。

```powershell
python -B comparison/rtnn/peridyno/make_sample.py build/peri-sample
foreach ($box in "sample","domain") {
    python -B comparison/rtnn/profile_sph.py --bin build/local-peri/Release --scene "build/peri-sample/$box.json" --initial-state build/peri-sample/sample.bin --rounds 2 --steps 20 --modes grid grid_csr peri_csr_morton peri_direct_morton peri_tiled_morton --csv "build/peri-$box.csv"
}
```

上游源码遵循 [Apache-2.0](https://github.com/peridyno/peridyno/blob/6bb01b4af32566d0f2a15e930e511481ade8c31f/LICENSE)，CUDA 核提取仅写入构建目录。
