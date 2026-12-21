# 默认 SPH 场景下的 RTNN 对照

[GPUOpen 无表方案的 OptiX 移植与计时](hiprt/README.md)单独比较了无表硬件遍历、RTNN 缓存与 SMS/TRA 网格，保留原有程序和配置。

新增的 [五种 GPU 邻域实现对照](SPH_BACKENDS.md) 包含 GRANIT OptiX、GRANIT CUDA LBVH、RayTracedSPH DXR、RTNN 和主项目混合网格。

单独跑原版 `optixNSearch -f samplepc.txt` 的结果见 [RTNN 自带点云的基础测试](basic/README.md)。该测试不包含 SPH。

在 RTX 5090 上用 394 万粒子连续模拟 200 帧，主项目网格版平均 **15.54 ms/帧**，使用逐查询缓存的 RTNN 适配版关闭首命中重排时为 **286.15 ms/帧**。按两轮平均耗时之比，网格版吞吐量为后者的 **18.41 倍**。单独输出邻居表时，结果对写入布局高度敏感。

## 实测结果

表中单位为每次迭代的毫秒数。两列 RTNN 结果均使用 Morton 排序，最后一列取该行耗时更短的 RTNN 配置。点击行名可查看逐轮 CSV。

| 工作负载 | 网格 SMS/TRA | RTNN 额外首命中重排 | RTNN 仅 Morton | 更快的一方及倍数 |
| --- | ---: | ---: | ---: | ---: |
| [连续 200 帧 SPH](results/sph200.csv) | 15.54 | 303.95 | 286.15 | 网格 18.41× |
| [连续 200 帧，交错缓存补测](results/sph200_transposed.csv) | 15.65 | 未测 | 387.04 | 网格 24.74× |
| [重放网格第 199 帧后的状态](results/replay_grid.csv) | 15.14 | 297.32 | 270.14 | 网格 17.84× |
| [重放 RTNN 第 199 帧后的状态](results/replay_morton.csv) | 15.11 | 296.99 | 269.90 | 网格 17.86× |
| [固定首帧，逐查询写出邻居表](results/frozen.csv) | 42.46 | 157.47 | 155.14 | 网格 3.65× |
| [固定首帧，交错写出邻居表](results/frozen_transposed.csv) | 738.61 | 209.91 | 216.17 | RTNN 3.52× |

主对照采用逐查询缓存。连续 200 帧每轮预热 5 帧，计时 195 帧，最后同步一次。两轮网格版为 15.4526、15.6258 ms/帧，RTNN 仅 Morton 为 286.026、286.267 ms/帧，加入首命中重排为 304.019、303.880 ms/帧。交错缓存补测独立重跑网格基准，网格算法不使用邻居表，布局开关只会改变整帧 RTNN 的实现。两轮样本用于检查运行顺序的影响，不能给出可靠的置信区间。

在这组整帧测试里，单靠 Morton 排序已经让空间相邻的查询靠近。额外首命中重排使平均帧时增加了 6.22%。整帧倍数还包括网格版在核内直接累加、RTNN 版写回与读取邻居表、超容量查询重查等实现差异。无法把整帧差距单独归因于 BVH 遍历或 RT 核性能。

### 相同初值和相同单步输入

逐查询缓存版和网格版从相同初值出发，独立演化。第 200 帧两轮的 ∑(1/ρ) 与网格版相对差分别为 0.96% 和 1.41%，三个坐标总和各自的相对差均在 0.50% 以内。两次网格运行的末帧校验值也不同。CSV 的 `weighted_position` 依赖存储下标，粒子排列不同，不能跨实现比较这一项。

重放实验各取一份网格版与 RTNN 仅 Morton 版运行 199 步后的快照。每份快照包含所有粒子的位置、速度与用于计算力的评估速度。三种配置在排序前读取完全相同的二进制数据和粒子排列，重复计算第 200 步。每步的输入重置在计时外完成，计时包含重建、物理计算、积分与步末同步。重放和固定首帧测试都为正序、倒序各 15 次，每轮去掉前 5 次。

两份快照上，各坐标总和及 ∑(1/ρ) 的单步相对差均小于 2.2×10⁻⁹。换用另一方的轨迹与粒子排列后，整帧快慢关系基本不变。这是聚合量检查，无法证明每个粒子长时间保持相同轨迹。

### 慢在哪一段

用第 199 步后的同一份网格快照重复执行第 200 步。[分段记录](results/stages199.csv) 取两轮 CUDA event 均值，每轮头 5 次记录分段，后 5 次另计整步墙钟时间。计时区间和记录手段不同，各列相加不会严格等于墙钟。快照与上表独立生成，不能直接拼接两批计时。

| 实现 | 排序与建索引 ms | 密度 ms | 力 ms | 整步墙钟 ms |
| --- | ---: | ---: | ---: | ---: |
| SMS/TRA 网格 | 0.69 | 4.39 | 10.26 | 15.13 |
| RTNN 仅 Morton，复用邻居 | 4.56 | 184.29 | 89.83 | 278.22 |
| RTNN 仅 Morton，两次遍历 | 4.63 | 168.46 | 215.62 | 386.94 |
| RTNN 加首命中，复用邻居 | 5.19 | 191.32 | 104.48 | 301.16 |

密度阶段占 Morton 缓存版 GPU 计时约 66%。关掉整张邻居表，密度仍要 168.46 ms，力阶段还需要再次遍历。每个粒子都是一个查询，射线穿过重叠的 AABB 后，球内判定和 SPH 累加要执行自定义相交程序。主程序的 SMS warp 会把多个粒子共用的候选点分批装入共享内存，直接在核内累加，避免存取整张表。仅首帧的 46.49 亿个有效 ID 写一次就有 18.60 GB 的逻辑数据量，实际 DRAM 流量还受缓存和访存方式影响。

[第 8 步的回放](results/stages7.csv) 没有缓存溢出，RTNN 缓存版密度和力分别为 156.01 和 26.72 ms，网格版为 4.14 和 9.52 ms。早期与晚期的粒子分布不同，不能将两个步骤的时间差全部算作重查开销。

[力阶段单独计时](results/probes/force.csv) 使用另一份第 199 步末的网格快照，向相同输入分别提供 1,280 和 1,536 项缓存。两版均找到 4,733,652,970 个有向邻居。小缓存要重查 48.65% 的粒子，CUDA 缓存行耗时 10.04 ms，OptiX 重查耗时 153.32 ms。大缓存要重查 14.72%，两段分别为 22.80 和 65.71 ms。每轮记录 10 次，取后 5 次，第二轮反序并对两轮取均值。这项诊断会在力阶段同步，不纳入整帧测速。

### 用 RTNN 原版搜索程序交叉检查

[首帧诊断](results/probes/reference.csv) 直接编译参考仓库的 `camera.cu` 和 `geometry.cu`，调用 `__raygen__radius`、`__intersection__sphere_radius` 和 `__anyhit__terminateRay`。在同一份 Morton 点序、同一棵已建好的 BVH 上，仅改变 K。每轮先预热 2 次，再用 CUDA event 计时 10 次，第二轮反序。两轮均值如下。

| 查询程序 | 输出 | 单次耗时 |
| --- | ---: | ---: |
| 原版 K = 50，到限即停 | 197,215,600 项，含自身 | 15.30 ms |
| 原版 K = 1,280，所有查询均未触顶 | 4,652,730,752 项，含自身 | 158.47 ms |
| 自定义完整遍历，仅统计调用和有效邻居 | 4,648,786,440 项，不含自身 | 127.54 ms |

原版全邻域比只取 50 项耗时高 **10.36 倍**。原版会包含自己，扣掉 3,944,312 个自身命中，恰好与几何核验结果一致。计数程序实测自定义相交程序被调用 8,714,660,199 次，平均每个粒子约 2,209 次，约 53.34% 通过 SPH 距离判定。计数程序也有指令开销，与原版输出程序不同，二者差值不能精确等同于写表时间。

原版按 32 位 `queryIdx * limit` 寻址。为避免越界，所有模式均分两批查询，各自访问完整的点集，第二批从新的输出基址开始。诊断共用适配版的加速结构、编译环境和常驻缓冲，不含建树、首命中、分区、数据回读或 SPH。它隔离了原始设备搜索程序的开销。**K = 50 只能作为诊断**，会截断每一个粒子的邻域，不能放进全邻域 SPH 的公平对照。

论文[第 3.2 节](https://horizon-lab.org/pubs/ppopp22.pdf#page=6)讨论了 AABB 覆盖与相交程序调用的关系，[第 6.4 节图 14](https://horizon-lab.org/pubs/ppopp22.pdf#page=11)显示 K 会影响相对加速。该图使用的硬件、点集、基线与本项目不同。文中对较大 K 的分区合并分析也不能直接套用到此处的单一全半径 BVH。

## 让两种方法处理同一个问题

两边读同一份 [scene_default.json](../../assets/scene_default.json)，用同一个 `FluidLattice` 按 FP32 逐次加法生成初始粒子，复用 `initializeSPHParameters` 计算常量。本次场景文件的 SHA-256 为 `23b3af9c211cd6e91d82ab07e1961f5cf759f941a739917dce0197c57912b87e`。

| 设置 | 两边共用的值 |
| --- | --- |
| 初始液块 | 三轴均为 [0.091, 0.8)，初速度零，158³ = 3,944,312 个粒子 |
| 世界边长、半径、间距 | 1.6，h = 0.03，0.15h = 0.0045 |
| 时间步、质量、静止密度 | 0.003，0.00027，1000 |
| 气体常数、黏度、重力 | 1，6.5，(0, −9.8, 0) |
| 表面法向阈值、表面张力系数、墙面阻尼参数 | 0.1，0.2，−0.5 |
| 邻域 | 1e−12 ≤ r² ≤ h²，密度自项单独计一次，重合点按主程序的阈值过滤 |

RTNN 按相同公式计算密度、压强、黏性与表面张力，`position_d.w` 保存密度倒数。两边调用同一份 `advance` 和 `knIntegrateVelocityE`，包括墙面碰撞、加速度和速度限制。邻居的访问顺序与 FP32 归约顺序会变化。

### 与论文和参考代码的对应关系

参考 Yuhao Zhu 的 [PPoPP 2022 论文](https://horizon-lab.org/pubs/ppopp22.pdf) 和 [RTNN 源码 5532e70](https://github.com/horizon-research/rtnn/tree/5532e7031d0c8268ffa555972f074f8882b379b5)。这是面向本项目的 RTNN 半径搜索适配，未改动独立参考仓库。没有直接运行原仓库的点云命令行程序，也没有复现论文的硬件、数据集或其加速比。

- [第 2.1、3.1 节](https://horizon-lab.org/pubs/ppopp22.pdf#page=4) 的固定半径搜索映射到 OptiX。每个粒子同时作为点和查询。直接编译参考仓库的 `aabb.cu`，使用其 `helper_mortonCode.h` 和 OptiX 7.1 头文件。[rtnn_device.cu](rtnn_device.cu) 和 [optix_host.cpp](optix_host.cpp) 根据原仓库的 `camera.cu`、`geometry.cu` 和 `optix.cpp` 适配。每一帧都重排粒子、生成包围盒、构建 BVH。沿 +x 发极短射线，先以 1.0001h 的 AABB 保守筛选，再按原半径做球内测试。适配版使用预分配的构建缓冲与 `PREFER_FAST_TRACE`，没有每步压缩 BVH。
- [第 4 节和 Listing 2](https://horizon-lab.org/pubs/ppopp22.pdf#page=6) 的首命中重排计入总耗时。两版都使用 h/8 的 Morton 编码与 CUB 排序。`first_hit_list` 额外发一条首命中射线，按已排序的图元 ID 排列真实查询。`morton_list` 跳过额外重排。首命中只决定顺序。
- [第 5 节](https://horizon-lab.org/pubs/ppopp22.pdf#page=7) 可利用已满足的 K 限制缩小查询范围。参考仓库默认 K = 50，默认场景首帧每粒子有 210–1,236 个有效邻居，平均约 1,178.61 个。保留前 50 个会遗漏真实作用力。因此这里统一用完整半径和单个 BVH，不按 K 早停、不缩径分区、不做近似 KNN。
- [第 6 节及图 12](https://horizon-lab.org/pubs/ppopp22.pdf#page=10) 区分构建、调度、查询和传输。本项目两边的粒子与邻域结果常驻 GPU，其后续消费者也是 GPU。计入每帧排序、建表或建树、首命中调度、搜索及真正执行的物理工作。初始化、OptiX JIT、渲染、基准结束后的回读和校验都在计时区间外。

### 整帧与显式邻居表的区别

- 完整 SPH 允许各自采用适合的实现。主程序在密度、力核中直接遍历网格。RTNN 在密度遍历时缓存邻居 ID。逐查询布局的力计算由一个 CUDA warp 负责一行，交错布局中每个线程负责一行。缓存 1,536 项只是存储预算，每行超出容量时，密度照常处理所有邻居，力阶段完全跳过该行缓存并由 OptiX 重查整行。最后一帧 573,840 行需要重查，占 14.55%，这笔耗时已计入。该比例仅描述本次逐查询缓存版的末帧。
- 为每个粒子预留 1,536 项，缓存本身约占 22.57 GiB，固定输入的 1,280 项输出约占 18.81 GiB，均需额外的粒子、索引和运行时显存。选 `morton_two_traces` 或 `first_hit_two_traces` 可省去整张表，每步用两次完整遍历。不要把分配容量解读成实际邻居数。
- 静态测试要求双方都写出所有邻居 ID 与数量，只测重建与查询，结果保留在 GPU 上。默认每个查询一行，与 RTNN 的原始逻辑布局一致。两个实现都使用 64 位地址偏移和每组 4 个 ID 的向量写入。`--transposed` 改为以 32 条查询为一组交错存放。不同布局的写入代价足以改变快慢顺序，不能把这个测试外推成通用的遍历速度。
- 每次静态试验结束后，遍历最后一次输出的每个 ID，验证索引、半径、相对偏移无重复、查询排列和容量。独立枚举整数偏移 (x, y, z)，对 1 ≤ x²+y²+z² ≤ 44 累加 (158−|x|)(158−|y|)(158−|z|)，得到 **4,648,786,440** 个有向邻居。所有静态试验均通过，计数超过 32 位无符号上限。

## 复现

测试机使用 Windows、RTX 5090 32 GB、驱动 610.88、CUDA 13.2.51、MSVC 19.44、`sm_120`。主项目基于 `f81c4a15`，对照开关 `GSPH_BUILD_RTNN` 默认关闭。两边均为无渲染 Release，CUDA 使用 fast math，常规目标开启 IPO 与设备 LTO。OptiX 的设备程序以 PTX 单独编译，由驱动加载。没有锁定 GPU 频率。

在仓库根目录准备好 `reference/rtnn`，或配置时用 `-DRTNN_ROOT=...` 指定同一版本源码。构建依赖沿用主项目的 VS2022 和 vcpkg 设置。使用共享预设时需先设置 `CUDA_PATH`、`VCPKG_ROOT`。本机也可把下列配置命令中的 `vs2022-headless` 换为 `local-headless`。保留构建目录内的 `comparison/rtnn/rtnn.ptx`。

```powershell
cmake --preset vs2022-headless -B build/local-rtnn -DGSPH_BUILD_RTNN=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/local-rtnn --config Release -j 8
ctest --test-dir build/local-rtnn -C Release --output-on-failure --no-tests=error

python comparison/rtnn/compare.py --frames 200 --repeats 2 --csv build/local-rtnn/sph200.csv
python comparison/rtnn/compare.py --transposed --frames 200 --repeats 2 --modes grid morton_list --csv build/local-rtnn/sph200_transposed.csv
python comparison/rtnn/compare.py --frozen --frames 15 --repeats 2 --csv build/local-rtnn/frozen.csv
python comparison/rtnn/compare.py --frozen --transposed --frames 15 --repeats 2 --csv build/local-rtnn/frozen_transposed.csv
python comparison/rtnn/compare.py --replay-after 199 --source grid --frames 15 --repeats 2 --csv build/local-rtnn/replay_grid.csv
python comparison/rtnn/compare.py --replay-after 199 --source morton_list --frames 15 --repeats 2 --csv build/local-rtnn/replay_morton.csv
```

[compare.py](compare.py) 用绝对路径指定同一份默认场景，串行启动新进程，每轮反转顺序，以各轮平均毫秒数之比计算倍数。CSV 目标必须是新文件。`--bin` 可改可执行文件目录。`--modes grid first_hit_two_traces morton_two_traces` 可运行不分配邻居表的整帧对照。直接运行 `gsph_rtnn.exe` 默认开启首命中、关闭缓存，可通过 `GSPH_RTNN_FIRST_HIT` 与 `GSPH_RTNN_CACHE` 指定。

[validate.py](validate.py) 和主项目测试一起覆盖 CPU 密度参考、重合点、边界、稀疏与稠密混合、超出 96 项的小缓存精确回退、多步压力和黏性。固定首帧的大规模邻居检查由 `--frozen` 触发，不要求日常 CTest 分配大表。

### 复现瓶颈诊断

```powershell
python comparison/rtnn/compare.py --stages --frames 10 --repeats 2 --replay-after 199 --modes grid morton_list morton_two_traces first_hit_list --csv build/local-rtnn/stages199.csv
python comparison/rtnn/compare.py --stages --frames 10 --repeats 2 --replay-after 7 --modes grid morton_list morton_two_traces --csv build/local-rtnn/stages7.csv
cmake --preset vs2022-headless -B build/local-rtnn-probe -DGSPH_BUILD_RTNN=ON -DGSPH_BUILD_RTNN_PROBE=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/local-rtnn-probe --config Release --target gsph_rtnn -j 8
python -B comparison/rtnn/diagnose.py --out build/local-rtnn-probe/measurements
```

[diagnose.py](diagnose.py) 使用上方两个构建目录，先跑默认首帧的搜索程序，再生成共享快照测力计算。请使用新输出目录。诊断版才编译原始搜索程序，原版未调用的 KNN 入口使用 CUDA 13 兼容的两个内建函数别名。诊断运行包含额外同步和输出校验，只读取专用计时值。主表的整帧计时来自未开启诊断的程序。

[预试数据](results/pilot/) 仅用于选择正式配置。其中 `transposed_*` 文件为早期交错布局，原始 workload 列尚未标记布局。`query_major15.csv` 为合并邻居写入代码前的逐查询试跑。50 帧预试中，Morton 加缓存为 277.82 ms/帧，两次遍历为 299.71 ms/帧。预试与正式计时分开统计。
