# 默认 SPH 场景的五种 GPU 邻域实现

[百万粒子场景对照](ONE_MILLION.md)使用独立小场景，恢复了 GRANIT 的单次树遍历和上游粒子对缓冲，并在相同快照上对照了双遍方案。

**同一份第 200 步输入，GRANIT 硬件 BVH 计算耗时 725.74 ms，CUDA 软件 LBVH 为 3,033.64 ms。** 硬件版吞吐量是软件版的 4.18 倍。差距集中在生成邻接表的两次遍历。前者为适配本机显存而增加的计数遍历，后者同时进行遍历和写入。两个后端都采用这套适配，不能将结果外推为未经改动的 GRANIT 性能。

## 仅统计 GPU 计算，每步毫秒数

| 方案 | 第 7 步 | 第 50 步 | 第 200 步 |
| --- | ---: | ---: | ---: |
| 本项目 SMS/TRA | 13.84 | 13.02 | 14.29 |
| RTNN，Morton 排序和缓存 | 184.24 | 214.94 | 264.28 |
| RayTracedSPH，DXR 1.1 | 447.49 | 418.60 | 511.91 |
| GRANIT，OptiX 硬件 BVH | 644.81 | 601.31 | 725.74 |
| GRANIT，CUDA 软件 LBVH | 2,662.82 | 2,339.47 | 3,033.64 |
| 软件 LBVH 耗时 ÷ 硬件 BVH 耗时 | 4.13× | 3.89× | 4.18× |

所有数字是同一步、同一输入的 8 次 GPU 计算均值。检查点分别代表早期、中期与后期，未将它们拼成连续 200 帧的均值。

## 第 200 步的计算明细

| 方法 | 索引准备、排序及建树 | 配对计数 | 前缀和 | 遍历写表 | 密度 | 力 | 积分 | 合计 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 本项目 SMS/TRA | 0.432 | — | — | — | 3.950 | 9.679 | 0.229 | **14.29** |
| RTNN | 4.431 | — | — | — | 174.769 | 84.801 | 0.275 | **264.28** |
| RayTracedSPH DXR | 3.959 | — | — | — | 238.280 | 269.412 | 0.261 | **511.91** |
| GRANIT OptiX 硬件 BVH | 3.979 | 320.551 | 0.030 | 351.520 | 14.704 | 34.746 | 0.210 | **725.74** |
| GRANIT CUDA 软件 LBVH | 1.359 | 1,436.629 | 0.030 | 1,534.994 | 18.025 | 42.385 | 0.216 | **3,033.64** |

“—”表示该方法没有对应的独立粒子对生成阶段。网格内部扫描计在索引准备里。RTNN 在密度阶段生成缓存，力阶段包括缓存行计算和溢出重查。DXR 在密度和力阶段分别直接遍历。

两个 GRANIT 版本每次各生成 **4,728,600,694 条候选边**，过滤后为 4,728,588,496 条有效有向邻接。每遍扫描接受约 23.64 亿个无序候选对，每对给两个端点各执行一次行计数原子操作，两次遍历合计约 **94.57 亿次行计数原子操作**，第二遍还要写出约 18.91 GB 的邻居 ID。硬件与软件的两次遍历合计分别占 92.60% 和 97.96%。即使只看第一遍计数，耗时仍分别为 320.55 和 1,436.63 ms，这部分包含遍历、距离判断和端点计数。

软件版显式执行栈遍历。`cuobjdump -res-usage` 显示 CUDA `sph_find_pairs_kernel` 使用 40 个寄存器和每线程 512 字节栈，与上游 128 个 32 位栈项吻合。硬件版由 OptiX 遍历。树形、内存访问和原子冲突也不同，不能将全部差距归因于某一条指令。

### 旧计时哪里有问题

之前用 CUDA 事件跨 D3D12 队列作分段会把部分工作归错阶段。新采集的第 200 步第一轮，同一批 5 次预热中 CUDA 事件显示准备阶段 41.19 ms，D3D12 包围盒与建树命令实际均值为 4.02 ms。因此跨 API 的旧分段不再作为计算明细。

同一次正式测量中，硬件 BVH 与软件 LBVH 的墙钟均值分别为 726.03 和 3,034.03 ms。改用 GPU 计算口径减少约 0.29 和 0.39 ms，无法解释秒级差距。这里的对照只用于检验计时，主表不使用墙钟时长。

[旧连续测试](results/fourway/sph200.csv)、[旧软件 LBVH 测试](results/fourway/lbvh200.csv)和[旧回放](results/fourway/replay_five.csv)保留用于核查。改用 GPU 口径时停止了原定的软件 LBVH 第二轮墙钟测试，已完成的一轮保留。旧记录中两种 GRANIT 都是 20 次完全重建、179 次 refit、1 次复用，说明此场景和余量下复用次数很少。两次独立仿真的末帧不能视作逐粒子相同的输入。

## 计算口径与核对办法

在同一台 RTX 5090 上，从网格版连续运行 6、49、199 步后分别保存位置、速度、评估速度。每个检查点的五种方法读入相同的快照并计算下一步。每种方法预热 5 次，正式记录 4 次，第二轮反转执行顺序，总计每个检查点每种实现 8 个样本。所有方法每次都重新建索引。两个 GRANIT 版本关闭跨步复用，skin=0。此处比较的是三个确定状态的一步计算成本，不能当成 200 步连续仿真的均值。

- **CUDA。** [CUPTI 采集器](gpu_timing.cpp) 只读取 `CONCURRENT_KERNEL` 活动的设备起止时间。前后两个标记内核只用于给执行记录归类，标记自身及提交间隙都不累计。拒绝丢失活动或意外重叠的记录。
- **OptiX。** 本机 CUPTI 不列出 OptiX 内部的建树和射线程序。使用[同一流 CUDA 事件](optix_host.cpp)紧贴 `optixAccelBuild` 与 `optixLaunch` 的前后记录，上传参数后才开始计时。这部分是设备命令区间，可能包含极少量提交间隙，未将其说成内部每个子核的精确时长。
- **DXR。** [D3D12 时间戳](dxr/dxr.cpp)分别包围包围盒生成、BLAS、TLAS、密度、力五个命令，在队列外读取计数器并换算为毫秒。CUDA 只补入积分内核。跨 API 的数据交换、发布内核和 fence 等待均排除。
- **纳入**算法需要的 GPU 数据整理、排序、建树、邻域生成、前缀和、密度、力及积分。**排除**进程与设备初始化、JIT、分配、显式内存复制和清零、CPU 等待、快照恢复、输出读回、渲染、计时标记和独立校验核。内核内部处理算法数据、产生输出、访问显存和等待内存的成本仍属于该内核。GRANIT 两次遍历是为本场景适配所需的计算，下面分列两次的时间。
- 数据来源为[早期和中期](results/fourway/gpu_early.csv)、[后期](results/fourway/gpu199.csv)、[汇总](results/fourway/gpu_summary.csv)。`total` 只对计算项求和，`excluded` 为单独排除的辅助内核，`profiled_wall_mean_ms` 为同次进程 4 个样本的同步墙钟均值，后两者均不加进总数。完整内核名及纳秒记录由脚本保存在构建目录的 `profiles` 下。

## 相同输入的正确性校验

[逐粒子结果](results/fourway/audit.csv) 使用默认初态和网格独立推进 49、199 步的两份快照。每个时刻只从共同输入算一步，三种后端都维持输入粒子的下标。两个 GRANIT 版本在三个时刻合计 11,832,936 行的**有效邻居数量全部一致**。这项检查没有对所有行逐个比较邻居 ID。

| 求解步 | GRANIT 两个版本的有向邻居数 | DXR 有向邻居数 | DXR 计数不同的粒子数 | 两种 GRANIT 的位置分量最大绝对差 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4,648,786,440 | 4,648,786,440 | 0 | 5.96×10⁻⁸ |
| 50 | 4,214,601,152 | 4,214,601,174 | 70 | 5.96×10⁻⁸ |
| 200 | 4,728,088,480 | 4,728,088,486 | 70 | 1.19×10⁻⁷ |

对第 50、200 步不一致的 140 行，用 CPU 空间索引保守找出候选点，再重算距离平方。所有差异都能用 FP32 乘加顺序解释。边界候选距离平方到判定阈值的偏差最多约 1.19 个单精度浮点间隔。按 x² 起算再融合 y²、z² 可重现 DXR 的计数，按 y² 起算再融合 x²、z² 可重现 GRANIT 的计数。两次检查中 DXR 相对 GRANIT 的位置分量最大绝对差均不超过 1.20×10⁻⁷。不同快照的差异数可能不同。

小场景的 [check_backends.py](check_backends.py) 同时对照网格与独立 CPU 参考，覆盖稀疏、混合、重合粒子、压力、黏性和恰好位于物理半径上的粒子。两个 GRANIT 版本都用 skin=0 和 0.001 做过检查。

## 对照的范围

使用本项目的[默认场景](../../assets/scene_default.json)，初始粒子、质量、世界边界、重力、密度与力公式、压力状态方程、黏性、表面张力及积分保持一致。网格、RTNN、DXR 和两个 GRANIT 版本从同一个 `HybridSystem` 初始化，最后都调用同一套 CUDA `advance` / `knIntegrateVelocityE`。固有常量来自同一份 `SystemParameter`。粒子数 158³ = 3,944,312，间距 0.0045，质量 0.00027，物理半径 0.03，时间步 0.003。按 1e−12 ≤ r² ≤ h² 接受所有邻居，密度另加一次自项。没有 K=50 截断，也没有为了节省显存降低分辨率。

各程序是接入本项目方程和数据的**算法适配版**，不代表任一上游仓库的原版整机性能。所有正式对照均运行在相同硬件上，程序串行执行，每轮反转顺序，未锁定显卡频率。邻居顺序、warp 归约和乘加舍入会影响结果，不能根据存储下标加权的校验值做跨实现比较。

## 五种实现

| 标识 | 实际工作 |
| --- | --- |
| `grid` | 本项目原有 SMS/TRA 混合网格，微格排序，密度和力直接消费邻居 |
| `morton_list` | [RTNN](https://github.com/horizon-research/rtnn/tree/5532e7031d0c8268ffa555972f074f8882b379b5) 适配。每帧 Morton 排序和 OptiX 建树，密度阶段顺便缓存 ID，力阶段每个完整缓存行用一个 warp，超出 1,536 项的行完整重查。选用之前[单独测试](README.md)中更快的整帧配置 |
| `dxr` | [StarsX/RayTracedSPH](https://github.com/StarsX/RayTracedSPH/tree/11b663a4624189f33dbdabe42ad05f56df95cf57) 的 [RQDensity](https://github.com/StarsX/RayTracedSPH/blob/11b663a4624189f33dbdabe42ad05f56df95cf57/RayTracedSPH/Content/Shaders/RQDensity.hlsl) 和 [RQForce](https://github.com/StarsX/RayTracedSPH/blob/11b663a4624189f33dbdabe42ad05f56df95cf57/RayTracedSPH/Content/Shaders/RQForce.hlsl) 算法，改写 [HLSL](dxr/sph.hlsl) 以匹配本项目方程。使用原生 D3D12 DXR 1.1 inline RayQuery，+Z 零长射线，每步重建 BLAS/TLAS，密度和力各遍历一次。不存邻居表。通过同卡共享显存和 fence 与 CUDA 交互，保持粒子顺序 |
| `granit` / `granit_skin` | [GRANIT OptiX](https://github.com/thutang23/GRANIT/blob/fd6fb20cd39200c71e2021adb7253ade654bafaa/src/core/neighbor/rt/rt_device.cu) 硬件 BVH。[编译时](sph_backends.cmake)使用上游 raygen 和 intersection，复用上游 SPH 判定，无序对由一侧负责，替换末端 any-hit 写入。本机使用 RTNN 随附的 OptiX 7.1 头文件，宿主管线由本项目管理 |
| `granit_lbvh` / `granit_lbvh_skin` | [GRANIT CUDA LBVH](https://github.com/thutang23/GRANIT/tree/fd6fb20cd39200c71e2021adb7253ade654bafaa/src/core/neighbor/lbvh) 软件遍历。[编译时提取](granit/lbvh.cmake)上游 Morton、Karras 拓扑、AABB 合并、叶节点刷新及 128 项栈的 SPH 遍历核。按 Morton 顺序发起查询，每对只在 j > i 时输出。CUB 排序与归约，未调用 OptiX 进行遍历 |

### GRANIT 共用的容量适配

原版先记录全部无序粒子对，再展开成双向 CSR。按本项目首帧 4,648,786,440 条有向边，需存 2,324,393,220 对，超过了原始[硬件版的 int32 上限](https://github.com/thutang23/GRANIT/blob/fd6fb20cd39200c71e2021adb7253ade654bafaa/src/core/neighbor/rt/rt_backend.cu#L293-L311)和[软件版计数上限](https://github.com/thutang23/GRANIT/blob/fd6fb20cd39200c71e2021adb7253ade654bafaa/src/core/neighbor/lbvh/lbvh_sph.cuh#L235-L280)。即使不计其他内存，按 [12 字节一对](https://github.com/thutang23/GRANIT/blob/fd6fb20cd39200c71e2021adb7253ade654bafaa/src/core/neighbor/neighbor_types.h#L35-L50) 加双向 4 字节 ID，合计约 43.30 GiB，超过本机 32 GB 显存。

两个版本因此都改为[两次遍历](granit/granit.cu)。第一遍给每对的两个端点计数，进行 64 位前缀和，第二遍写入全部双向邻接信息，并逐行检查计数。每次遍历都只接受无序对的一种方向。避免全局粒子对缓冲的代价是多遍历一次，开销全部计入。RTNN 的缓存回退策略和 DXR 的直接累加机制不同，五组整步时间不能解释成纯硬件遍历速度。

只有旧的连续墙钟控制实验使用以下跨帧策略。每 10 步完全重建一次，其余步骤若未复用则刷新树的包围盒。这里用固定周期代替上游额外的位移触发提前重建。候选表的 Verlet 余量为 0.001，只有自上次刷新后每个粒子的位移都严格小于余量一半并满足浮点安全边界时才允许复用。保留上游严格开球候选判定，增加极小的舍入裕量，最后在相同的 [CUDA 密度与力核](granit/gather.cu) 内重新按物理半径筛选。这些控制实验的 builds、refits、reused_frames 含 5 步预热，候选边和物理邻居数只统计最后一步。

## 复现

硬件为 RTX 5090，驱动 610.88，Windows、MSVC 19.44、CUDA 13.2.51、`sm_120`、Release、IPO / CUDA 设备 LTO 开启。主项目基于 `f81c4a15`。DXR 需要安装带 `dxc.exe` 的 Windows SDK。本项目的主程序不默认编译这些后端。

确保仓库根目录下的 [`reference/rtnn`](../../reference/README.md)（`5532e7031d0c8268ffa555972f074f8882b379b5`）与 [`reference/GRANIT`](../../reference/README.md)（`fd6fb20cd39200c71e2021adb7253ade654bafaa`）完整无误（两者现已随仓库直接整理归档在 `reference/` 下，默认 `RTNN_ROOT` 与 `GRANIT_ROOT` 自动指向该目录；运行 `python -B reference/setup_references.py --verify` 即可校验）：

```powershell
python -B reference/setup_references.py --verify
```

DXR 的移植版位于 [dxr](dxr/)，不依赖原作的 GUI 或 XUSG。参考代码来自 `StarsX/RayTracedSPH` 的 `11b663a4624189f33dbdabe42ad05f56df95cf57`。两份上游授权分别保留于 [GRANIT LICENSE](granit/LICENSE) 与 [DXR LICENSE](dxr/LICENSE)。

下列命令使用本地 VS2022 预设。其他机器可按[根目录说明](../../README.md)使用 `vs2022-headless` 并指定本机 CUDA 架构。脚本通过绝对路径加载默认场景。所有 CSV 均采用独占创建，复测请改用新的输出目录。逐粒子检查使用 NumPy 和 SciPy。

```powershell
cmake --preset local-headless -B build/local-tree -DGSPH_BUILD_RTNN=ON -DGSPH_BUILD_GRANIT=ON -DGSPH_BUILD_DXR=ON
cmake --build build/local-tree --config Release -j 8
ctest --test-dir build/local-tree -C Release --output-on-failure --no-tests=error
$dir = 'build/local-tree/measurements'
cmake --preset local-headless -B build/local-kernels -DGSPH_BUILD_RTNN=ON -DGSPH_BUILD_GRANIT=ON -DGSPH_BUILD_DXR=ON -DGSPH_KERNEL_TIMING=ON
cmake --build build/local-kernels --config Release -j 8
python -B comparison/rtnn/profile_sph.py --after 199 --rounds 2 --warmup 5 --steps 4 --csv "$dir/gpu199.csv"
python -B comparison/rtnn/profile_sph.py --after 6 49 --rounds 2 --warmup 5 --steps 4 --csv "$dir/gpu_early.csv"
python -B comparison/rtnn/summarize_gpu.py "$dir/gpu_early.csv" "$dir/gpu199.csv" --csv "$dir/gpu_summary.csv"
```

以上为计算口径，需 CUDA 13.2 CUPTI。以下为可选的数值校验和历史墙钟对照，使用未插入标记的版本，耗时不进入上方主表。

```powershell
$bin = 'build/local-tree/Release'
$bench = 'comparison/rtnn/compare.py'
python -B $bench --bin $bin --frames 200 --repeats 2 --stages --modes grid dxr granit_skin morton_list --csv "$dir/sph200.csv"
python -B $bench --bin $bin --frames 200 --repeats 1 --stages --modes grid granit_lbvh_skin --csv "$dir/lbvh200.csv"
python -B $bench --bin $bin --frames 11 --repeats 2 --stages --modes grid morton_list dxr granit granit_lbvh --replay-after 199 --source grid --csv "$dir/replay_five.csv"
python -B comparison/rtnn/audit.py --bin $bin --after 0 49 199 --csv "$dir/audit.csv"
python -B comparison/rtnn/summarize_sph.py $dir
```

[第一批连续计时](results/fourway/sph200.csv)使用 `build/local-rtnn`。追加软件 LBVH 后在 `build/local-tree` 用相同的工具链和编译选项生成各程序。两版之间还补充了检查失败的安全处理、可选计数导出及位移检查的 warp 掩码保护。原来的[四方回放](results/fourway/replay_199.csv)只供复核，五方表格使用重新生成的同一份输入。[逐粒子检查](audit.py)为每个时刻重新生成输入，记录输入哈希与误差，临时二进制文件不进入仓库。原始点序的 DXR 与两种 GRANIT 可逐粒对齐。RTNN 和本项目网格会重新排列粒子，因此五方共同校验采用和粒子排列无关的总量。
