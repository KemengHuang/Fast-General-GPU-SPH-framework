# GPUOpen 的 SPH 点查询方案移植到 NVIDIA OptiX

**在 100 万粒子、连续 200 步的同场景测试中，网格版计算耗时约 3.42 ms/步。** 新的无表硬件 BVH 在实测配置中最低为 78.81 ms/步，对应网格吞吐量约为它的 **23.05 倍**。在本次硬件 BVH 对照中，允许将邻居缓存到显存的 RTNN 版本最快，为 46.66 ms/步，对应网格优势 **13.61 倍**。两个比值各自使用同轮重测的网格基准。比较对象是指定 GPU 下的这些完整 SPH 算法实现，不能直接外推到所有树、所有场景或 AMD 硬件。

## 连续 200 步

[百万粒子场景](../../../assets/scene_1m.json)中半径 0.03，间距 0.0045。初始每点平均有约 1,146 个有效邻居，不含自身。每个方法从相同初态独立演化，正序和倒序各一次。每轮排除前 5 步，两轮共 390 个正式步骤。表中单位为每步 GPU 计算毫秒，所有阶段都包含算法所需的显存访问。完整数字见[汇总表](../results/hiprt_optix/summary.csv)。

| 测试组与配置 | 准备、排序和建索引 | 密度 | 力 | 积分 | 合计 | 相对同组网格耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 主测 · 网格 | 0.091 | 0.949 | 2.367 | 0.021 | **3.43** | 1.00× |
| 主测 · 教程移植，快速建树 | 0.750 | 50.311 | 62.881 | 0.033 | 113.98 | 33.25× |
| 主测 · 融合回调，快速建树 | 0.739 | 40.518 | 51.102 | 0.033 | 92.39 | 26.95× |
| 主测 · 融合回调，快速遍历 | 1.036 | 41.548 | 51.829 | 0.034 | 94.45 | 27.55× |
| 主测 · RTNN 缓存 4,096 项 | 1.085 | 39.803 | 5.736 | 0.037 | 46.66 | 13.61× |
| 排序补测 · 网格 | 0.091 | 0.950 | 2.356 | 0.022 | **3.42** | 1.00× |
| 排序补测 · 融合、原序、快速建树 | 0.741 | 40.471 | 51.027 | 0.032 | 92.27 | 26.99× |
| 排序补测 · 融合、Morton、快速建树 | 0.784 | 34.046 | 43.949 | 0.031 | **78.81** | 23.05× |
| 排序补测 · 融合、Morton、快速遍历 | 1.070 | 34.999 | 44.652 | 0.032 | 80.75 | 23.62× |

[主测原始记录](../results/hiprt_optix/continuous_gpu.csv)中融合回调降低了约 18.9% 的耗时。[排序补测](../results/hiprt_optix/ordered_gpu.csv)中 Morton 再降低约 14.6%，两轮最快无表程序的均值分别为 78.85 和 78.77 ms。两项合计相对参考实现降低约 30.9%。排序只是改变射线到粒子 ID 的映射，不重新排列粒子状态。使用缓存时，RTNN 的力阶段复用列表，省去了大部分第二次遍历。其 4,096 槽邻居缓存单独约占 15.26 GiB。

无表版在密度及力阶段都需要访问全部邻居。最快配置中，密度和力合计占总时间约 99%，建树及排序合计不到 1 ms。网格版利用 warp 内候选复用，而且不写出完整邻居表。这些差异解释了为何单独加速建树不能消除整步差距。没有独立分离硬件遍历、相交函数和各次访存的内部成本。

## 固定输入核对

从每个指定时刻的同一份快照恢复相同的粒子顺序、位置、速度和评估速度，重建索引并执行一步。这里的网格快照已具有空间局部性，与上面独立仿真的粒子顺序不同。单步结果不作为 200 步均值。

| 输入 | 网格 | 教程移植 | 融合、快速建树 | 融合、快速遍历 | RTNN 缓存 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [AMD 示例初态](../results/hiprt_optix/amd.csv)，131,072 点 | 0.086 | 0.580 | 0.521 | 0.555 | 0.520 |
| [百万粒子第 7 步](../results/hiprt_optix/million_gpu.csv) | 3.39 | 81.51 | 64.41 | 77.67 | 47.75 |
| 百万粒子第 50 步 | 3.09 | 85.45 | 67.36 | 72.15 | 43.61 |
| 百万粒子第 200 步 | 3.08 | 84.33 | 67.43 | 67.41 | 41.02 |
| [3,944,312 点第 200 步](../results/hiprt_optix/default_gpu.csv) | 14.84 | 431.87 | 348.86 | 344.12 | 268.31 |

AMD 示例由 [make_sample.py](make_sample.py) 复原初始点位，平移至非负坐标，保留 X 最快的点序、半径 0.02、间距约 0.01176、原示例的质量与时间步。CPU 独立计算得到每点 6–18 个有效邻居，均值 17.41。所有方法共同采用本项目的物理公式，仅比较此初态的一步，预热 5 次后每轮 50 次、共 4 轮。百万粒子和 394 万粒子快照则分别每轮 5 次和 4 次，各 2 轮，均先预热 5 次。RTNN 在三类输入上分别使用 32、4,096 和 1,536 项缓存，容量不足的行完整重查。大场景中有 578,583 行重查，已计时。

[诊断计数校验](../results/hiprt_optix/audit.csv)与[重排校验](../results/hiprt_optix/ordered_audit.csv)合计检查 5 种配置、5 份输入、35,376,920 行。所有行的有效邻居数均与独立 CUDA LBVH 一致，AMD 初态也与 CPU 精确计数一致。诊断版和计时版在这些快照上输出的 11 个粒子状态字段逐值相等。与软件 LBVH 对照时，单步位置分量最大绝对差不超过 1.20×10⁻⁷。独立运行 200 步后浮点累加顺序会使轨迹逐渐分开。

[相同百万快照的排序补测](../results/hiprt_optix/million_order.csv)中，快速建树融合版在第 7、50、200 步保持原序分别用时 64.41、67.22、67.25 ms，重排后分别为 66.47、69.77、70.34 ms。快照已有网格顺序时，额外的射线排序没有带来收益。[AMD 初态排序补测](../results/hiprt_optix/amd_order.csv)和[默认场景排序补测](../results/hiprt_optix/default_order.csv)也单独保留。原始网格快照的哈希与各自的主测一致。

## 移植范围

[GPUOpen 教程](https://gpuopen.com/learn/hiprt_fluid_simulation/) 的[示例 16](https://github.com/GPUOpen-LibrariesAndSDKs/HIPRTSDK/blob/9ad0fe9c2243248b25f0fe328d2240dd4bae75e0/tutorials/16_fluid_simulation/main.cpp#L196-L214)每步构建 AABB 加速结构，对密度和力分别发起零长度点查询。这里沿用[球内判定](https://github.com/GPUOpen-LibrariesAndSDKs/HIPRTSDK/blob/9ad0fe9c2243248b25f0fe328d2240dd4bae75e0/tutorials/common/TutorialKernels.h#L102-L118)和[边遍历边累加](https://github.com/GPUOpen-LibrariesAndSDKs/HIPRTSDK/blob/9ad0fe9c2243248b25f0fe328d2240dd4bae75e0/tutorials/common/TutorialKernels.h#L548-L645)的算法结构。

[AMD 官方说明](https://github.com/GPUOpen-LibrariesAndSDKs/HIPRTSDK/blob/9ad0fe9c2243248b25f0fe328d2240dd4bae75e0/README.md#L17-L19)将 HIP RT 的硬件光追加速限定在 AMD RDNA 2 及更新硬件。本次在 RTX 5090 上改用 NVIDIA OptiX 8 的自定义图元 GAS、`optixAccelBuild` 和 `optixLaunch`，没有测原生 AMD 设备性能。结果包含 RT 遍历、SM 上执行的相交和物理计算等工作，不代表纯 RT 核的吞吐量。

- [主机和 AABB 准备](system.cu)每步重建一棵树，两个物理阶段共享。AABB 从当前输入生成，便于复用原项目的积分器和固定快照。此处与上游在积分时写下一步包围盒的方式不同，生成成本已完整计入。只对包围盒做 0.01% 的保守放大，球内判定仍用场景的物理半径。
- [设备程序](device.cu)使用 +Z 零长度射线。参考版将距离平方及位移作为命中属性交给 any-hit，随后忽略该次命中继续遍历。融合版直接在相交程序内累计，减少回调。压强、黏性、表面梯度和拉普拉斯分别放在 10 个 FP32 payload 分量中，另用 4 个分量保留本粒子的速度与压力。内存不随邻居总数增长。可选 Morton 模式只改射线调度顺序。
- 双方都用本项目的七次压强方程、黏性、表面张力、重力、墙面响应和限幅器，调用同一份 `advance`。密度自项只计一次，邻域为 1e−12 ≤ r² ≤ h²，没有 K 上限。上游的三次非负压强公式和积分规则并未替换本项目物理模型。老版 SMS/TRA、RTNN、DXR 和 GRANIT 都保留为独立目标。
- 设备和工具链为 RTX 5090、驱动 610.88、Windows、VS2022 19.44、CUDA 13.2.51、sm_120、Release、IPO 和 CUDA 设备 LTO。所有 GPU 实验串行进行，同一组中正反轮换执行顺序，未锁频。主表统计设备计算，沿用[原有计时边界](../SPH_BACKENDS.md#计算口径与核对办法)。CUDA 使用 CUPTI 内核活动，OptiX 用同一流 CUDA 事件分别包围建树和两次发射。排序、AABB、建树、密度、力和积分算在内。排除程序启动、JIT、分配、显式拷贝和清零、CPU 等待、快照恢复、输出和独立核验。OptiX 的命令区间可能含少量提交间隙。
- 计时版独立编译 `hiprt_timed.ptx`，不做每次命中的诊断计数。默认直接调用可执行文件时使用带计数版本。`GSPH_HIPRT_TIMED=1` 选用纯计算版本，如指定 `GSPH_AUDIT_COUNTS` 则强制使用带计数版本。普通 `--benchmark` 打印的墙钟值没有用于报告主表。

## 参数与校验

| 名称 | 回调 | 建树偏好 | 查询顺序 |
| --- | --- | --- | --- |
| `hip_reference` | 相交和 any-hit 分开 | 快速建树 | 原序 |
| `hip_fused_build` | 融合 | 快速建树 | 原序 |
| `hip_fused` | 融合 | 快速遍历 | 原序 |
| `hip_fused_build_ordered` | 融合 | 快速建树 | Morton |
| `hip_fused_ordered` | 融合 | 快速遍历 | Morton |

环境变量 `GSPH_HIPRT_FUSED`、`GSPH_HIPRT_FAST_TRACE`、`GSPH_HIPRT_MORTON` 分别控制三项，默认值均为 0。正式测试前在第 25 和 120 步的独立快照上[筛选参数](../results/hiprt_optix/screen.csv)，再[补测快速建树配合 Morton 排序](../results/hiprt_optix/screen_ordered.csv)。这些预试包含诊断计数，不与正式结果混合。此前[带计数的百万粒子回放](../results/hiprt_optix/million_counted.csv)及[带计数的连续运行](../results/hiprt_optix/continuous_counted.csv)仅供检查。

[小场景校验](validate.py)用独立双精度全粒子对计算检查 11 个浮点字段和每行邻居数，覆盖重合点、半径边界、墙面、非对称速度场、压力、黏性、表面张力与多步演化。[大样本逐行校验](audit_inputs.py)使用保持同一粒子顺序的 GRANIT CUDA 软件 LBVH 作为独立对照。校验邻居数量和计算后的状态，不声称逐 ID 检查了所有邻居。融合回调是针对这套 OptiX 构建和设备检验的优化，换驱动、硬件或加速结构后应重跑逐行验证。

## 复现

仓库根目录下的 [`reference/`](../../../reference/README.md) 已内置锁定版本的 `reference/rtnn`、`reference/GRANIT`、`reference/optix-dev`（OptiX `v8.0.0`）与 `reference/HIPRTSDK` 教程参考源码，无需再向 `build/` 临时目录克隆外部仓库。新后端只依赖 RTNN 工程的宿主框架、Morton 编码助手和 `reference/optix-dev` 中的 OptiX 8 头文件，`reference/GRANIT` 供独立的大样本校验使用。HIPRTSDK 的库与二进制不参与 NVIDIA 计时。脚本使用 Python、NumPy，原有审计脚本还需要 SciPy。

以下 PowerShell 命令在仓库根目录运行，使用全新的输出目录。已存在的外部 OptiX 检出也可通过 `-DGSPH_OPTIX8_ROOT=...` 覆盖。其他机器可按[根目录说明](../../../README.md)用 `vs2022-compare-hiprt` 或 `vs2022-headless` 替换本机预设并显式指定 GPU 架构。

```powershell
python -B reference/setup_references.py --verify
cmake --preset local-headless -B build/local-hiprt-clean -DGSPH_BUILD_RTNN=ON -DGSPH_BUILD_HIPRT_OPTIX=ON -DGSPH_KERNEL_TIMING=ON
cmake --build build/local-hiprt-clean --config Release -j 6
ctest --test-dir build/local-hiprt-clean -C Release --output-on-failure --no-tests=error
```

运行已有场景的单个后端，下面以快速建树、融合回调为例。要恢复教程的分离回调，将 `GSPH_HIPRT_FUSED` 设为 0。正式统计应使用后面的脚本。

```powershell
$env:GSPH_HIPRT_FUSED = '1'
$env:GSPH_HIPRT_FAST_TRACE = '0'
$env:GSPH_HIPRT_MORTON = '0'
build/local-hiprt-clean/Release/gsph_hiprt_optix.exe --benchmark 200 --scene assets/scene_1m.json
```

完整复测需要先按[百万粒子对照](../ONE_MILLION.md#复现)构建 `build/local-tree`、`build/local-kernels`、`build/local-small` 三个目标目录，并保留其中的百万粒子快照。若此前未生成快照，在百万回放命令中去掉 `--reuse-snapshots`，将自动生成。网格的粒子排序存在不确定性，所以重新生成的快照哈希不一定与此次相同。

```powershell
$out = 'build/local-hiprt-clean/results'
$bin = 'build/local-hiprt-clean/Release'
$modes = @('grid', 'hip_reference', 'hip_fused_build', 'hip_fused', 'morton_list')
$profile = 'comparison/rtnn/profile_sph.py'
$continuous = 'comparison/rtnn/continuous_sph.py'
python -B comparison/rtnn/hiprt/make_sample.py build/hip-sample
python -B $profile --bin $bin --scene build/hip-sample/amd.json --initial-state build/hip-sample/amd.bin --cache 32 --rounds 4 --steps 50 --modes @modes --csv "$out/amd.csv"
python -B $profile --bin $bin --scene assets/scene_1m.json --after 6 49 199 --snapshot-dir build/local-small/snapshots --reuse-snapshots --cache 4096 --rounds 2 --steps 5 --modes @modes --csv "$out/million_gpu.csv"
python -B $profile --bin $bin --scene assets/scene_default.json --after 199 --snapshot-dir build/local-hiprt-clean/default-input --cache 1536 --rounds 2 --steps 4 --modes @modes --csv "$out/default_gpu.csv"
python -B comparison/rtnn/hiprt/audit_inputs.py --csv "$out/audit.csv"
python -B comparison/rtnn/hiprt/audit_inputs.py --modes hip_fused_build_ordered hip_fused_ordered --csv "$out/ordered_audit.csv"
python -B $continuous --bin $bin --scene assets/scene_1m.json --cache 4096 --frames 200 --rounds 2 --modes @modes --csv "$out/continuous_gpu.csv"
python -B $continuous --bin $bin --scene assets/scene_1m.json --cache 4096 --frames 200 --rounds 2 --modes grid hip_fused_build hip_fused_build_ordered hip_fused_ordered --csv "$out/ordered_gpu.csv"
$order = @('grid','hip_fused_build','hip_fused_build_ordered','hip_fused_ordered')
python -B $profile --bin $bin --scene build/hip-sample/amd.json --initial-state build/hip-sample/amd.bin --cache 32 --rounds 4 --steps 50 --modes @order --csv "$out/amd_order.csv"
python -B $profile --bin $bin --scene assets/scene_1m.json --after 6 49 199 --snapshot-dir build/local-small/snapshots --reuse-snapshots --rounds 2 --steps 5 --modes @order --csv "$out/million_order.csv"
python -B $profile --bin $bin --scene assets/scene_default.json --after 199 --snapshot-dir build/local-hiprt-clean/default-input --reuse-snapshots --rounds 2 --steps 4 --modes @order --csv "$out/default_order.csv"
python -B comparison/rtnn/hiprt/summarize.py $out
```

脚本输出 GPU 活动时间和快照哈希，原始设备日志另存于 `build/local-hiprt-clean/profiles`。测量文件中的 `profiled_wall_mean_ms` 仅用于检查时间范围，不加入任何计算时间项。
