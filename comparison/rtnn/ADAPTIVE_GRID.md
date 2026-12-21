# 动态搜索网格

`GSPH_ADAPTIVE_GRID=ON` 现为主求解器默认选项。照常使用场景 JSON。容器尺寸、墙面、重力、时间步长和粒子位置仍在原来的世界坐标系中，只有邻域搜索索引随粒子移动。设为 `OFF` 可切回全域扫描，旧对照后端的独立排序仍保持全域。

## 同一输入上的实测

在 RTX 5090、CUDA 13.2、sm_120、VS2022 Release 下，按固定和动态两种方式交替正反序运行 4 轮，丢弃每次启动的前 5 步。单位为平均 GPU ms/步。所有固定快照都在每一步前恢复相同的 FP32 粒子状态。连续仿真则独立演化 200 步，每种配置合计测量 780 步。

| 场景 | 固定网格 | 动态网格 | 加速比 |
| --- | ---: | ---: | ---: |
| 103 万粒子，稀疏示例，2 × 1 × 2 | 8.030 | **0.952** | **8.43×** |
| 同一份粒子，紧凑域 0.552³ | 0.976 | 0.957 | 1.02× |
| 百万粒子，连续仿真 | 3.415 | 3.409 | 1.00× |
| 默认 394 万粒子，连续仿真 | 15.337 | 15.256 | 1.01× |

[每个场景的阶段汇总](results/adaptive_grid/summary.csv) · [每轮的网格范围、校验和与计时](results/adaptive_grid/rounds.csv)

两个稀疏用例均使用 [PeriDyno 示例的初始粒子布局](peridyno/make_sample.py)，各测 160 步。大域中粗网格从 334 × 167 × 334 缩为 88³。微网格偏移数组从 4,769 MB 降到 174 MB，约减少 96.3%，这里仅统计该数组。两次 CUB 前缀扫描合计从 6.602 降至 0.205 ms，完整网格准备从 7.634 降至 0.562 ms。紧凑域用的是同一份粒子输入，缩小索引后两种容器里的单步用时已经十分接近。

默认场景中，连续仿真的网格准备时间由 0.449 降到 0.399 ms，密度和力计算仍占主要时间。两种密集场景的完整步差距很小，不能据此认定有稳定的整体加速。空域越大、粒子越集中，节省越明显。相隔很远的两团流体仍会共同撑大一个包围盒。

计时来自 CUPTI 对计算内核的记录，包括统计范围、网格整理、调度、物理核和积分。独立的清零、拷贝、CPU 等待、文件读写和快照恢复均不计入上表。CSV 中的 `profiled_wall_ms` 是运行分析器时程序另行测得的墙钟时间，包含设备清零和等待。它不参与表中的加速比。

## 正确性与实现

1. [首次定位](../../src/grid/sph_arrangement.cu)在 GPU 上计算当前粒子范围，沿世界粗网格对齐。通常两侧各留两格，世界边缘会截断。每个世界轴仍最多 16,384 个粗格，32 位微格偏移上限只检查实际搜索范围。如果附加边缘本身会导致溢出，先缩小边缘，实际范围仍过大才报错。
2. [局部索引](../../src/core/search_grid.h)先按全局格点取整，再减去整数原点。密度和力核在做几何裁剪前把格坐标还原成世界整数坐标。SMS 配对、Hilbert 顺序、TRA 划分和物理边界规则沿用原实现。
3. 正常帧在粗网格统计阶段同时记录非空格的六个极值。各 warp 分入 32 组，生成任务时合并。极值和调度计数共用一次 36 字节异步回读。下一步用这个范围预建索引。若粒子跑出窗口，临时哈希会把它限制在外缘格。任何不在世界边界上的外缘格出现粒子时，求解器都会在物理计算前恢复原输入、重新测量并重排。这个保护不依赖速度上限。
4. 网格缓冲区按需扩容，已分配的容量可以复用。粒子收缩后只处理当前范围，显存容量不随每帧收缩。基准日志中 `origin` 和 `size` 是最后一次排序使用的粗网格范围，`capacity` 是预留的粗格容量，`retries` 是本次运行的重建次数。使用 `HYBRID_DEVICE_GRID_SIZING=ON` 时不读回任务计数，改为每步单独测量当前粒子范围。
5. [正确性脚本](../../tests/adaptive_grid.py)比较固定和动态构建的粒子状态，覆盖网格边缘、重合、非零原点、非二进制半径、混合任务及快速撞墙移动。六组大型固定输入按相同划分及前四个状态校验和核对。全部计时运行均未触发保护性重建。独立的撞墙测试用来验证确实发生重建时的行为。

## 复现

在仓库根目录运行，使用本地预设与 CUDA 13.2 的 CUPTI。首次生成稀疏输入需要 NumPy。下面只构建 `gsph`，对照选项提供回放及分析支持，不需要 PeriDyno 源码。

```powershell
cmake --preset local-headless -B build/local-fixed -DGSPH_ADAPTIVE_GRID=OFF -DGSPH_BUILD_GRID_CSR=ON -DGSPH_KERNEL_TIMING=ON
cmake --preset local-headless -B build/local-adaptive -DGSPH_ADAPTIVE_GRID=ON -DGSPH_BUILD_GRID_CSR=ON -DGSPH_KERNEL_TIMING=ON
foreach ($name in 'local-fixed','local-adaptive') {
    cmake --build "build/$name" --config Release --target gsph -j 6
    ctest --test-dir "build/$name" -C Release -R hybrid_regression --output-on-failure
}
python -B tests/adaptive_grid.py build/local-adaptive/Release/gsph.exe build/local-fixed/Release/gsph.exe
python -B comparison/rtnn/grid_benchmark.py --out build/grid-repeat --rounds 4
```

[计时脚本](grid_benchmark.py)会优先复用已经保存的快照，有缺失时用固定版生成。新建输出目录以保留已有结果。只复测空域开销可追加 `--cases sparse_sample sparse_domain`。
