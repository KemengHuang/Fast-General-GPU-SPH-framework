# RTNN 自带点云的基础测试

从 16,384 到 1,048,576 个点的后续结果见[纯半径搜索的规模与密度测试](SCALE.md)。

用 [RTNN README 的 Simple run](../../../reference/rtnn/README.md) 和唯一自带点云 [samplepc.txt](../../../reference/rtnn/src/samplepc.txt) 测纯半径查询。网格端的 `gsph_range` 使用本项目的 `Arrangement::arrangeHybridFrame` 和 TRA/SMS 遍历，不调用密度、力、积分或渲染。RTNN 端使用其独立的 `optixNSearch` 主程序和原始设备程序，Windows 构建与计时适配见 [native](native/README.md)。

## 实测结果

RTX 5090，Windows，驱动 610.88，CUDA 13.2.51，VS2022 / MSVC 19.44，Release，`sm_120`。每组 10 轮，每轮两边分别启动新进程，串行执行，奇偶轮对调顺序。下表取 10 轮中位数，每次查询都处理整个 8 点文件。

| 配置 | 构建到 CPU 拿到结果 | 首次最终查询 | 预热后每次查询 |
| --- | ---: | ---: | ---: |
| [网格，默认组](results/default.csv) | 1.2757 ms | 83.86 µs | 9.26 µs |
| [RTNN，原始默认参数](results/default.csv) | 2,438.97 ms | 36.50 µs | 25.15 µs |
| [网格，补测组](results/fixed.csv) | 1.2489 ms | 80.45 µs | 9.16 µs |
| [RTNN，仅加 `-ac 0`](results/fixed.csv) | 5.2132 ms | 34.43 µs | 20.41 µs |

**默认值的影响很大。** RTNN 根据显存自动选格，8 个点仍会生成 896 × 448 × 6592 = 2,646,081,536 个网格单元。计数、偏移和掩码三张 32 位表合计约 29.57 GiB。排序与分区中位数为 2,437.60 ms，逐轮占比的中位数为 99.94%。这是 RTNN 自带的预处理网格开销，不能当作 BVH 查询耗时。

补测保留 RTNN 的分区、自动合批、Morton 排序、BVH 构建压缩、首命中重排和结果回读，使用其内置 `-ac 0` 固定为半径内 8 格，网格缩至 236,800 个单元，三张表合计约 2.71 MiB，排序与分区中位数为 3.94 ms。网格端参数不变，独立重测。补测中网格版完整流程的耗时约为 RTNN 的 1/4.17。

**小样例不能代表大规模性能。** RTNN 的首次最终查询耗时更短，连续提交时网格版平均耗时更短。此处的 GPU 工作量很小，事件、驱动提交和首次调用开销都容易影响结果。网格端只有 8 个 TRA 查询，未触发 SMS。两端实测均只有一个最终查询批次。

## 输出与计时口径

- 两边使用同一文件作为搜索点和查询点，半径 2，严格满足距离平方小于 4，包含自己，最多取 50 个命中。使用查询优先的 8 × 50 个无符号整数槽位，空槽初始化为 UINT_MAX。这里最大实际命中数为 3，没有发生截断。
- 按原文件行号从 0 开始，8 个查询的邻居分别为 `{0}`、`{1,3,5}`、`{2,4}`、`{1,3,5}`、`{2,4}`、`{1,3,5}`、`{6}`、`{7}`。两端排序可不同，[对照脚本](compare_sample.py) 将 GPU 返回的索引映射回点坐标，逐轮用 CPU 穷举校验 16 个有向点对及重复次数。全部通过。
- 完整搜索采用原版 `time total search time` 的边界。输入已在 GPU 上，包含建索引、排序、调度、输出缓冲分配与初始化、查询、完整结果表 GPU 到 CPU 复制及同步。排除文件读取、输入上传、CUDA/OptiX 初始化、结果校验和资源释放。网格端包含 `Arrangement` 和临时粒子缓冲的分配。原版计时内保留其原有日志输出。
- 首次最终查询使用 CUDA 事件包住最终查询的单次提交。重复计时放在完整流程之后，沿用已建索引和已分配的输出区，各预热 10 次，再对 2,000 次连续提交取每次均值，不含回读。CSV 时长列统一用毫秒。

## 复现

从项目根目录运行。已有本机 `local-headless` 预设，也可参考 [项目构建说明](../../../README.md) 用共享预设并显式指定架构。独立 RTNN 工程可直接读取 `reference/rtnn`，不会改写该仓库。

```powershell
cmake --preset local-headless -B build/local-rtnn -DGSPH_BUILD_RTNN=ON
cmake --build build/local-rtnn --config Release --target gsph_range -j 8
cmake -S comparison/rtnn/basic/native -B build/rtnn-native -G "Visual Studio 17 2022" -A x64 -T "v143,host=x64,cuda=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2" -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/rtnn-native --config Release -j 8

# RTNN's default automatic grid may consume most of the GPU memory.
build/rtnn-native/Release/optixNSearch.exe -f reference/rtnn/src/samplepc.txt
build/local-rtnn/Release/gsph_range.exe -f reference/rtnn/src/samplepc.txt

python -B comparison/rtnn/basic/compare_sample.py --csv build/rtnn-native/default.csv
python -B comparison/rtnn/basic/compare_sample.py --fixed --csv build/rtnn-native/fixed.csv
```

CSV 文件名需未被占用。`--fixed` 只修改 RTNN 的自动选格开关。独立 CLI 支持预估网格用量，见 [native/README.md](native/README.md)。
