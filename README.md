# 自研 SGBM：RK3576 CPU 与 GPU 并行优化

这套代码用于双目相机的深度计算。输入左右两张灰度图像，计算视差，进行左右一致性检查和去噪，最后输出三维深度点。保留自研 SGBM、OpenCV SGBM 两种后端，方便在相同参数下对比。

目前的重点是让 RK3576 上的 CPU 和 Mali-G52 GPU 同时工作，减少每帧等待时间，同时给无人机的其他模块留出更多 CPU 资源。

**截至 2026-12-19 的进展**

- RK3576 实板冷却短测中，G2 方案平均 **411.15 ms/帧**，同一实验会话中较快的 OpenCV 双线程对照为 511.55 ms/帧，快 **19.6%**，CPU 核时少 **52.9%**。
- 电脑上使用 i7-13650HX 和 RTX 4060，原生 AVX2＋GPU 达到 **64.33 ms/帧**，同条件 OpenCV 双线程为 78.81 ms/帧，快 **18.4%**，CPU 核时少 **41.5%**。
- 最新 N6（C3）进一步压缩 CPU 匹配代价的存储空间，电脑上的等价性验证和短测已经通过，RK3576 原生性能仍待实板复核。

这些都是离线完整深度链路的短测结果。当前 RK3576 已达到约 2.43 帧/秒的短测吞吐水平，持续满载、全新场景与真实距离精度仍需进一步验证。

## 一、为什么要自己做 SGBM

OpenCV 的 SGBM 已经很成熟，但在嵌入式设备上，大量计算集中在 CPU。对于无人机，CPU 还需要运行视觉定位、规划等程序，因此我们既希望缩短深度计算时间，也希望降低 CPU 的累计占用。

原来的 GPU 方案虽然节省 CPU，但左右两次匹配依次在 GPU 执行。现在将左图匹配交给 GPU，右图匹配交给 CPU，两边同时运行。匹配完成后进行去噪、左右一致性检查和深度输出。

```mermaid
flowchart LR
    A["左右双目图像"] --> B["GPU · 左视差"]
    A --> C["CPU · 右视差"]
    B --> D["左目去噪"]
    C --> E["右目去噪"]
    D --> F["左右一致性检查"]
    E --> F
    F --> G["三维深度点"]
```

CPU 在 ARM 上使用 NEON，在 x86 上使用 AVX2，利用 SIMD 指令一次处理多个视差。GPU 使用 OpenCL，按图像行块计算，复用设备缓冲区，减少重复分配和不必要的读写。

## 二、在 RK3576 上是怎么一步步提速的

硬件为 RK3576（AArch64、Mali-G52），OpenCV 4.5.4。主要实验参数为 816×608 灰度图、128 个视差、5×5 匹配窗口、三条 SGM 聚合路径，P1/P2 为 200/800，左右一致性阈值 1.5 像素，去噪 100/2，深度范围 0.4～8 m，采样步长 4。

### 1. 从 CPU 或 GPU 单独计算到两者并行

在更早的 V2.7 中，我们先优化了 GPU 左右匹配代价复用、边界补算、并行去噪和水平聚合。2026-12-17 的 RK3576 单轮筛选中，C0 为 965.53 ms/帧，G27 为 829.22 ms/帧（快 14.1%），CPU 核时从 111.46 降到 81.28 核毫秒。V2.8 的 H5 水平内核合并在 Mali-G52 上比 G27 慢 10.05 ms，且新增 5.38 MiB GPU 缓冲，因此板端方案避免开启 H5。该次筛选三组均通过黄金检查，第二轮镜像测速未完成。

下表来自同一批 7 对历史真实双目图像的早期板端筛选，每组预热 2 帧，正式计时 5 帧。

| 方案 | 平均整帧耗时 | CPU 核时/帧 |
|---|---:|---:|
| OpenCV 双线程 | 509.57 ms | 997.47 ms |
| 自研 CPU 左右顺序计算 | 979.19 ms | 993.14 ms |
| 自研 CPU 左右并行 | 702.30 ms | 1411.14 ms |
| 自研 GPU 流式 C0 | 995.18 ms | 106.08 ms |
| 自研 GPU G27 | 878.37 ms | 76.05 ms |
| 初始 CPU/GPU 混合方案 A | 558.35 ms | 623.88 ms |

早期纯 GPU 方案的 CPU 占用很低，但整帧等待时间较长。CPU/GPU 分工后，与同批 G27 相比，方案 A 每帧少等待约 320 ms，随后继续优化 CPU 和 GPU 的计算路径。

### 2. N3、N4、G2 的板端进步

| 阶段 | 主要改进 | RK3576 平均整帧耗时 |
|---|---|---:|
| N3 | 窄位宽 NEON 窗口直接参与聚合，去掉重复的 32 位到 16 位转换 | 480.18 ms |
| N4（C1＋G1） | CPU 用 NEON 滑窗复用邻近数据，GPU 用局部缓存加速垂直路径和视差选择 | 453.21 ms |
| N5（G2） | GPU 垂直窗口一次处理 4 个视差，减少读取和地址计算 | 411.15 ms |

上表是各阶段的历史短测汇总。N3 来自另外 12 对历史图像的 review 复核（2 预热、10 计时），N4/G2 来自 screen 7 对图像的冷却短测，均为两轮反向顺序测试（每轮 2 预热、5 计时）。下面列出各阶段的实际同批对照。

- **N3** 在 review 复核中达到 480.18 ms/帧、P95 为 482.52 ms。相对同批较快的 OpenCV（493.14 ms），每帧快 12.96 ms、CPU 核时从 966.56 降到 474.42 核毫秒，节省 50.9%。
- **N4** 的冷却复测中，N3 两轮平均 480.76 ms，N4 平均 453.21 ms，快 27.54 ms（5.73%）。相对当次较快的 OpenCV（511.55 ms）快 11.4%，10 个正式计时帧全部低于 500 ms。
- **G2** 在后续同轮对照中，N4 平均 446.17 ms，G2 平均 411.15 ms，快 35.02 ms（7.85%）。10 个正式计时帧中最慢为 415.32 ms。

G2 的板端代表性结果如下，OpenCV 取同一实验会话中较快的双线程冷却对照，OpenCV 绑在 CPU4–7 大核组，自研方案使用 4 线程配置。

| 指标 | OpenCV 双线程 | 自研 G2 | 自研收益 |
|---|---:|---:|---:|
| 整帧平均耗时 | 511.55 ms | **411.15 ms** | 快 100.40 ms（19.6%） |
| CPU 核时/帧 | 1002.77 ms | **472.46 ms** | 少用 530.31 核毫秒（52.9%） |
| 短测 P95/最大 | 516.57 ms | 415.32 ms | 少等待 101.25 ms |

CPU 核时是进程所有线程累计使用 CPU 的时间。两个 CPU 核并行运行 100 ms，会产生约 200 核毫秒。整帧耗时是实际等待深度结果的时间，越低代表出结果越快。

### 3. CPU 和 GPU 究竟少做了多少工作

以下为分别开启 profiling 的匹配构建结果，单位是每帧毫秒，C 为 CPU 核时，G 为 GPU 设备命令执行时间之和。CPU 与 GPU 可以重叠执行，因此 C＋G 表示资源时间总开销，实际整帧延迟单独测量。

| 实验 | C | G | C＋G | 相对该轮基线 |
|---|---:|---:|---:|---:|
| N4 实验 N3 基线 | 493.67 | 455.07 | 948.74 | — |
| N4（C1＋G1） | 472.06 | 397.27 | 869.33 | 降 8.37% |
| N5 实验 N4 基线 | 472.47 | 392.09 | 864.56 | — |
| G2 | 479.41 | 347.17 | 826.58 | 降 4.39% |

- N4 的 CPU 右目聚合约从 195.56 ms 降到 176.67 ms，GPU 的垂直路径与视差选择约从 158.41 ms 降到 110.92 ms。
- G2 的 GPU 窗口阶段从 78.94 ms 降到 31.72 ms，少了 47.22 ms（59.8%），显式 GPU 缓冲区仍为 19.85 MiB。
- G2 后 GPU 左目匹配约 374.8 ms，CPU 右目匹配约 381.1 ms，右目 CPU 已成为新的提速重点。
- 保留 CPU 核时与内存占用的权衡。N3 review 中进程峰值 RSS 约 294 MiB，OpenCV 约 79 MiB。G2 显式 GPU 缓冲区为 19.85 MiB，进程 RSS 与设备缓冲区采用不同统计口径。

G2 的整帧延迟与 GPU 时间达到本轮阶段目标，C＋G 降幅 4.39% 距冻结的 5% 工程线仍有差距，因此它是优先研究候选。C2 曾尝试把视差最小值选择融合进 NEON 聚合，选择阶段虽省时，聚合整体却变慢，已淘汰，默认关闭。板端长时间连续满载时曾发生温控降频，正式结论依据冷却后的有效短测数据。

## 三、最新 N6 优化：让 CPU 少读写数据

每个像素会计算一组匹配代价，之后还需要累加邻近像素的代价。此前用 32 位整数保存每行原始 BT 匹配代价。当前参数下，单个 BT 代价最大为 189，可以完整放进 8 位无符号整数；窗口累加使用 16 位整数也能容纳安全范围内的结果。

N6（C3）将 CPU 右目原始 BT 行缓冲改为 uint8，水平窗口累加改为 int16。右目有效列数为 688，原始 BT 缓冲从 417,792 B 缩到 88,064 B，减少 78.9%。整套 CPU 工作区从 10,328,584 B 减到 9,997,832 B，一共少用 323 KiB。

由于 RK3576 暂未连接，先在 i7-13650HX 电脑上用 SIMDe 执行原 NEON 运算，并使用 RTX 4060 执行左目 GPU 算法。以下为两轮电脑短测结果。

| 指标 | G2 | C3 | 降幅 |
|---|---:|---:|---:|
| BT＋窗口 | 49.70 ms | 41.06 ms | 17.4% |
| 整帧平均 | 105.37 ms | 99.80 ms | 5.3% |
| CPU 核时（快速队列） | 129.29 ms | 122.38 ms | 5.3% |
| CPU＋GPU 资源时间（profiling） | 142.08 ms | 132.79 ms | 6.5% |

C3 两轮中均取得 CPU 和 BT＋窗口收益，7 对图像的输出完全一致。同批电脑 OpenCV 平均 74.48 ms，SIMDe 下的 C3 仍有延迟差距。模拟 NEON 路径的耗时适合在电脑上筛选优化趋势，实际 ARM 指令性能需要 RK3576 验证，因此 C3 保持默认关闭。

## 四、电脑原生 AVX2 方案

电脑使用 i7-13650HX、RTX 4060 Laptop GPU、OpenCV 4.5.4。原生 AVX2 在右目 CPU 实际执行，左目使用 G2 GPU 路径，四个独立 P 核 CPU 0/2/4/6 绑核。两组各运行两轮，每轮预热 2 帧、计时 5 帧。

| 指标 | OpenCV 双线程 | 自研 AVX2＋GPU | 自研收益 |
|---|---:|---:|---:|
| 平均整帧耗时 | 78.81 ms | **64.33 ms** | 快 14.48 ms（18.4%） |
| P95/最大耗时 | 102.43 ms | 66.13 ms | 少等待 36.30 ms |
| CPU 核时/帧 | 148.91 ms | 87.09 ms | 少用 61.82 核毫秒（41.5%） |

在这台电脑上，自研方案的短测平均吞吐约 15.5 帧/秒。

## 五、优化之后结果有没有变化

每轮优化都保留标量参考实现作为对照。固定点视差 Q4、左右一致性决策、七项输出计数、有序 XYZ 深度点都做了核对。

- RK3576 N3 的 screen 7 对和 review 12 对历史真实图像合计 19/19 对通过黄金结果检查。N4、G2 的 screen 候选各 7/7 对检查通过。
- N6 电脑测试中，NEON（SIMDe）内核 7,770 个用例、536 个参考与中间量对照、2,200 个去噪用例、80 对管线测试通过，实际 GPU 中间量测试通过。
- N6 电脑上的 N4、G2、C3、原生 AVX2 四组各 7/7 对黄金检查通过，额外有效掩码和无效像素数一致。

黄金结果说明优化前后算法输出保持一致。真实场景距离精度、漏测、误测还需要带真值的独立数据验证。CPU 与 GPU 的分工与开关都可以调整，当前优先复现实板通过冷却延迟验证的 N4，G2 用于进一步提速研究，C3 用于下一轮实板验证，原生 x86 使用 G2＋AVX2。

## 六、编译和运行

### 环境

- Linux、支持 C++17 的编译器、CMake 3.16+。
- OpenCV 开发库（core、imgproc、imgcodecs、calib3d）。
- OpenCL 头文件、动态库和 GPU 驱动。
- CMake 可发现的 uav_nav SDK，提供 `uav_nav::framework`。通过 `CMAKE_PREFIX_PATH` 或 `uav_nav_DIR` 指定安装位置。

本项目保留按普通 CMake 构建的入口。为了复现实验，提供 [experiment/build.sh](experiment/build.sh)，它统一设置优化开关和工作区复用参数。

```bash
# RK3576：冷却短测通过的 N4
bash experiment/build.sh N4 build-N4 -DCMAKE_PREFIX_PATH=/path/to/uav_nav/sdk

# RK3576：更快的 G2 研究候选
bash experiment/build.sh G2 build-G2 -DCMAKE_PREFIX_PATH=/path/to/uav_nav/sdk

# RK3576：待实板复核的 N6 C3
bash experiment/build.sh C3 build-C3 -DCMAKE_PREFIX_PATH=/path/to/uav_nav/sdk

# x86 电脑：原生 AVX2＋GPU，使用本机指令集
bash experiment/build.sh G2 build-G2 -DCMAKE_PREFIX_PATH=/path/to/uav_nav/sdk -DCMAKE_CXX_FLAGS=-march=native
```

`N3`、`N4`、`G2`、`C3` 和历史失败组 `C2` 都有固定的编译开关。普通 CMake 配置下 N4/N5/N6 的新增实验开关保持关闭。C3 需要 ARM NEON 和满足窄位宽约束的配置。x86 原生构建使用 AVX2，不会启用 NEON C3。

主程序为对应目录下的 `custom_benchmark`，数据目录结构如下，`pairs.txt` 每行填一个左右目录共有的文件名。

```text
dataset/
├── pairs.txt
├── left/
└── right/
```

默认标定见 [calibration.hpp](calibration.hpp)。使用自己的相机数据时，需要保证图像尺寸、双目校正和标定参数相匹配。

### 使用自己的数据运行

以下环境变量对应实验中使用的 GPU 配置，使用新终端运行，GPU 设备名称可由 `clinfo -l` 查看。最后的参数依次为数据目录、线程数、缩放倍率、预热帧数、计时帧数、视差数、后端、聚合路径数、左右并行模式。

```bash
env V24_SPECKLE_OPT=1 SGBM_CL_DEVICE=Mali SGBM_PROFILE=0 \
  SGBM_STREAM_TILE=32 SGBM_STREAM_RING=1 SGBM_CL_WG=16 SGBM_CL_LAYOUT=4 \
  AI1_BT_BLOCK_REGISTER_X=16 AI1_BLOCK_SLIDE_Y=4 AI1_WTA_COOP_LANES=4 \
  SGBM_SGM_BIDIR_H=1 SGBM_SGM_WG_H0=32 SGBM_SGM_MODE_V=4 \
  SGBM_SGM_SUB_WG_V=8 SGBM_SGM_WG_V=16 SGBM_SGM_ROLLING_MIN=1 \
  SGBM_SGM_COALESCED_SUB8=1 SGBM_SGM_PREFETCH_C=2 SGBM_SGM_FUSE_WTA=1 \
  SGBM_SGM_HOST_OPT=1 SGBM_OMIT_BT_SCRATCH=1 SGBM_SGM_BIDIR_H_V27=2 \
  build-G2/custom_benchmark /path/to/dataset 4 1 2 5 128 split_a_neon 3 1
```

电脑上将设备名换为 `NVIDIA` 等实际 OpenCL 设备，并将后端换为 `split_a_avx2`。OpenCV 对照可这样运行：

```bash
V24_SPECKLE_OPT=1 SGBM_PROFILE=0 \
  build-G2/custom_benchmark /path/to/dataset 2 1 2 5 128 opencv 3 0
```

程序输出逐帧 CSV。主要字段 `submit_wait_ms` 是完整帧耗时，`cpu_ms` 是 CPU 核时。设置 `SGBM_PROFILE=1` 可查看分阶段和 GPU 事件时间。

### 正确性检查与受控实验

```bash
ctest --test-dir build-G2 -R 'custom_reference_equivalence|custom_neon_kernels|speckle_equivalence|single_frame_pipeline' --output-on-failure
python3 experiment/run_n6.py --phase selftest
```

[experiment/run_n6.py](experiment/run_n6.py) 是板端审计、profiling、快速队列与持续热负载运行器，保留输入及黄金 SHA256 校验、温控采样和预算限制。正式实验需要数据目录额外提供 `pairs.csv`（name、left_sha256、right_sha256）和按文件名索引的 `gold.json`（L、R、lr、counts、xyz 五项哈希）。历史原始图像及黄金文件留在实验工作区。

```bash
# RK3576 G2 黄金审计，使用已有历史黄金的数据目录
python3 experiment/run_n6.py --phase audit --binary build-G2/custom_benchmark \
  --data /path/to/screen --output results-g2-audit --group G2 \
  --device Mali --expect-marker 'box_v kernel=box_v_stream_slide_vec4 calls=19'

# RK3576 G2 冷却快速队列测量
python3 experiment/run_n6.py --phase speed --binary build-G2/custom_benchmark \
  --data /path/to/screen --output results-g2-speed --group G2 \
  --device Mali --thermal-gate --max-start-gpu-mc 66000 --warmup 2 --frames 5

# 电脑原生 AVX2 受控短测
python3 experiment/run_desktop.py --phase speed --binary build-G2/custom_benchmark \
  --data /path/to/screen --output results-avx-speed --group G2 \
  --backend split_a_avx2 --device NVIDIA --warmup 2 --frames 5
```

使用 N3 构建进行审计时，额外指定 `--ud-kernel path_ud_wta8_16 --path-slide 0`。

电脑验证 C3 的 NEON 运算时，可在安装 SIMDe 头文件的电脑上创建独立测试工作树并应用 [SIMDe 测试补丁](experiment/simde-x86.patch)。补丁只用于电脑测试，正常源码继续使用原生 ARM NEON 入口。

```bash
git worktree add --detach ../sgbm-simde-test HEAD
cd ../sgbm-simde-test
git apply experiment/simde-x86.patch
bash experiment/build.sh C3 build-C3 -DCMAKE_PREFIX_PATH=/path/to/uav_nav/sdk -DCMAKE_CXX_FLAGS=-march=native
ctest --test-dir build-C3 -R 'custom_neon_kernels|custom_reference_equivalence' --output-on-failure
```

## 七、代码目录

- `v1.5/source/` 包含 SGBM 算法、AVX2/NEON 内核、OpenCL GPU 内核、深度适配器和正确性测试。
- `experiment/` 包含可选优化组构建、审核与测量脚本、电脑 NEON 等价性测试补丁。
- `vendor/` 包含 Eigen、VIO 接口、uav_nav 等依赖源码。
- `fisheye/` 保留之前的鱼眼柱面适配代码，详见[鱼眼适配说明](fisheye/README.md)。本 README 的板端速度结果对应 816×608 常规双目测试配置。

原始统计依据为 2026-12-17 的 V2.8 板端筛选报告、2026-12-19 的 N3 实板复核报告、N4/N5 实板优化报告及 N6 电脑端验证报告。大型数据、编译产物、逐帧日志与实验快照留在本地实验工作区。

当前阶段目标是在确认 C3 原生 RK3576 收益后，继续减少 CPU 核时至 450 ms 以下、CPU＋GPU 总资源时间至 800 ms 以下，并验证持续热负载与全新标定匹配的双目序列。长期 CPU 核时目标为 250 ms/帧。
