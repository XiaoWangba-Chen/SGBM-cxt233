# AI 2 V2.2 实验 D：Host 调度、Event 依赖与时间线剖析报告 (`AI2_V22_EVENT_SCHEDULE.md`)

## 1. Host 侧 OpenCL API 全链路逐项审计

对 [opencl_sgm.cpp](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.2-sgm-fusion/v1.5/source/opencl_sgm.cpp) 与 [stereo_depth_adapter.cpp](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.2-sgm-fusion/v1.5/source/stereo_depth_adapter.cpp) 中全部 8 类 Host 交互点的审计结论与处置如下：

| 审计项目 | 原始 V2.0 / V2.1 行为 | 必要性与缺陷分析 | V2.2 (`SGBM_SGM_HOST_OPT=1`) 处置 |
|---|---|---|---|
| **1. `clFinish`** | 仅在析构函数 `~OpenClSgm()` 中调用 | 热路径零 `clFinish`；切换 Profiling / Fast 队列时仅在模式变更帧做一次安全排空 | 稳态帧 **`0` 次 `clFinish`** |
| **2. 阻塞式 `clEnqueueReadBuffer`** | 正式路径采用 `CL_FALSE`（异步），仅单元测试 `debug_wta` 用阻塞 | 正式路径每侧末尾仅 `1` 次异步 `ReadBuffer(out_, 2*W*H = 992 KiB)` | 保持异步 `CL_FALSE`（每帧 `2` 次） |
| **3. 阻塞式 `clEnqueueWriteBuffer`** | 正式路径采用 `CL_FALSE`（异步）；开启 `REUSE_GPU_FEATURES=ON` 时仅左图上传 `a_, b_`（`2 × 496 KiB`），右图零上传 | 已无阻塞写与右图重复上传 | 保持左图异步上传、右图零上传 |
| **4. `clWaitForEvents` 与冗余 `pred` 等待链** | ① 每侧末尾 `wait()` 调用 `1` 次 `clWaitForEvents`（共 `2` 次/帧，必需：后续 CPU `filterSpeckles` 立即读取 `disp`）；<br/>② **缺陷**：每次 `launch`/`read`/`fill`/`copy` 在 **In-Order 顺序队列**上仍显式传入 `event_wait_list = &pred`（`270` 次/帧），且在 `timing == nullptr`（非 Profile 生产模式）下仍创建 `274` 个 `cl_event` 并调用 `548` 次 `clGetEventProfilingInfo` | OpenCL 1.2 规范 §5.11 保证同一顺序队列天然按入队顺序串行可见，显式 `pred` 纯属冗余驱动图开销；非 Profile 模式无需中间 Event | ① 消除 In-Order 队列 `100%` 冗余 `pred` 等待链；<br/>② 新增非 Profile 队列 `queue_fast_`，`Profile=0` 时中间 `cl_event` 从 `274` 降至 **`2` 个/帧（`-99.3%`）**，`clGetEventProfilingInfo` 降至 **`0` 次** |
| **5. 重复 `clSetKernelArg` 与 `getenv`** | 每 Tile 循环内重绑全部不变参数（约 `2,750–3,200` 次/帧），`dispatch_sgm_direction` 内调用 `std::getenv` 约 `912` 次/帧 | `bt_`（14 参中 12 静态）、`box_h`（6 参中 5 静态）、`box_v`（`T=32` 整除 `608` 时全部 7 参恒定）、`bidir_h`（全部 11 参恒定）、`ud_wta`（25 参中 21 静态）无需重复绑定 | 入口单次构造 `SgmEnvPlan`（`getenv` `-97%`），引入 `BidirArgCache` / `SubArgCache` / `UdWtaArgCache` / `UdGrpArgCache`，每帧 `clSetKernelArg` 压降至 **`~152` 次（`-94.5%`）** |
| **6. Device Buffer 分配** | `key_` 匹配时完全复用持久化 Buffer | 稳态帧零 `clCreateBuffer` / `clReleaseMemObject` | 保持 **`0` 次稳态分配** |
| **7. Tile 间 Host 等待** | 19 个 Tile 连续异步入队，Tile 间零 Host 等待；但原代码在全部 19 个 Tile 入队完才隐式提交 | Tile 0 入队后未及时 `clFlush` 会造成 CPU 入队初期 GPU 空闲 | 在 `tileIndex == 0` 完成后执行单次 `clFlush(active_q_)`，实现 CPU 后续入队与 GPU Tile 0 执行流水重叠 |
| **8. 跨 Tile 数据依赖** | `U→D` 通过 `rolling_`（及 `rolling_min_`）跨 Tile 传递末行状态；Ring 模式下 `box_h` 通过 `haloRing_` 传递 `2r` 行 | 同一顺序队列严格保证 Tile `k` 写完 `rolling_` 后 Tile `k+1` 才开始读取，无需任何 Host 介入等待 | 顺序队列硬件保障 100% 跨 Tile 一致性 |

---

## 2. 每帧 270 次 Kernel 启动的必要性拆解与削减路径

以基准 `T = 32`（`H = 608`，每侧 `19` 个 Tile，双侧共 `38` 个 Tile）为例，原始 **`270` 次 `clEnqueueNDRangeKernel`** 的精确构成为：

| 阶段模块 | 原始启动次数 (`T=32`) | 是否必需 / 可削减性判定 | 削减技术手段 | V2.2 AI 2 独立分支 (`T=32` / `T=64`) | AI 1 + AI 2 联合集成后 (`T=32` / `T=64`) |
|---|---:|---|---|---:|---:|
| **图像特征生成** (`feature_center` + `bounds`) | `4` 次（仅左图首遍，右图复用） | 可合并为 1 个 Kernel（省 2 次），占比 `<1.5%` | 保持稳定契约不变 | `4` / `4` | `4` / `4` |
| **BT 代价** (`bt`) | `38` 次（每 Tile 1 次） | 与 `box_h` 存在融合空间（AI 1 职责） | AI 1 `AI1_BT_BLOCK_REGISTER_X=16` 寄存器条带融合 | `38` / `20` | **`38` (BT+BoxH 合一)** / **`20`** |
| **水平盒滤波** (`box_h`) | `38` 次（每 Tile 1 次） | 被 AI 1 `bt_box_h_register` 吸收消除 | AI 1 融合消除 `-38` 次 | `38` / `20` | **`0`** / **`0`** |
| **垂直盒滤波** (`box_v`) | `38` 次（每 Tile 1 次） | **Tile 内必需边界**（产出三方向共享的 `cost_`） | 保持每 Tile 1 次（AI 1 `slide_y=4` 提速） | `38` / `20` | `38` / `20` |
| **SGM 水平聚合** (`L→R` + `R→L`) | `76` 次（每 Tile 2 次） | **可减半**：同一行 `L→R` 与 `R→L` 读取同一行 `cost_` | AI 2 `BIDIR_H=1` 同 WG 对向会合消除 `-38` 次 | **`38`** / **`20`** | **`38`** / **`20`** |
| **SGM 垂直聚合** (`U→D`) | `38` 次（每 Tile 1 次） | **Tile 内必需**（正交依赖完整水平和 `S_horiz`） | 与 WTA 融合（`A1`） | **`38`** / **`20`** | **`38`** / **`20`** |
| **视差选择** (`wta_tile16`) | `38` 次（每 Tile 1 次） | **可完全消除**（在 `U→D` 寄存器内直接完成） | AI 2 `FUSE_WTA=1` (`A1`) 消除 `-38` 次 | **`0`** / **`0`** | **`0`** / **`0`** |
| **总计 Kernel Launches / 帧** | **`270` 次** | 在 `T=32` 不改分块下最多可削减 `114` 次（`-42.2%`） | 算子融合 + 可选 `T=64` 分块折半 | **`194` (`-28.1%`)** / **`104` (`-61.5%`)** | **`156` (`-42.2%`)** / **`84` (`-68.9%`)** |

此外，在非 Kernel 入队命令上，`HOST_OPT=1` + `A1 (flags & 8)` 还消除了每帧 `2` 次 `clEnqueueFillBuffer(rolling_)` 与 `2` 次 `clEnqueueFillBuffer(out_)`，使非 Kernel 辅助入队仅剩左图 `2` 次 `WriteBuffer` 与双侧 `2` 次 `ReadBuffer`（全帧仅 `4` 条 DMA 命令）。

---

## 3. Kernel Event 合计、GPU 时间线跨度与 Processing 墙钟时间实测拆解

我们在 `OpenClSgm::profile()` 中基于硬件纳秒时间戳精确提取了每侧第一个命令启动时刻 $\min_i t_{\text{start},i}$ 与最后一个命令完成时刻 $\max_i t_{\text{end},i}$，严格区分以下四个物理量（双侧合计，`5+70` 正式实测均值，来源：`formal_5plus70.json`）：

1. **`Kernel Event 合计` (`kern_event_sum_ms`)**：全部计算 Kernel 的 $\sum (t_{\text{end}} - t_{\text{start}})$。
2. **`All Event 合计` (`all_event_sum_ms`)**：计算 Kernel + H2D/D2H/Fill/Copy 的 $\sum (t_{\text{end}} - t_{\text{start}})$。
3. **`GPU 时间线跨度` (`gpu_span_ms`)**：$(\max t_{\text{end}} - \min t_{\text{start}})_L + (\max t_{\text{end}} - \min t_{\text{start}})_R$；其与 `all_event_sum_ms` 之差即为 **`GPU 硬件调度间隙` (`gpu_gap_ms`)**。
4. **`Processing 墙钟时间` (`processing_ms`)**：Adapter 端到端实测墙钟时间 = `CPU Remap` + `GPU 执行与未隐藏入队等待` + `CPU Speckle 连通域滤波与格式转换` + `CPU LR 一致性与三维投影 (post_ms)`。

| 平台与配置 (`5+70` 正式验证) | Launches | `Kernel Event 合计` (ms) | `All Event 合计` (ms) | **`GPU 时间线跨度` (ms)** | `GPU 调度间隙` (ms) | CPU `Remap + Speckle + Post` (ms) | Host `Enqueue / Wait` (ms) | **`Processing 墙钟` Mean / P50** (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RTX `V20-B1-T32`** | `270` | `117.359` | `117.666` | **`118.269`** | `0.603` (`2.2 µs`/lch) | `1.18 + 12.49 + 0.19 = 13.87` | `1.93 / 117.02` | **`134.335 / 134.304`** |
| **RTX `V21-CandB-T32`** | `270` | `50.520` | `50.832` | **`51.447`** | `0.615` (`2.3 µs`/lch) | `1.38 + 12.64 + 0.20 = 14.22` | `1.97 / 50.19` | **`67.944 / 67.844`** |
| **RTX `V21-CandC-T32`** | `232` | `40.480` | `40.787` | **`41.352`** | `0.566` (`2.4 µs`/lch) | `1.37 + 12.58 + 0.20 = 14.15` | `1.71 / 40.34` | **`57.783 / 57.616`** |
| **RTX `V22-CandC-A1-T32` (`Prof=1`)** | **`194`** | **`38.051`** | **`38.355`** | **`38.811`** | **`0.456`** | `1.22 + 12.70 + 0.19 = 14.12` | **`1.42 / 38.00`** | **`55.060 / 54.974`** |
| **RTX `V22-CandC-A1-T32` (`Prod`)** | **`194`** | *(无 Event)* | *(无 Event)* | *(无 Event)* | — | `~14.1` | *(零查询)* | **`54.428 / 54.372` (`-0.63 ms`!)** |
| **RTX `V22-CandC-A1-T64` (`Prof=1`)** | **`104`** | **`31.981`** | **`32.283`** | **`32.641`** | **`0.357`** | `1.39 + 12.44 + 0.18 = 14.01` | **`0.85 / 32.57`** | **`48.938 / 48.733`** |
| **RTX `V22-CandC-A1-T64` (`Prod`)** | **`104`** | *(无 Event)* | *(无 Event)* | *(无 Event)* | — | `~14.0` | *(零查询)* | **`48.429 / 48.286` (`-0.51 ms`!)** |
| **Intel `V20-B1-T32`** | `270` | `1608.787` | `1608.974` | **`1613.723`** | `4.750` | `1.27 + 12.46 + 0.18 = 13.91` | `984.90 / 628.88` | **`1629.727 / 1605.156`** |
| **Intel `V22-CandC-A2-T32`** | `232` | `1397.229` | `1397.598` | **`1404.342`** | `6.744` | `1.41 + 12.60 + 0.18 = 14.19` | `745.10 / 662.63` | **`1423.656 / 1425.960`** |
| **Intel `V22-CandC-A1-T64` (`Prod`)** | **`104`** | *(无 Event)* | *(无 Event)* | *(无 Event)* | — | `~14.1` | *(零查询)* | **`1122.023 / 953.277`** |

### 时间线关键洞见
1. **为什么 `enqueue_ms + wait_ms` 不能与 `gpu_span_ms` 相加，而约等于 `gpu_span_ms`？**
   - 在 RTX 上（如 `CandC-A1-T64`）：`enqueue_ms (0.848 ms)` 在 Tile 0 `clFlush` 后即与 GPU 执行完全并行重叠，故 `enqueue_ms` 被隐藏在 `gpu_span_ms (32.641 ms)` 内部，`processing_ms (48.938 ms) ≈ gpu_span_ms (32.641 ms) + CPU 串行段 (Remap + Speckle + Convert + Post ≈ 16.3 ms)`。
   - 在 Intel UHD `T=32` 上：驱动在 `enqueue` 阶段中途阻塞提交前序批次，GPU 在 `enqueue` 阻塞期间已经在后台跑完了大半帧（如 `V20-B1`：`enqueue = 984.90 ms` + `wait = 628.88 ms` = **`1613.78 ms`**，与硬件实测 **`gpu_span_ms = 1613.72 ms`** 吻合到 `0.06 ms` 以内！）。
2. **`queue_fast_` 无 Event 生产模式的净收益**：切入非 Profiling 队列并省去每帧数百个 `cl_event` 分配/查询/释放后，RTX `T=32` 再降 **`0.632 ms/帧`**、`T=64` 再降 **`0.509 ms/帧`**；在单核主频更低的 RK3576 Cortex-A72 上，消除 `~3,000` 次 `clSetKernelArg` 与 `548` 次 Event 查询的驱动用户态收益将更为直接。
