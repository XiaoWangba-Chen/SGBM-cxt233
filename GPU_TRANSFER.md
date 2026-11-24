# GPU 传输与调度基线

> V1.2 更正：旧传输程序以5次循环访问仅4项的size/name数组，存在越界，不能据此把bad_alloc归因于容量不足；旧报告部分大小标签及尺寸算术也不准确。本轮已重写、验证并完成传输/调度测试，请使用 [OPENCL_BT.md](OPENCL_BT.md) 和 `v1.2/results/transfer.csv`。下文保留为历史记录。

设备：NVIDIA GeForce RTX 4060 Laptop GPU，OpenCL 3.0 运行时/OpenCL C 1.2；日期 2026-11-24。测试通过 OpenCL 1.2 `clEnqueueWriteBuffer/ReadBuffer`、event profiling 和 `steady_clock` host 计时。每项预热 2 次、测量 6 次（少量样本，仅作量级基线）；enqueue 后显式等 event。`event` 列是 device command event；`host` 列包含 API enqueue、wait 和 host 同步时间。固定 buffer reuse 与每轮创建/释放 buffer 分开测量。CSV 原始数据在 `experiment/results/transfer.csv`。

## 实际尺寸

采用现有 816×608 灰度、D=128：

| 缓冲 | 计算 | 大小 |
|---|---:|---:|
| 左右目输入 | 816×608×2×uint8 | 993,216 B = 0.947 MiB |
| 单行匹配代价 | (816−128+1)×128×uint8 | 88,192 B = 86.1 KiB |
| 完整代价体（朴素 uint8） | 816×608×128 | 63,700,992 B = 60.75 MiB |
| 完整代价体（uint16） | 上述元素×2 | 121.5 MiB |
| 完整视差图 | 816×608×int16 | 993,216 B = 0.947 MiB |
| 五路径整型状态体（朴素 `H×W×D×5×int32` 上界） | 5×63,700,992×4 | 1,274,019,840 B = 1.187 GiB |

生产实现不是朴素全量 volume：它持有 5 行 BT ring、特征面和按行滚动的路径状态。单行代价 86.1 KiB 太小，传输结果会受固定 launch/API 开销主导；本次传输表将约60.75 MiB完整 uint8 代价体和121.5 MiB uint16代价体作为保守回读上界。实际工作区采用行流式缓存，不代表本实现会分配或传输完整 volume。

## 已完成测量

| 数据 | 方向/策略 | Event median ms | Host median ms | 观察 |
|---|---|---:|---:|---|
| 双目输入 0.947 MiB | H2D / reuse | 0.113 | 0.196 | 小帧固定/API 同步开销占比明显 |
| 双目输入 0.947 MiB | D2H / reuse | 0.097 | 0.339 | 输出读回 host wait 增加 |
| 完整 uint8 代价体 60.75 MiB | H2D / reuse | 11.97 | 12.08 | 单向量级约12 ms |
| 完整 uint8 代价体 60.75 MiB | D2H / reuse | 12.01 | 12.16 | 若每帧传回 CPU，传输可能抵消局部加速 |
| 完整 uint16 代价体 121.5 MiB | H2D / reuse | 22.62 | 22.82 | 单向量级约23 ms |
| 完整 uint16 代价体 121.5 MiB | D2H / reuse | 23.36 | 23.56 | 单向量级约24 ms |
| 视差图 0.947 MiB | H2D / reuse | 0.113 | 0.173 | 方向标签对应原始测值 |
| 视差图 0.947 MiB | D2H / reuse | 0.105 | 0.275 | event 样本少，host wait 波动较大 |

测试在五路径状态体分配时遇到 `std::bad_alloc`，故未测状态体传输；成功写出的 CSV 包含双目、完整 volume 和视差图项。每个尺寸每方向只测 6 次有效样本，逐次分配与 reuse 都有记录；短样本不用于细微差异判断。一次性 Context 创建、Program 编译和 Kernel 编译不在逐帧表中。

Smoke kernel 的空载加法示例单次 kernel event 0.0143 ms；host 端到端 3.04 ms（首轮含首次执行/启动影响，不作为稳态均值）。事件同步使用 `clWaitForEvents`；传输 host 时间已经包含同步。空 kernel 连续调度与同步的稳定分布未获得有效保存，因此暂缺。Context/queue 创建与首次编译为一次性开销，后续方案必须在启动时完成并复用。

## 判断

只迁移 BT 且只传入两幅灰度图时，理论输入合计约0.95 MiB；本轮 H2D event median 约0.113 ms、host 约0.196 ms。是否抵消收益取决于 BT 实际 GPU kernel、CPU/GPU 并发流水和同步方式，本阶段没有 BT kernel，不能据此给出加速倍数。若将完整 uint8 代价体每帧传回 CPU，60.75 MiB 单向约12 ms、往返约24 ms；uint16 体单向约23 ms、往返约47 ms。因此 GPU 端应继续消费 Block/路径/WTA，或只读回最终0.95 MiB disparity。完整路径状态体约1.19 GiB 的朴素全量配置接近本设备可用显存/内存管理限制，支持继续采用环形/分块缓冲。

传输结果只用于本机 RTX 4060 的端到端设计参考，不代表 RK3576 的统一内存/带宽或 OpenCL 驱动表现。RK3576 需在目标板用同 API 和相同尺寸重测。
