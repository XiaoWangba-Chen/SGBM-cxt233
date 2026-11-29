# AI 1 V2.2 Block 优化

## 共同基线和执行设置

本实验从 AI 1 有效提交 `1da697eb92234451a356d8dbe43785455ed0d0d5` 派生。使用 hover35、816×608、D=128、K=5、P1=200、P2=800、三条 SGM 路径、T=32、`SGBM_CL_WG=16`、左右双侧匹配和 streaming ring。构建开启串行左右 workspace sharing、GPU feature reuse、horizontal/S workspace reuse；短筛为 5 warmup + 20 帧，正式对照为 5 + 70 帧。所有 GPU 工作均由 `/tmp/sgbm-local-benchmark.lock` 独占锁保护。设备是 RTX 4060 Laptop GPU，OpenCL C 1.2。

本机实际报告的共享 workspace 峰值为 23,989,000 B，270 launches。AI2 的 RK3576 历史 Buffer 为 23,287,304 B（22.205 MiB）；它是另一设备/构建的记录，本地计数不冒充为同一值。此次候选没有增加分配或启动次数。

## 实现

原 `box_h_stream` 为每个 `(row,x,d)` work-item 独立读取 K 个 BT 字节。新增可选 `box_h_stream_slide`：一个 work-item 负责一个 `(row,d,x-block)`，先初始化 clamped K 点窗口，再以“减去离开值、加上进入值”推进。`AI1_BLOCK_SLIDE_X=2/4/8/16` 选择每个 work-item 连续处理的 x 数；默认值不改变，仍走原始 kernel。连续 disparity work-item 排布和 horizontal Buffer 布局保持原样。只应用于 streaming ring horizontal Block 阶段。

以 K=5 的内部区域做源码级流量估算：原版每个输出读取 5 个 BT 字节；x8 平均为 `(5+2×7)/8=2.375` 字节，x16 为 `(5+2×15)/16=2.1875` 字节，对应该阶段理论 raw 读取数分别降低 52.5% 和 56.25%。估算未计 cache、边界重复及调度代价；BT raw 写入、horizontal 写入、垂直读取和 Buffer 生命周期均未变化。实际 RTX Event 测量分别验证了水平 Block 的下降。

## 短筛与正式对照

单位 ms，均为 RTX 4060 本机实测，Event 是每帧双侧汇总；`p95` 为完整 processing p95。

| 方案 | Processing mean / p95 | CPU mean | BT Event | Block Event (H/V) | WTA Event | Buffer | Launches |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 scalar 基线，20 帧复测 | 132.708 / 133.746 | 137.637 | 3.185 | 17.673 (8.462 / 9.211) | 3.727 | 23,989,000 B | 270 |
| A1 旧 BT4 + 请求 Block4 标记，20 帧 | 133.002 / 134.292 | 137.787 | 3.062 | 17.759 (8.501 / 9.257) | 3.747 | 23,989,000 B | 270 |
| A1 V2.2 BT4 + streaming Block4，20 帧 | 125.446 / 126.629 | 129.643 | 3.052 | 11.614 (2.364 / 9.250) | 3.739 | 23,989,000 B | 270 |
| x2，20 帧 | 131.944 / 132.911 | 136.924 | 3.203 | 16.499 (7.241 / 9.256) | 3.744 | 23,989,000 B | 270 |
| x4，20 帧 | 128.045 / 129.367 | 132.367 | 3.197 | 13.703 (4.451 / 9.252) | 3.740 | 23,989,000 B | 270 |
| x8，20 帧 | 127.643 / 129.546 | 132.653 | 3.203 | 12.432 (3.175 / 9.258) | 3.747 | 23,989,000 B | 270 |
| x16，20 帧 | 125.649 / 126.560 | 129.911 | 3.180 | 11.717 (2.509 / 9.206) | 3.718 | 23,989,000 B | 270 |
| A0 baseline，70 帧正式 | 132.258 / 134.116 | 136.728 | 3.196 | 17.748 (8.497 / 9.250) | 3.739 | 23,989,000 B | 270 |
| x8，70 帧正式 | 127.116 / 128.941 | 131.584 | 3.196 | 12.419 (3.169 / 9.250) | 3.738 | 23,989,000 B | 270 |

x8 的 70 帧 processing mean 比 A0 低 3.9%，p95 低 3.9%，CPU mean 低 3.8%；Block Event 低 30.0%，其中水平 Event 低 62.7%，垂直不变。端到端差值是本机硬件实测，不外推到 RK3576。BT4 单独缩短 BT Event 约 0.12 ms，但没有端到端收益；streaming ring 分支原本就绕过 `box_h_vec4`，所以 A1 的 Block4 标记并未启用 Block4 kernel。

x16 在短筛最优，但未完成其自身 hover35 全量校验，暂不作为已验证候选；x8 完成了正式对照和全量正确性验证。

V2.2将BT4与适配ring路径的Block4同时启用，T5合成正确性32组通过。短筛相比同轮A0信号更快，但不如BT+Block register融合的A4最终候选；未投入hover35全量。

## 正确性和资源

x8 在多 tile 测试（stream tile=5，故覆盖跨 tile ring halo）及 hover35 左右两侧通过。结果逐元素比较 raw Block cost、sum、三个方向状态/最小值、WTA、uniqueness/subpixel、pre-speckle 与最终 Q4：37,599,100,299 个比较，0 mismatch。合成组包含窄边界、奇偶/不同宽度、D=2…256、K=3…15，以及 int16/int32 路径。

V2.2 垂直 rolling y4 与水平 x8 联用，T=5 ring 合成32组及 T32 hover35 左右双侧逐中间量校验均通过；hover35 组合比较 37,599,100,299 项，0 mismatch。y4 单 kernel 将垂直 Block Event 从约9.25 ms 降至4.577 ms。x8+y4+WTA4 的5+70正式组为 E2E mean/p95 119.701/121.133 ms，CPU 124.078 ms，BT 3.195 ms，Block 7.746 ms（H 3.169、V 4.577）。峰值设备分配仍23,989,000 B，启动数270。原始数据在 `v1.5/results/v22-x8-y4-wta4-formal70.json`。

最终 A4 BT register16 与水平 Block 融合后，垂直 y4 Event 4.590 ms；融合水平核另报4.570 ms。组合5+70 E2E 117.803/119.324 ms，50+525为117.913/119.455 ms，232 launches。相对 x8+y4独立水平/BT方案，融合省两侧每个tile上的BT与水平Block启动。buffer allocation保持23,989,000 B，因为BT scratch仍被 SGM路径使用。详见 `AI1_V22_FUSION_OPT.md`。

编译器查询记录 `box_h_stream_slide`：最大 WG 256、reported local memory 1 B、private memory 0 B、preferred multiple 32；这是驱动查询值，不代表对所有 GPU 的资源占用推断。此 kernel 不用显式 local memory 或 barrier。GPU 数据来自锁内实测。Intel UHD 只跑了共同基线短筛（processing mean 3800.601 ms、p95 5095.346 ms，波动较大），尚无可靠候选 A/B；未用 Intel 数据支持收益结论。

原始逐帧数据和正确性摘要在 [`AI1_V22/block-results`](AI1_V22/block-results/)。本实验未连接 RK3576。
