# AI 1 V2.2 WTA 并行优化

## 实现

原 streaming `wta_tile16/32` 每像素一个 work-item，连续扫描 D=128 两遍：第一遍找最小代价，第二遍找排除 `best±1` 后的最小合法 uniqueness competitor。每个像素只有一个 work-item，因此其 disparity 读取虽然按 d 连续，但同一 warp 的不同 work-item 落在不同像素、地址间隔 D。

新增 `wta_tile_coop16/32`，仅在 `AI1_WTA_COOP_LANES=4/8/16` 且 `SGBM_CL_WG=16` 时启用；默认仍为原 kernel。WG16 时，4 lane 配置使一个 WG 同时处理4像素，每像素4 lane 扫描连续 disparity 子序列，每 lane 保持寄存器局部最小值和索引，再在 local scratch 中做确定性归约。最小代价与 competitor 是两个阶段，因为 competitor 的合法范围依赖已确定的 best。每阶段一次初始化同步和两步归约，共6次 work-group barrier。best tie 时显式比较索引，选最小 disparity。

处理后仍执行原整数 uniqueness 比较和原 Q4 公式，best±1 排除边界不变，输出 invalid 值和 tile 行地址不变。top-four 变量/排序候选始终未启用。

## RTX 4060 测量

共同配置为 hover35、816×608、D128、K5、P1=200、P2=800、T32、WG16、streaming ring、低内存共享 workspace、左右双侧。所有性能测试在 `/tmp/sgbm-local-benchmark.lock` 内执行。短筛 5 warmup + 20 帧；正式对照 5 + 70 帧。单位 ms。

| WTA 映射 | Processing mean / p95 | CPU mean | WTA Event | Block Event | Buffer | Launches |
|---|---:|---:|---:|---:|---:|---:|
| 原 serial WTA + Block x8，20 帧 | 127.643 / 129.546 | 132.653 | 3.747 | 12.432 | 23,989,000 B | 270 |
| 4 lanes/像素，4 像素/WG，20 帧 | 124.585 / 125.860 | 128.931 | 1.402 | 12.418 | 23,989,000 B | 270 |
| 8 lanes/像素，2 像素/WG，20 帧 | 125.218 / 128.130 | 129.497 | 1.844 | 12.420 | 23,989,000 B | 270 |
| 16 lanes/像素，1 像素/WG，20 帧 | 126.199 / 127.153 | 131.006 | 3.092 | 12.418 | 23,989,000 B | 270 |
| 4 lanes/像素，正式 70 帧 | 124.690 / 126.225 | 129.222 | 1.402 | 12.420 | 23,989,000 B | 270 |

正式对照的 serial WTA + Block x8 是 Processing 127.116 / 128.941 ms、CPU mean 131.584 ms、WTA Event 3.738 ms。协作 WTA4 将 WTA Event 降低 62.5%，端到端 processing mean 降低 1.9%、p95 降低 2.1%，launch 和 buffer 不变。相对原 A0 streaming baseline 的 70 帧 processing mean 132.258 ms，Block x8 + WTA4 合计下降 5.7%。这些是本机 RTX 实测，不推算为 RK3576 性能。

共同配置 Buffer 的本机实测为 23,989,000 B；RK3576 历史 22.205 MiB 是独立板端记录，二者分别报告。

## 资源和正确性

RTX 驱动查询 cooperative kernel：最大 WG 256、local memory 196 B、private memory 0 B、preferred multiple 32。WG16 小于该设备报告的 preferred multiple；4 lane 映射是本设备短筛结果，Mali 映射仍待板测。

最终源代码版本下，Block x8 + WTA4 完成 hover35 两侧逐元素验证，`37,599,100,299` 个 cost、sum、SGM path/min、WTA、uniqueness/subpixel、pre-speckle 与最终 Q4 比较，0 mismatch。合成测试覆盖 D=2…256、int16/int32、tie/边界/唯一性条件，并使用 T=5 多 tile ring 验证 tile 交接。详见 [`AI1_V22/wta-results`](AI1_V22/wta-results/)。

加入垂直 rolling y4 后，组合在 T32 ring hover35 两侧仍为37,599,100,299项、0 mismatch。x8+y4+WTA4 的5+70正式测量：E2E mean/p95 119.701/121.133 ms，WTA Event 1.402 ms，CPU mean124.078 ms。此前同低内存配置下 A0 为132.258/134.116 ms；这是约9.5%的主机端完整处理均值降低，不是RK3576结论。新组合原始结果见 `v1.5/results/v22-x8-y4-wta4-formal70.json`。

最终采用的 BT-register16融合+垂直y4+WTA4 组保留相同WTA Cooperative4 kernel和正确性语义。5+70/50+525 WTA Event 均值1.402/1.403 ms；完整组合全量校验0 mismatch。最终整条流水线E2E为117.803/117.913 ms (5+70/50+525)。
