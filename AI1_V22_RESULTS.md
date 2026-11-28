# AI 1 V2.2 实验结果

## 范围与基线

分支 `experiment/rk3576-v2.2-cost-memory` 从 AI1 有效提交 `1da697eb92234451a356d8dbe43785455ed0d0d5` 创建；共同历史基线为 `715c4d088d74fdf4f517bbaec4b44599c0e2bacb`。本轮只在 RTX 4060 / Intel UHD 本机 OpenCL C1.2 环境进行；未 SSH、未连接 RK3576。性能工作均受 `/tmp/sgbm-local-benchmark.lock` 保护。

统一目标是 hover35 816×608、D128、K5、P1=200、P2=800、T32、WG16、双侧视差、低内存 streaming ring、workspace sharing 与 horizontal/S reuse。基线 A0 的5+70 RTX组 E2E mean/p95=132.258/134.116 ms，CPU mean136.728 ms，BT 3.196 ms、Block17.748 ms、WTA3.739 ms、23,989,000 B、270 launches。

## 结果摘要

| 变体 | 阶段 | E2E mean / p95 ms | BT / Block / WTA Event ms | 备注 |
|---|---:|---:|---:|---|
| A0 低内存基线 | 5+70 | 132.258 / 134.116 | 3.196 / 17.748 / 3.739 | 对照 |
| Block 水平 x8 | 5+70 | 127.116 / 128.941 | 3.196 / 12.419 / 3.738 | 水平3.169、垂直9.250 |
| 水平 x8 + WTA4 | 5+70 | 124.690 / 126.225 | 3.195 / 12.420 / 1.402 | WTA−62.5% |
| 水平 x8 + 垂直 y4 + WTA4 | 5+70 | 119.701 / 121.133 | 3.195 / 7.746 / 1.402 | Block H3.169/V4.577 |
| 同一候选 | 50+525 | 119.733 / 121.316 | 3.195 / 7.748 / 1.402 | p50 119.601；CPU123.961 |
| BT register16+水平融合 + 垂直 y4 + WTA4 | 5+70 | 117.803 / 119.324 | 融合4.569 / Block4.590 / WTA1.402 | 232 launches |
| 同一候选 | 50+525 | 117.913 / 119.455 | 融合4.570 / Block4.590 / WTA1.403 | p50 117.776；CPU122.060 |

当前 RTX 本机最优候选相较 A0 5+70 processing mean 下降约10.8%；BT/水平Block融合+垂直Block+WTA Event 总和约10.56 ms，较 A0 的24.68 ms下降约57%。融合省38次启动；peak buffer仍23,989,000 B。该收益是 RTX 本机端到端测量，不代表 RK3576 效果。

适配器级最终输出已另外通过 CPU scalar 黄金比较：hover35 左右 Q4、LR decision 和 DepthFrame 内容共140个文件逐文件一致；黄金和候选运行日志在 `v1.5/results/v22-depth-*.{json,log}`，产物目录为 `AI1_V22/depth-golden/`。

## 候选筛查

- A1 BT4+streaming Block4 短筛 E2E125.446 ms、Block11.614 ms，T5 synthetic exact；未做hover35全量，最终选A4融合候选。纯streaming Block4-only筛选125.396 ms也未进入全量验收。
- 垂直 y4 在 synthetic 32组及最终组合 hover35 验证通过，短筛与正式 Event 都约4.58 ms，优于原垂直约9.25 ms。
- WTA协作4-lane 在正式组 WTA Event 1.402 ms，精确保留 tie/uniqueness/Q4 语义。
- BT直接融合、local tile融合、register stripe融合均实现为 opt-in 原型并通过 synthetic。A2/A3 短筛分别137.321/137.991 ms，退化；A4 register16短筛124.804 ms，进入全量验证。A4+y4+WTA4通过 hover35 全量验证及5+70、50+525正式测试。A5完整二维融合未实现：直接组合会做 K×K 次 BT 计算/输出（K5时25次），不符合避免大量重复BT工作的要求。
- Intel UHD A4候选 T5 synthetic 32组 exact；5+20筛选E2E mean/p95 2799.6/3107.6 ms、CPU mean1016.7 ms。紧邻的同锁同条件 A0 为3968.6/4268.0 ms，A4 mean低约29.5%；目标BT/Block/WTA Event总和由约2326.8降至1139.3 ms。两组均未锁定GPU频率，且非随机交叉顺序，因此只作探索性信号；不将RTX数值外推。

## 限制

基线和候选使用相同的运行配置，但在不同锁占用时段分批测试，GPU 未锁频。比较是有力的本机信号，不是受控频率实验。中间带宽数字属于理论访存模型；Event 和端到端值属于硬件实测。没有取得 NVIDIA 编译器寄存器/occupancy静态报告。历史 RK3576 V2.0 1931.524 ms 与本机数据不可横向换算。

原始帧数据、JSON 与 telemetry 在 `v1.5/results/`；专项细节见 [`AI1_V22_COST_PROFILE.md`](AI1_V22_COST_PROFILE.md)、[`AI1_V22_MEMORY_OPT.md`](AI1_V22_MEMORY_OPT.md)、[`AI1_V22_BT_OPT.md`](AI1_V22_BT_OPT.md)、[`AI1_V22_BLOCK_OPT.md`](AI1_V22_BLOCK_OPT.md)、[`AI1_V22_WTA_OPT.md`](AI1_V22_WTA_OPT.md)、[`AI1_V22_FUSION_OPT.md`](AI1_V22_FUSION_OPT.md) 和 [`AI1_V22_CORRECTNESS.md`](AI1_V22_CORRECTNESS.md)。
