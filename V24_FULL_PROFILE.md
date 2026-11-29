# V2.4 全系统剖面状态

本轮未获得V24 GPU性能。可信的历史瓶颈来自V23同口径逐帧数据重算：

| 设备/方案 | BT+H | BlockV | SGM水平 | SGM垂直(+融合WTA) | 独立WTA | 双侧Speckle | Processing |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX_ABAB1_B_V23_J7_T32_Ring1_Prof1 | 4.642 | 4.651 | 12.298 | 2.902 | 0.000 | 12.338 | 41.250 |
| RTX_Final525_V23_J7_T64_Ring1_Prof1 | 4.629 | 4.527 | 7.073 | 2.846 | 0.000 | 12.393 | 35.580 |
| Intel_Final525_V23_J5_FUSE2_T32_Ring1_Prof1 | 125.833 | 104.718 | 76.488 | 72.066 | 2.865 | 12.323 | 408.076 |

RTX T32 Speckle与水平SGM都约12.3ms，T64 Speckle权重更高；Intel BT/Block合计约230.55ms，是主要可见阶段。这里只称“主要耗时阶段”，不以占比证明硬件瓶颈原因。驱动CPU等待、寄存器压力、非合并访存、实际带宽需目标设备计数器或编译报告。

H2D/D2H历史小于1ms，不继续微调零拷贝。GPU wait与Event、span相互包含，不相加。左右span和不含中间CPU Speckle，现有GPU gap不能直接表示全帧GPU空闲。host_overlap_ms仅主机区间代理，实际GPU overlap指标为空。

Remap当前每帧局部Mat；可能复用但debug图生命周期要求独立，尚未修改。LR/Depth有明确计时且数学顺序保持，约0.2ms级，不优先改。Intel不再开展X/Y/WG大规模扫描。GPU环境恢复后优先P1与P3系统收益、CPU核时、尾延迟及RSS/PSS，而不是新增Kernel数量。

## GPU环境复查更新（2026-11-29）

本轮无新的V24系统剖面。/sys与内核可见GPU，当前/dev沙箱隔离使三种Loader均无平台；详见V24_RESULTS.md及环境证据JSON。上表全部保持历史V23标签，不能改称当前V24最大瓶颈。GPU事件/Host时钟尚未可靠对齐，禁止用Host overlap代理或重叠阶段相加构建端到端加速比。
