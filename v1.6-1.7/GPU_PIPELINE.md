# GPU 连续计算流程、传输与显存

日期：2026-11-24。本机 i7-13650HX + RTX 4060 Laptop（8GB），OpenCL C 1.2。独立分支 `experiment/opencl-sgm-wta-v1.3`，源码/工具/原始结果均在本目录。V1.2及原产品工作树保留。

统一配置 hover35、816×608 Gray8、D128/K5、P1=200/P2=800、3路径、cap63、uniqueness10、speckle100/range2、左右两遍、LR1.5px、采样步长4；Release `-O3 -DNDEBUG`，同一二进制、CPU0–11、threads4、左右串行。每组50预热+525统计，525=15×35，独立场景只有35对。PNG预载，remap映射预建；context/program/kernel首次初始化及buffer首次分配由预热排除。未锁频，未关闭桌面其他进程；温度/频率/整卡使用率原始采样保留。

processing包含remap、两次匹配、Speckle/LR和深度生成；submit_wait另包含SDK调度和等待。CPU time为进程所有线程累计，100% CPU表示一个逻辑核。GPU event为已完成kernel/DMA的START/END；host enqueue/wait另外计时；enqueue是写入、kernel、read各API提交墙钟合计，非异步kernel执行时间。它与event和CPU阶段重叠，禁止简单相加还原端到端时间。正式模式没有任何debug中间体回读。

```
CPU remap → CPU六平面特征 → H2D
  → GPU BT(uchar) → horizontal box(ushort) → vertical box/窄化(short或int)
  → GPU 左→右 → GPU 右→左 → GPU 上→下（累计S）
  → GPU WTA/唯一性/整数亚像素 → D2H整图int16 Q4
  → CPU Speckle → 双侧匹配完成 → CPU LR → 深度点
```

Block和SGM不经过CPU中转；窄化融合在box_v输出，保持CPU判定条件。clsgm_wta正式流程不提交中间体回读命令，debug指针为空；clsgm按设计回读S给CPU WTA，作为阶段对照。两次匹配各有持久context、profiling有序queue和program，buffer按尺寸/类型/调试配置初始化，跨帧复用。显式event串联各kernel/段/末端read；每侧末端等待一次，不逐kernel调用clFinish。析构的clFinish不计入逐帧时间。所有失败显式抛错。

## 实际传输（每帧左右两遍）

| 后端 | H2D bytes | H2D次数 | D2H类型/数据 | D2H bytes | read次数 | D2H ms |
| --- | --- | --- | --- | --- | --- | --- |
| clbt | 11907072 | 4 | uchar BT | 107163648 | 38 | 20.443 |
| clblock | 11907072 | 4 | ushort Block | 214327296 | 152 | 24.668 |
| clsgm | 11907072 | 4 | short S | 214327296 | 2 | 37.570 |
| clsgm_wta | 11907072 | 4 | int16 Q4 | 1984512 | 2 | 0.216 |

GPU输入是两输入图各6个uint8特征平面，单次匹配5953536字节，左右两遍11907072字节；没有把它误写成原始双目Gray8的992256字节。clsgm_wta读回两张完整图：2×816×608×2=1984512字节，为clblock的0.926%。没有额外mask或深度体回读。

## 新后端持久算法buffer（字节）

| 方向 | cost元素数 | BT含halo uchar | horizontal ushort | Block short | 累计S short | rolling short | Q4 int16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 左 | 53620736 | 53973504 | 107947008 | 107241472 | 107241472 | 176384 | 992256 |
| 右 | 53542912 | 53895168 | 107790336 | 107085824 | 107085824 | 176128 | 992256 |

左右features合计11907072字节。加上调试关闭时占位对象8字节/侧，总算法分配 **766504720字节，730.996MiB**。BT/horizontal采用608+4 halo行，边界复制，不改变Block结果；主完整体仍占主导。Block输出和S使用两个独立buffer，rolling仅保留每条扫描线的最后状态。local memory不计入clCreateBuffer容量。int32分支按cost/S/rolling四字节分配，正确性测试已覆盖。

调试三方向完整Lr：双侧642981888字节；每位置最小值双侧10046592字节；额外argmin图双侧1984512字节，替代正式2字节/侧占位。不计为正式算法显存。实际一次只检查一侧，报告该配置debug分配约711MB/侧，CPU reference/debug额外全体数组也只用于验证。

旧clbt/clblock使用两slot行块buffer：每侧features5953536字节；clbt(tile32)另有2×32×N×D字节raw；clblock(tile8,compact)另有2×[(8+4)×N×D×(1+2)+8×N×D×2]字节。两侧算法buffer总量分别23187456和30237696字节。新完整体生产每侧BT处理612行（含4行halo），旧tile8 Block生产76×12=912行；BT/Block事件降低还包含halo重算和提交次数减少的收益，不能全部归因于SGM本身。所有GPU后端的实际容量字段按分配累计，launches记录实际提交次数。

## 调度及限制

整线方案新后端每侧3个代价kernel+3个路径kernel；clsgm_wta再加1个WTA，所以每帧14次kernel、4次H2D、2次D2H、2次末端等待。clsgm为12次kernel，D2H为完整S；其大体积单次read与旧分块read的driver staging/CPU重叠方式不同，不能按字节数直接线性推断耗时。旧clbt每帧38次BT kernel/read，旧clblock每帧456次kernel、152次read（正式选项）；halo增加BT/Block的重复工作。

本轮未引入多queue传输重叠、双目并发、pinned memory或大量kernel融合；减少中间D2H来自计算留在GPU的架构变化。CPU wait包含GPU整条执行等待；event、CPU时钟与wait存在重叠，只有完成同步后的processing/submit_wait是真实端到端。进程GPU采样峰值、RSS与利用率见RESULTS，GPU采样可能漏瞬时峰值。本机buffer容量对RK3576是部署风险，统一内存也不意味着免费读写。
