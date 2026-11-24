# 下一阶段建议与本阶段停止点

日期：2026-11-24。本机 i7-13650HX + RTX 4060 Laptop（8GB），OpenCL C 1.2。独立分支 `experiment/opencl-sgm-wta-v1.3`，源码/工具/原始结果均在本目录。V1.2及原产品工作树保留。

统一配置 hover35、816×608 Gray8、D128/K5、P1=200/P2=800、3路径、cap63、uniqueness10、speckle100/range2、左右两遍、LR1.5px、采样步长4；Release `-O3 -DNDEBUG`，同一二进制、CPU0–11、threads4、左右串行。每组50预热+525统计，525=15×35，独立场景只有35对。PNG预载，remap映射预建；context/program/kernel首次初始化及buffer首次分配由预热排除。未锁频，未关闭桌面其他进程；温度/频率/整卡使用率原始采样保留。

processing包含remap、两次匹配、Speckle/LR和深度生成；submit_wait另包含SDK调度和等待。CPU time为进程所有线程累计，100% CPU表示一个逻辑核。GPU event为已完成kernel/DMA的START/END；host enqueue/wait另外计时；enqueue是写入、kernel、read各API提交墙钟合计，非异步kernel执行时间。它与event和CPU阶段重叠，禁止简单相加还原端到端时间。正式模式没有任何debug中间体回读。

## 实验问题的回答

1. GPU三方向SGM事件合计 **10.686 ms**，复测CPU AVX2路径阶段 **42.620 ms**，阶段比值 **3.988×**。前者含路径状态/局部归约/累计S读写，后者含CPU路径和行状态维护，均为左右合计。不能据此宣称整个算法同倍加速。
2. 两种结构均严格传递前驱。短测WG64整线与tile16/64/128比较见OPENCL_SGM，按processing中位数选择整线；分段增加kernel提交和global rolling状态加载/保存。本机数据不证明其他设备同样排序。
3. D2H从复测V1.2的 **214,327,296字节/24.668ms** 降至 **1,984,512字节/0.216ms**；字节数减少 **99.074%**（108.000倍），事件时间减少 **24.452ms/99.125%**。调用次数从152降为2。没有回读完整BT、Block、S或Lr。
4. 完整GPU processing **51.819ms**，低于历史142.030ms **90.211ms**；本轮同条件AVX2为 **140.319ms**，实际同轮速度比 **2.708×**。
5. 相对历史OpenCV41.771ms慢 **10.048ms**；相对本轮OpenCV **41.460ms** 慢 **10.359ms**。新旧CPU基线有运行波动，公平比较使用本轮结果。
6. 每帧累计CPU time从 **143.549降至57.266ms，减少60.107%**。全速回放占核数分别为102.228%和110.351%；吞吐提高后的占核百分比仍应独立报告。等待event可能消耗驱动线程CPU，wait墙钟不是空闲CPU时间。
7. 完整流水的主要剩余阶段：CPU预处理11.896ms，CPU Speckle 12.692ms，GPU三路径10.686ms，GPU Block5.208ms，GPU WTA3.506ms。D2H已是0.216ms；host wait 24.018ms覆盖GPU流水运行，不能把整个wait再视作额外同步损耗。本轮没有GPU硬件counter，不能精确断言SGM受算力、barrier或显存带宽哪一种单项限制。
8. 正式算法buffer双侧共 **766,504,720字节（730.996MiB）**，完整raw/horizontal/Block/S体占主导；未保存完整方向体。后续评估tile/ring真正降低全体容量、共享双目context及特征上传；保持精确跨块状态。当前左右各一个context、单有序queue、每侧最终等一次，无逐kernel clFinish。未开展Pinned Memory、双目并发或大量融合。
9. 下一阶段优先对CPU特征预处理做单独GPU原型，理由是该规则局部且固定、当前耗时11.896ms且可减少6平面上传；同时保留Speckle 12.692ms为下一重点，连通性并行需独立证明。Block/SGM再按本轮事件数据评估。这里只提出顺序，不实现第四阶段，也不预测加速倍数。
10. RK3576风险包括可用内存及单buffer分配上限、local memory/WG能力、跨WI barrier与归约性能、移动GPU长kernel调度、驱动编译器整数语义及event计时、统一内存缓存一致性、CPU NEON与板端热/功耗状态。需要原样运行整数正确性和全尺寸端到端测试，本机RTX结果不能外推。

## 建议的执行顺序

1. 先在本机评估GPU特征预处理，仍以原整数梯度/截断/BT上下界为逐元素reference；保留源图边界和x反向布局。不能以推测替代独立kernel及端到端测量。
2. 为RK3576评估显存容量并设计真正减少全体工作集的ring/tile生命周期；目前分段路径仅保存rolling前驱，不减少完整C/S体。根据板端分配上限与驱动能力先验证正确性，不照搬RTX的WG64结论。
3. 对Speckle研究完全等价的连通域方案；它有数据依赖和连通性，不能用局部滤波替代。继续保留CPU版本作为reference。
4. 路径/Block的局部融合或调度改进用本轮作为AB基线；只修改存储/调度，不减少三路径、D128、分辨率或左右次数。

V1.3A/B正确性、完整正式测试和报告完成后停止。本轮没有实现GPU特征、GPU Speckle、GPU LR或第四阶段优化。保留未加速/较慢的clbt、clblock、clsgm以及全部历史数据。
