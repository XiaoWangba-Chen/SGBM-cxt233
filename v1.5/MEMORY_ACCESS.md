# V1.5D GPU Global Memory访问分析

## 实测最耗时阶段

正式V1.5A H/S全图长测：SGM左右路径约4.93/5.03ms，上下约4.81ms，Block约5.63ms，WTA约3.90ms。Streaming T128/WG128中左右路径约5.95/6.01ms、上下4.52ms、Block5.21ms、WTA3.78ms。T64左右路径升至约8.2ms，T256/WG64左右约4.75/4.92ms。小Tile的主要损失是水平方向多次kernel提交和短工作批次，不是新增CPU-GPU传输。

CPU Speckle仍约12.3ms，是大于任一GPU kernel阶段的处理段；本轮按要求不实现GPU Speckle。

## 源码名义访问模型

以下是OpenCL C源码发出的逻辑访问数量模型，不是硬件DRAM流量，也不考虑cache复用、压缩、写合并、编译器重排或寄存器保留：

- BT每生成一个代价单元写1 byte；每行有ND个代价。Block窗口阶段对每个Horizontal输出读取K个BT byte、写1个ushort；Vertical阶段读取K个Horizontal ushort、写1个Block C（int16或int32）。
- 每个SGBM方向读取每代价一个C，并写累计S；方向0覆盖写S，后两方向读改写S。每tile的路径起始/rolling搬运也读写状态行。
- WTA每像素访问D个累计代价以找最小值，并再次检查D个值以找唯一性竞争者；之后至多读左右邻居用于亚像素。
- Tile Ring每Tile有4行ushort设备copy保存/恢复Halo。其字节计数见[RING_BUFFER.md](RING_BUFFER.md)。

BT及水平窗口的halo重复计算由Ring从每matcher`4*ceil(H/T)`行降为4行；Block C、三方向SGBM、WTA的像素总数不随Tile变化。T64无Ring重复产生36行/matcher，Ring消除这些计算；同时双侧平均执行约26.79MB的单向copy字节（不是DRAM计数器读写量）。长测Ring没有降低end-to-end时间，说明这项节省不足以抵消copy/调度成本。

实际计数器检查结果：本机`nvprof --query-metrics`明确跳过计算能力7.5及以上设备；本机Nsight Compute 2022.3.0查询时将RTX4060报告为`Unknown`并跳过该chip，因此本轮无法读取OpenCL kernel DRAM counters。未报告实际DRAM bytes、cache hit率或带宽利用率；没有从kernel源码访问数推断实际硬件流量。

## 选择的优化及未融合项

本轮实施的有依据内存优化是Tile缩小C/S工作集，以及Halo Ring削减重复BT/Horizontal行。没有融合BT+Horizontal或SGM+WTA：当前profile显示小Tile主要受提交和scanline工作组数影响；融合可能减少launch但会增大每work-item资源、提高跨行halo加载复杂度。本轮没有足够实测证据支持融合，也没有引入跨Work Group barrier、自旋等待或非OpenCL C1.2扩展。
