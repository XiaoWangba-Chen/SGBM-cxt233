# V1.5统一结果（RTX 4060 Laptop）

## 实验环境

i7-13650HX、RTX 4060 Laptop 8GB、OpenCL C1.2、Release、CPU绑核0–11、hover35共35个816×608 Gray8双目对。D128、K5、P1=200、P2=800、cap63、uniqueness10、Speckle100/range2、LR1.5px、采样步长4、三路径、左右串行；正式基准50预热+525统计。每组独立串行运行。GPU频率自动变化，温度及频率采样见各telemetry；不得外推RK3576。

## 同会话重测基线与Tile Pareto

| 配置 | T/WG | Mean / Median / P95 / P99 ms | CPU ms/frame | GPU buffers MiB | 最大单Buffer MiB | GPU进程峰值 MiB | GPU util均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| OpenCV | — | 42.359 / 41.007 / 50.094 / 64.100 | 144.777 | 0 | — | — | 36.1%整卡 |
| 自研AVX2 | — | 138.761 / 138.415 / 143.087 / 145.935 | 141.744 | 0 | — | — | 36.0%整卡 |
| V1.5B共享全图基线 | full | 42.156 / 42.055 / 43.748 / 44.338 | 45.715 | 366.705 | 102.95 | 466 | 63.4% |
| V1.5A H/S全图 | full | 42.136 / 42.078 / 43.563 / 44.039 | 45.728 | 264.431 | 102.95 | 362 | 64.6% |
| Streaming速度优先 | 608/64 | **38.981 / 38.935 / 40.086 / 40.409** | **42.336** | 264.431 | 102.95 | 362 | 61.0% |
| Streaming快速低内存 | 256/64 | 39.648 / 39.570 / 40.904 / 41.387 | 42.977 | 116.404 | 43.74 | 212 | 62.8% |
| Streaming平衡推荐 | 128/128 | 42.562 / 42.456 / 43.740 / 44.104 | 45.952 | **62.576** | 22.21 | 160 | 65.7% |
| Streaming内存优先 | 64/128 | 47.005 / 46.822 / 48.250 / 48.730 | 50.392 | **35.662** | **11.44** | 132 | 68.7% |

表中processing/cpu使用各组JSON精确百分位，少数Median四舍五入。GPU utilization是整卡采样。重测OpenCV比历史40.444ms慢约1.92ms，故同轮作判断基线；基线和候选分批独立运行，期间有动态时钟，微小差异不宜视为确定性收益。

![V1.5 Streaming内存-延迟Pareto图](results/v15d-memory-latency-pareto.png)

速度Tile608/WG64在这轮比OpenCV均值快8.0%，CPU time低70.8%；Tile256/WG64比OpenCV均值快6.4%，CPU time低70.3%，但buffer仍116.4MiB。平衡T128/WG128比OpenCV均值慢约0.5%，CPU time低68.3%，buffer62.58MiB；相对V1.5A H/S全图内存降低76.3%，单buffer从102.95降到22.21MiB，processing仅多0.43ms。内存档T64将总buffer压至35.66MiB（最大buffer11.44MiB），比V1.5A少86.5%，均值增加4.87ms，P95为48.25ms。

统一内存表和所有候选公式见[MEMORY_BUDGET.md](MEMORY_BUDGET.md)。Tile=8/16/32/64/128/256/608、WG32/64/128短筛选见`results/v15c-screen-*`。T256时WG64优于WG128；小Tile中WG128通常最快。内存与均值之间的Pareto候选为T64、T128、T256、T608。

## GPU阶段和提交

V1.5A H/S全图的左右/上下SGM约4.93/5.03/4.81ms、Block5.63ms、WTA3.90ms、CPU Speckle约12.37ms。平衡T128/WG128的左右路径约5.89/5.95ms、上下4.51ms、Block5.19ms、WTA3.73ms、Speckle约12.3ms。内存T64左右路径约8.20/8.30ms，Kernel提交从全图18次升到144次；T128 74次、T256 46次。H2D/D2H仍分别992,256/1,984,512 bytes每双目帧，Stream没有中间代价体回读。CPU submit/wait、GPU event及阶段可能重叠，不相加推导processing。

## Ring结果

Ring消除相邻tile重复的4行Horizontal halo：Tile64每侧BT/Horizontal从648降到612行；Tile128从628降到612；Tile256从620降到612。新增ring buffer0.673MiB及设备copy。同一最终二进制交替AB长测中，Ring分别慢0.177/0.382/0.245ms，所以最佳部署候选关闭Ring；详细数据及复制量见[RING_BUFFER.md](RING_BUFFER.md)。

## 正确性与固定帧率

合成tile高度1/3/5及hover35所有候选Tile端到端精确；7个Tile设置下140个Q4/LR/depth文件均与H/S基准逐文件相同。T64 Ring hover35双侧中间体与Q4逐项比较37,599,100,299项、0 mismatch；T128 Ring Q4对照也通过。固定5/10/15 FPS各有速度、平衡、内存三档满60秒，9组全部零丢帧，完成FPS等于目标。固定测试开启Ring，略比推荐关闭Ring保守。RSS代表组时间序列、clock/temperature及限制见[STABILITY.md](STABILITY.md)。

## 关键判定

1. 对窄int16正式路径，BT、Horizontal、C、S不再分配全图；S复用Horizontal槽，C与工作区随T变化。左右GPU特征和输出仍全图驻留。宽int32保持独立Tile C/S，正确但未单独跑正式长测。
2. T128将buffer降至62.58MiB且最大单buffer22.21MiB；T64为35.66MiB/11.44MiB。
3. 跨Tile上下路径保存完整N×D前驱状态及归一化最小值可重算的原路径状态；没有保存视差替代前驱。
4. 测试Tile边界、尾Tile及halo输出无差异；所有Q4/LR/depth产物精确一致。
5. 小Tile并行度不足体现在更短的扫描批次和更多launch，WG128有助于T≤128；T256用WG64更快。
6. launch次数为`14*ceil(H/T)+4`每双目帧；Tile64 144次，Tile128 74次。每tile没有CPU同步。
7. Ring减少重复BT/Horizontal行，但设备copy导致无可测端到端收益；默认候选关闭。
8. 只报告源码名义访问模型和逻辑行/byte计数，未获得实际DRAM计数器数据，见[MEMORY_ACCESS.md](MEMORY_ACCESS.md)。
9. T128在低于100MiB工作区下维持43.27ms；T64低于50MiB但速度降至47.90ms。
10. 最快全图对照39.54ms，比本轮OpenCV42.36ms快6.7%；平衡T128尚慢约2.2%，但CPU time低约67.7%。
11. 速度、平衡、内存三档固定15FPS连续60秒均零丢帧；只对代表组采RSS时间序列，未做30分钟测试。
12. Tile工作集明显小于全图版本，有利于内存受限板端，但RK3576上OpenCL 1.2驱动、可用buffer上限、带宽、运行时资源和性能都需重测。
13. 下一轮优先CPU Speckle（约12ms/帧），其次再看SGM水平路径和WTA提交；不在本轮实现GPU Speckle或双目并发。

原始bench CSV/JSON/telemetry及失败日志全部保留在`results/`；不使用热源名义估计宣称实际DRAM流量。
