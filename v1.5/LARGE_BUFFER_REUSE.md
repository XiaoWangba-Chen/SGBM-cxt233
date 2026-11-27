# V1.5A 大型内存复用实验

## 实验配置

V1.5B基线：共享左右workspace/GPU特征，保持独立Horizontal、Block C、累计S和rolling。V1.4C候选：另启用BT scratch→rolling复用。V1.5A H/S候选：窄int16分支在`box_v`完成后把Horizontal buffer用作累计S；宽int32分支保留独立S。各组独立Release构建；输出验证和benchmark串行运行。

## 正确性

- CPU reference：536案例通过。
- GPU feature平面：多尺寸/cap/随机seed、自然及反向布局逐元素一致。
- GPU SGM：32个合成案例覆盖D=2～256、minD和P2窄宽边界、不同tile；hover35左右共70张图，逐阶段比较37,603,084,776项，0 mismatch。
- WTA：18,180像素，平局、正负亚像素、唯一性拒绝、窄宽布局精确通过。
- 最终输出：35帧140个Q4/LR/深度文件与V1.4 golden逐文件一致，0差异。

验证源码/日志：`source/sgm_correctness.cpp`、`results/v15a-hs-gpu-features-correctness.log`、`results/q4-v15a-hs.*`。调试回读只在验证工具启用，正式benchmark没有中间体回读。

## Buffer容量

下表是共享workspace单份实际`clCreateBuffer`容量总和。进程GPU峰值来自nvidia-smi采样，可能漏过瞬时峰值。结果使用修正后的适配器构建；修复前的数据与日志另行保留，不列作最终性能。

| 配置 | 算法Buffer bytes | MiB | 最大单Buffer | 进程GPU峰值 | CPU RSS |
|---|---:|---:|---:|---:|---:|
| V1.5B | 384,517,896 | 366.705 | Horizontal 107,947,008 B / 102.950 MiB | 466 MiB | 289.59 MiB |
| V1.4C | 384,341,512 | 366.537 | Horizontal 107,947,008 B / 102.950 MiB | 464 MiB | 288.88 MiB |
| V1.5A Horizontal→S | 277,276,424 | 264.431 | Horizontal/S槽 107,947,008 B / 102.950 MiB | 362 MiB | 288.93 MiB |

本表保留既有原始byte数；更早草稿中的MiB列算术有偏差，现按1 MiB=1,048,576 bytes更正显示值。原CSV/JSON/log未改写。当前重编译Tile候选的实际分配byte数以[MEMORY_BUDGET.md](MEMORY_BUDGET.md)为准。

H/S相对B减少107,241,472 B（102.27 MiB，27.89%算法buffer）；相对C减少107,065,088 B（102.10 MiB）。最大单Buffer大小不变，减少的是独立完整S分配。进程显存采样峰值相对B下降104 MiB。

V1.4C BT scratch复用只节省176,384 B（0.172 MiB）。H/S是本阶段主要容量收益。完整BT与Block C仍全图物化，所以没有达到100 MiB目标；本阶段不是tile流式SGM。

## 修正后的正式性能

每组50帧预热、525帧统计，CPU绑核0–11，hover35图像循环15轮；独立场景仍只有35对。GPU没有锁频。

| 配置 | Mean / Median / P95 / P99 ms | CPU ms/frame | path0/1/2事件 ms | Block事件 | WTA | Speckle |
|---|---|---:|---:|---:|---:|---:|
| V1.5B | 41.288 / 41.209 / 42.578 / 43.212 | 44.791 | 4.754 / 4.843 / 4.635 | 5.562 | 3.831 | 12.323 |
| V1.4C | 41.415 / 41.367 / 42.815 / 43.310 | 44.873 | 4.806 / 4.883 / 4.674 | 5.603 | 3.859 | 12.252 |
| V1.5A H/S | 41.414 / 41.307 / 42.728 / 43.578 | 44.900 | 4.811 / 4.900 / 4.682 | 5.615 | 3.866 | 12.174 |

B/C/H-S每帧H2D均992,256 B、D2H 1,984,512 B、18次kernel、2次H2D写、2次D2H读。Host enqueue均值约0.19 ms，wait约26.2～26.5 ms；与CPU阶段/GPU Event存在重叠，不能相加推导端到端时间。

H/S相对B只增加0.126 ms，短于本轮观测波动，不能认定存在稳定性能损失。经修复后V1.5B比V1.4A历史长测42.069 ms快0.781 ms，CPU time比V1.4A 45.809 ms低1.018 ms。V1.5B当前结果也优于OpenCV历史40.444 ms的差距约0.844 ms（OpenCV仍略快）。

## 判定

Horizontal/S在窄分支安全复用，节省102.27 MiB，逐元素正确，速度与B持平。宽int32分支保留独立S，避免Horizontal容量不足并保持原数值语义。完整C仍占约102.27 MiB，距离低于100 MiB仍需V1.5C真正缩小中间体工作集。
