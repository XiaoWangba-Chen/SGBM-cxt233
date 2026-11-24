# V1.1 OpenCL BT 原型

日期：2026-11-24（Asia/Shanghai）。实验分支 `experiment/opencl-bt-block-v1.2`；源码/工具/原始结果在 `v1.2/`。本机 i7-13650HX + RTX 4060 Laptop，GCC11.4、OpenCV4.5.4，Release `-O3 -DNDEBUG`。OpenCL C 1.2，不用 NVIDIA 扩展。全部阶段时间若未另注明，均为左右两遍匹配合计。

统一配置：hover35，816×608 Gray8，D128、K5、P1=200/P2=800、3路径、cap63、uniqueness10、speckle100/range2，LR1.5px，采样步长4。PNG 在计时前预加载，校正映射预建；`processing_ms` 包含双目 remap、左右匹配、LR及深度点生成；`submit_wait_ms` 再包含 SDK 调度与等待。最终测试统一绑定逻辑 CPU0–11（6个P核及其超线程），OpenCV线程配置1或4；未锁频、未关闭桌面其他进程。长测每组50预热+525统计，525=15×35；50帧预热后从序列第15张继续循环，完整覆盖15轮。增加的是计时样本，独立图像仍35对。

## 公式与接口

保留CPU特征预处理：强度/梯度的center、low、high六个uint8平面；梯度为原3×3差分，截断[-cap,+cap]再加cap；半像素插值使用整数 `(a+b)/2`，先截断取边界像素再插值。GPU上传已经准备的特征，**并非只上传两张灰度图**。目标特征x反向存储，使连续d访问连续内存。

`dist(v,lo,hi)=max(lo,v)-min(hi,v)`；intensity/gradient各取两个方向距离的较小者；`BT=gradient+intensity/4`。全程int计算且向零/正整数截断规则相同；BT范围0..189，存uint8后回CPU还原int32，无损。合法中心：`x0=max(0,minD+D-1), x1=min(W,W+minD)`；左图minD=0/N689，右图minD=-128/N688。未计算列沿用CPU无效Q4标记，不扩大/缩小搜索。

方案A `layout=1`：每work-item一个(y,x,d)；方案B `layout=4`：每work-item同一像素4个连续d，尾部以 `min(D,start+4)` 处理。二者均用disparity连续布局，不调用其他匹配库，也不使用SAD/Census。两种布局都通过整数精确比较。

## 纯kernel与上传/回读

正式配置GPU BT事件合计 **2.250 ms**；Scalar BT阶段18.857 ms，AVX2模式BT阶段18.822 ms，观测阶段比值分别8.380×与8.365×。这比较真实CPU阶段与完成执行的GPU事件；CPU滑窗初始化会重算边界原始行（612行调用），GPU只算608行，因此工作量存在约0.66%的边界重算差异。AVX2 BT仍是同一CPU函数。


| 单侧整图BT | WG | layout1 event ms | layout4 event ms | layout1 host ms | layout4 host ms |
| --- | --- | --- | --- | --- | --- |
| 608行 | 64 | 1.635 | 0.742 | 1.638 | 0.745 |
| 608行 | 128 | 1.637 | 0.742 | 1.642 | 0.745 |
| 608行 | 256 | 1.660 | 0.748 | 1.664 | 0.751 |

纯kernel扫描使用已驻留特征，预热2次、8次完整图kernel，event完成同步后统计，绝非enqueue耗时。`sweep.csv`还含BT+Block和有/无D2H两个模式；CPU BT微基准调用原 `bt_row`，另含将int32结果打包为uint8的参考输出操作，所以该微基准与整流水CPU阶段并非完全同口径。

`upload.csv`每项5预热+30次，记录输入六平面上传、实际kernel和完成同步，但不下载中间体；这个模式只能评估GPU代价生产，CPU SGM不能直接用未读回数据，不能当完整匹配性能。

| 单侧上传但不下载 | tile | host Mean ms | H2D event Mean ms | BT event Mean ms |
| --- | --- | --- | --- | --- |
| BT | 1 | 4.940 | 0.900 | 2.688 |
| BT | 8 | 2.179 | 0.832 | 0.985 |
| BT | 16 | 1.959 | 0.816 | 0.861 |
| BT | 32 | 1.876 | 0.821 | 0.799 |
| BT | 64 | 1.791 | 0.793 | 0.775 |
| BT | 608 | 1.870 | 0.865 | 0.770 |


| 数据 | 每侧或双侧说明 | 字节数 | MiB |
| --- | --- | --- | --- |
| 双目Gray8 | 每帧左右合计 | 992256 | 0.946 |
| 上传六平面特征 | 单次匹配左右输入 | 5953536 | 5.678 |
| 上传六平面特征 | 两次匹配总计 | 11907072 | 11.355 |
| BT uint8 | 左侧合法N689 | 53620736 | 51.137 |
| BT uint8 | 右侧合法N688 | 53542912 | 51.062 |
| BT uint8回读 | 双侧总计 | 107163648 | 102.199 |
| Block int32回读 | 双侧总计 | 428654592 | 408.797 |
| Block uint16回读 | 双侧总计 | 214327296 | 204.398 |
| 完整Q4视差图 | 单张int16 | 992256 | 0.946 |

## 单行、分块、整体传输与同步

原阶段一传输程序的循环上界为5，而size/name数组只有4项，存在越界；因此旧报告把bad_alloc归因于内存不足没有证据。旧报告的部分尺寸算术和标签也有错误。本轮 `v1.2/transfer.cpp` 使用按容器长度迭代的真实尺寸，并逐元素验证回读pattern，修复后全部完成。以下为左侧N689的BT uint8规模，每尺寸/方向/分配策略10预热+100统计：

| 行数/规模 | bytes | H2D event中位ms | H2D host中位ms | D2H event中位ms | D2H host中位ms |
| --- | --- | --- | --- | --- | --- |
| 1 | 88192 | 0.009 | 0.029 | 0.007 | 0.040 |
| 8 | 705536 | 0.071 | 0.120 | 0.074 | 0.189 |
| 16 | 1411072 | 0.159 | 0.233 | 0.163 | 0.408 |
| 32 | 2822144 | 0.394 | 0.494 | 0.542 | 0.729 |
| 64 | 5644288 | 0.819 | 0.937 | 1.061 | 1.225 |
| 608 | 53620736 | 9.630 | 9.852 | 10.426 | 10.619 |

每次传输host时间包含enqueue+event wait；按项reuse与allocate_each原始数据均在 `transfer.csv`。实际生产CPU使用的raw是int32，但GPU用uint8无损传回并在CPU扩展。两侧行大小不同，表是左侧，正式流水计数包括两侧实际字节。

空kernel无参数/无内存操作，50预热+500次：

| 操作 | event Median ms | host Median ms | enqueue Median ms | wait Median ms |
| --- | --- | --- | --- | --- |
| nop | 0.003 | 0.010 | 0.006 | 0.004 |
| idle_finish | 0.000 | 0.001 | 0.000 | 0.000 |

`idle_finish`是在已等完event的空队列上调用clFinish，反映无待办工作时API成本；nop的wait为实际提交后等待的成本，不能把idle_finish当作带工作负载的同步上界。逐帧实现不逐行clFinish，使用非阻塞read、event和双buffer；单行方案仍须频繁在行边界等event，小批量固定开销显著。

## 完整流水


| 版本 | Mean ms | H2D event ms | BT event ms | D2H event ms | host wait ms | CPU ms/帧 |
| --- | --- | --- | --- | --- | --- | --- |
| 自研 AVX2 | 142.030 | 0.000 | 0.000 | 0.000 | 0.000 | 145.288 |
| GPU BT + CPU AVX2 后续 | 147.925 | 1.820 | 2.250 | 21.668 | 4.098 | 171.884 |
| GPU BT+Block(uint16) + CPU AVX2 后续 | 159.950 | 1.838 | 3.679 | 26.166 | 2.704 | 202.078 |

event合计、host wait和CPU阶段可能重叠，不能直接相加还原整帧。CPU BT计时在GPU模式中包括等待及uint8→int32展开，不能把该CPU计时列解读为GPU纯kernel。路径/选择/Speckle/最终Q4规则完全复用CPU。最终配置和质量验证见 RESULTS、CORRECTNESS。
## 最终同配置预取AB


| 同配置5+30帧 | prefetch | Mean ms | Median ms | CPU ms/帧 | host wait ms | D2H event ms |
| --- | --- | --- | --- | --- | --- | --- |
| GPU BT + CPU AVX2 后续 | 0 | 173.463 | 171.774 | 198.071 | 32.440 | 21.854 |
| GPU BT + CPU AVX2 后续 | 1 | 147.007 | 147.201 | 170.887 | 4.112 | 21.615 |
| GPU BT+Block(uint16) + CPU AVX2 后续 | 0 | 219.834 | 216.951 | 259.526 | 69.690 | 24.417 |
| GPU BT+Block(uint16) + CPU AVX2 后续 | 1 | 160.035 | 160.241 | 203.239 | 2.757 | 26.499 |

以上均为修正CPU后续AVX2分派后的同tile/layout/WG测试；prefetch=0只在消费到下一块时提交，prefetch=1使用双buffer提前提交。比较实测mean/median和CPU累计时间，不以enqueue时间推断收益。每组仅30帧，差异需结合长测波动理解。
