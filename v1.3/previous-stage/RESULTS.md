# V1.1/V1.2 实测结果

日期：2026-11-24（Asia/Shanghai）。实验分支 `experiment/opencl-bt-block-v1.2`；源码/工具/原始结果在 `v1.2/`。本机 i7-13650HX + RTX 4060 Laptop，GCC11.4、OpenCV4.5.4，Release `-O3 -DNDEBUG`。OpenCL C 1.2，不用 NVIDIA 扩展。全部阶段时间若未另注明，均为左右两遍匹配合计。

统一配置：hover35，816×608 Gray8，D128、K5、P1=200/P2=800、3路径、cap63、uniqueness10、speckle100/range2，LR1.5px，采样步长4。PNG 在计时前预加载，校正映射预建；`processing_ms` 包含双目 remap、左右匹配、LR及深度点生成；`submit_wait_ms` 再包含 SDK 调度与等待。最终测试统一绑定逻辑 CPU0–11（6个P核及其超线程），OpenCV线程配置1或4；未锁频、未关闭桌面其他进程。长测每组50预热+525统计，525=15×35；50帧预热后从序列第15张继续循环，完整覆盖15轮。增加的是计时样本，独立图像仍35对。


| 版本(t4) | Mean ms | Median ms | P95 ms | P99 ms | CPU ms/帧 | CPU %(100%=一逻辑核) | RSS MiB | 观测进程显存峰值MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OpenCV 3WAY | 41.771 | 41.041 | 46.304 | 55.177 | 143.465 | 342.829 | 110.211 | 0.000 |
| 自研 Scalar | 169.194 | 169.000 | 172.744 | 175.413 | 172.473 | 101.882 | 120.277 | 0.000 |
| 自研 AVX2 | 142.030 | 142.133 | 145.013 | 145.871 | 145.288 | 102.230 | 120.379 | 0.000 |
| GPU BT + CPU AVX2 后续 | 147.925 | 146.725 | 156.908 | 159.771 | 171.884 | 116.123 | 392.914 | 212.000 |
| GPU BT+Block(uint16) + CPU AVX2 后续 | 159.950 | 158.498 | 169.435 | 173.197 | 202.078 | 126.284 | 398.984 | 228.000 |

![本机525帧延迟与BT计算时间](v1.2/results/latency.png)

`submit_wait_ms`与其分位数保存在每组JSON；表显示processing。GPU显存为nvidia-smi每约0.5秒采样的本进程峰值，不是无遗漏的瞬时峰值；CPU RSS为getrusage进程峰值。显存包括驱动context，纯算法显存配置在sweep的device_bytes中。GPU使用率是整卡采样，含系统显示负载；CPU/温度/频率采样保留在telemetry文件。

## GPU正式配置与阶段


| 后端 | tile | layout | WG | prefetch | Block compact |
| --- | --- | --- | --- | --- | --- |
| clbt | 32 | 4 | 128 | 1 | 0 |
| clblock | 8 | 4 | 128 | 1 | 1 |


| 左右合计ms | Scalar | AVX2 | GPU BT | GPU BT+Block |
| --- | --- | --- | --- | --- |
| prep_ms | 11.968 | 11.975 | 12.099 | 12.027 |
| bt_ms | 18.857 | 18.822 | 21.942 | 0.000 |
| window_ms | 25.636 | 20.800 | 21.850 | 0.000 |
| convert_ms | 7.756 | 8.073 | 7.983 | 7.726 |
| aggregate_ms | 56.078 | 42.863 | 43.715 | 44.258 |
| select_ms | 33.311 | 23.884 | 24.223 | 24.594 |
| speckle_ms | 12.559 | 12.564 | 12.669 | 12.739 |
| h2d | 0.000 | 0.000 | 1.820 | 1.838 |
| bt_gpu | 0.000 | 0.000 | 2.250 | 3.679 |
| block_gpu | 0.000 | 0.000 | 0.000 | 9.122 |
| d2h | 0.000 | 0.000 | 21.668 | 26.166 |
| wait | 0.000 | 0.000 | 4.098 | 2.704 |
| enqueue | 0.000 | 0.000 | 1.351 | 5.403 |

CPU的BT/window列是其阶段时钟；GPU BT模式的CPU BT列含取行、等待、解包及提交开销。GPU Block模式取块/展开/复制在原Block阶段外，完整processing和CPU time包含它，不能把CPU BT/window的0当作整体零成本。`convert_ms`是Block结果int32→SGM int16输入的窄化时间，不是最终Q4转换；Q4生成包含在选择阶段。CPU阶段、event及wait会重叠，禁止将此表简单相加当总延迟。profile=true，CPU原始时钟只在行/阶段边界，GPU events确实同步完成；未在像素内层读时钟。


| 版本 | 每帧sampled | 每帧matched | 每帧valid深度 | valid/sample % | GPU util Mean/Max % |
| --- | --- | --- | --- | --- | --- |
| OpenCV 3WAY | 31008.000 | 7692.057 | 7643.486 | 24.650 | 0.044/2.000 |
| 自研 Scalar | 31008.000 | 7287.971 | 7249.771 | 23.380 | 0.000/0.000 |
| 自研 AVX2 | 31008.000 | 7287.971 | 7249.771 | 23.380 | 0.000/0.000 |
| GPU BT + CPU AVX2 后续 | 31008.000 | 7287.971 | 7249.771 | 23.380 | 11.949/14.000 |
| GPU BT+Block(uint16) + CPU AVX2 后续 | 31008.000 | 7287.971 | 7249.771 | 23.380 | 26.427/29.000 |

## 对实验问题的回答

1. **BT纯计算**：正式配置GPU BT事件合计 **2.250 ms**；Scalar BT阶段18.857 ms，AVX2模式BT阶段18.822 ms，观测阶段比值分别8.380×与8.365×。这比较真实CPU阶段与完成执行的GPU事件；CPU滑窗初始化会重算边界原始行（612行调用），GPU只算608行，因此工作量存在约0.66%的边界重算差异。AVX2 BT仍是同一CPU函数。

2. **传输后收益**：本轮GPU BT完整流程相对自研AVX2的速度比为 **0.960×**（>1才代表更快），相对Scalar为1.144×；结果按实测保留。上传但不下载的GPU BT更快不代表CPU SGM可免读回。完整Q4处理始终包含所有CPU阶段与LR后处理。
3. **BT+Block是否更好**：GPU BT+Block相对仅GPU BT的完整速度比为 **0.925×**；见上表。Block消除了CPU窗口运算，却把回读从uchar BT变为ushort（初版int32更大），因此kernel加速不能直接转成总时延收益。
4. **主要开销**：GPU的BT/Block计算只占少量毫秒；CPU路径/选择仍大，D2H实际传输以及host等待/展开不可忽略。`d2h`event与wait之差说明有CPU重叠。数据支持“device→host结果交付与剩余CPU计算受限”；没有硬件counter，不能把传输event全部精确归因于PCIe物理链路，也不能宣称已量出DRAM流量或某种缓存瓶颈。普通vector主机内存可能含驱动staging成本。
5. **WG/分块**：布局1/4及WG64/128/256完整扫描见OPENCL_BT；layout4减少work-item数量，本机实测优于layout1；是否来自feature载入复用需要GPU计数器进一步验证。1行增加提交与同步；608行失去提前消费优势且工作集大；固定P核重新扫描8/16/32/64行后按30帧median选配置，再以525帧报告。短调参只给本机候选，不保证RK3576或所有输入最优。
6. **布局是否适合SGM**：当前(y,x,d)中d连续，合法N688/689和int32/uint16块输出可直接供每像素SGM状态向量读取。行/块消费和halo规则已验证，有利于后续GPU路径state ring；路径扫描、跨块状态依赖仍需单独设计，不能把本阶段布局直接视为完整GPU SGM方案。
7. **下一步优先项**：先改善结果交付（可映射/pinned host缓冲、批量事件/提交、复用双目特征），对BT+Block的ushort传输及CPU消费做进一步AB；随后在目标板实测。若进一步移植GPU SGM，应让Block结果留GPU并只回读最终Q4，以减少中间往返；本阶段没有实现GPU SGM/WTA/Speckle。

## 可复现与限制

`v1.2/README.md`列出构建/运行，raw CSV/JSON/log及telemetry保存在 `v1.2/results/`，正式长测每组525样本，8组共4200帧；短测、合成正确性、真实校正后Q4比较、纯kernel扫描分开运行，没有编译任务与正式benchmark并发。原35帧的数据没有增加新的独立场景，不能视为525段独立场景或真值精度评价。未锁频，桌面背景负载及温度仍会影响结果，未给出置信区间和跨设备加速预测。

早期混合CPU尾部的调参记录保存在pilot-mixed-cpu-tail，正式组已修正分派并重新执行；未用该早期数据宣称公平加速。阶段一错误的传输越界归因已在OPENCL_BT更正。本机结果不代表RK3576，后者OpenCL驱动/统一内存/缓存/调度均需重测。

具体实现和验证见 [CPU_BASELINE_UPDATE.md](CPU_BASELINE_UPDATE.md)、[OPENCL_BT.md](OPENCL_BT.md)、[OPENCL_BLOCK.md](OPENCL_BLOCK.md)、[CORRECTNESS.md](CORRECTNESS.md)。
