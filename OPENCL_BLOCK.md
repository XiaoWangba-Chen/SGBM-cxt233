# V1.2 GPU BT + GPU Block 原型

日期：2026-11-24（Asia/Shanghai）。实验分支 `experiment/opencl-bt-block-v1.2`；源码/工具/原始结果在 `v1.2/`。本机 i7-13650HX + RTX 4060 Laptop，GCC11.4、OpenCV4.5.4，Release `-O3 -DNDEBUG`。OpenCL C 1.2，不用 NVIDIA 扩展。全部阶段时间若未另注明，均为左右两遍匹配合计。

统一配置：hover35，816×608 Gray8，D128、K5、P1=200/P2=800、3路径、cap63、uniqueness10、speckle100/range2，LR1.5px，采样步长4。PNG 在计时前预加载，校正映射预建；`processing_ms` 包含双目 remap、左右匹配、LR及深度点生成；`submit_wait_ms` 再包含 SDK 调度与等待。最终测试统一绑定逻辑 CPU0–11（6个P核及其超线程），OpenCV线程配置1或4；未锁频、未关闭桌面其他进程。长测每组50预热+525统计，525=15×35；50帧预热后从序列第15张继续循环，完整覆盖15轮。增加的是计时样本，独立图像仍35对。

BT正确性通过后接入两个OpenCL kernel：水平box_h对合法中心N按x重复边界求5项和，存uint16（max945）；垂直box_v对上下5行求和，int32累加（max4725）。水平边界在合法中心[x0,x1)内复制，与CPU滑窗/ring一致；垂直边界复制图像首末行。tile带上下radius=2 halo，halo行GPU BT按真实y钳位计算；连续tile会重复计算少量halo，保持输出完全一致。默认全程不需要local memory或跨work-group barrier。

BT原始uchar保留在GPU，直接供box_h使用；水平结果继续供box_v消费，两kernel之间没有D2H/H2D往返。输出仍由CPU SGM消费，因此每帧必须回读Block结果。

## 回读类型与无损打包

第一版输出int32、每帧左右合计428,654,592字节；另测试uint16输出，kernel仍以int32求和，然后精确保存并在CPU展开int32。对所有原支持配置cap≤63、K≤15，上界 `189×15²=42525<65536`，因此无损；没有改变窗口和SGM所用数值。K5时最多4725。uint16方案每帧214,327,296字节，仍约204.4MiB，不能视为已消除中间传输。每块一次read，两侧合计read次数由 `ceil(608/tile)` 各侧求和；不改变Q4类型。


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

## 纯计算与实际回读


| 版本 | BT event ms | Block(h+v) event ms | D2H event ms | D2H bytes/帧 | read次数/帧 | Mean ms | CPU ms/帧 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GPU BT + CPU AVX2 后续 | 2.250 | 0.000 | 21.668 | 107163648.000 | 38.000 | 147.925 | 171.884 |
| GPU BT+Block(uint16) + CPU AVX2 后续 | 3.679 | 9.122 | 26.166 | 214327296.000 | 152.000 | 159.950 | 202.078 |

正式长测的Block配置：`{'tile': 8, 'layout': 4, 'wg': 128, 'prefetch': 1, 'compact': 1}`。完整int32/uint16、单行到整图分块初步测试在 `results/pilot-mixed-cpu-tail/`；它们的CPU后续路径聚合仍为Scalar，而WTA已AVX2，只用于保留该接入阶段的原始观察，**不与正式AVX2后续长测做公平速度归因**。正式配置重新扫描8/16/32/64行，全部使用同一AVX2后续：

| tile | layout | WG | Mean ms | Median ms | Block event ms | D2H event ms | host wait ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 4 | 128 | 156.313 | 156.030 | 9.119 | 26.044 | 2.708 |
| 16 | 4 | 128 | 170.419 | 168.676 | 7.565 | 45.747 | 3.462 |
| 32 | 4 | 128 | 187.830 | 185.936 | 6.794 | 46.960 | 4.306 |
| 64 | 4 | 128 | 190.873 | 189.954 | 6.365 | 46.023 | 7.083 |

## 流水实现与限制

同一有序queue中按upload→BT→horizontal→vertical→nonblocking read顺序提交，两个slot复用。先提交前两个tile，CPU消费当前tile时队列计算/回读下一tile；tile边界wait其read event，旧tile消费完成后才复用其slot。因此实现的是GPU生产/回读与CPU后续计算重叠，同一queue内GPU kernel与DMA没有并发保证。未实现独立transfer queue、pinned host缓冲或GPU SGM。

分块降低工作集并让CPU提前开始，但小tile增加launch/read/event次数以及halo重复计算；大tile推迟首块可用，完整体读回还增加host/device容量。WG和layout只改变调度，不改算术。没有做BT/box_h融合：当前分离版提供可独立核对的BT结果，融合会重复或共享邻域feature访问，需要另行测显存流量收益，不能假定必然更快。

当前生产候选保留行块布局；整幅物化用于正确性与kernel/传输分析，不提升为默认方案。缓冲在首次配置时分配并逐帧复用，Program不在逐帧重新编译。两侧matcher各自初始化一套context/queue/program，启动/首次分配由预热排除。
## 最终回读类型AB与预取


| 同配置5+30帧 | prefetch | Mean ms | Median ms | CPU ms/帧 | host wait ms | D2H event ms |
| --- | --- | --- | --- | --- | --- | --- |
| GPU BT + CPU AVX2 后续 | 0 | 173.463 | 171.774 | 198.071 | 32.440 | 21.854 |
| GPU BT + CPU AVX2 后续 | 1 | 147.007 | 147.201 | 170.887 | 4.112 | 21.615 |
| GPU BT+Block(uint16) + CPU AVX2 后续 | 0 | 219.834 | 216.951 | 259.526 | 69.690 | 24.417 |
| GPU BT+Block(uint16) + CPU AVX2 后续 | 1 | 160.035 | 160.241 | 203.239 | 2.757 | 26.499 |


| 同tile同CPU后续 | Mean ms | D2H event ms | D2H bytes/帧 | CPU ms/帧 |
| --- | --- | --- | --- | --- |
| int32 | 169.751 | 88.155 | 428654592.000 | 251.978 |
| uint16→CPU int32 | 160.035 | 26.499 | 214327296.000 | 203.239 |

该AB保持Block的int32加法及CPU SGM输入值不变，仅改变回读存储类型和展开。uint16方案字节数恰减半；总时延变化还受host拷贝/驱动同步及CPU重叠影响，不能仅按带宽线性推算。
