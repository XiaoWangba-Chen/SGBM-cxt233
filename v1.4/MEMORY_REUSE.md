# V1.4 实验报告

独立实验副本：`sgbm-benchmark/v1.4`，由 V1.3 复制建立；本轮没有修改产品工作树或 V1.3。CPU golden、原后端和默认配置保留。主机为 i7-13650HX / RTX 4060 Laptop 8GB，OpenCL C 1.2，Release，CPU 0–11，hover35，816×608，D128、K5、P1=200、P2=800、三路径、左右串行匹配。长测为50帧预热、525帧统计。RTX数据只描述本机，不外推RK3576。

## V1.4B左右工作区共享

原有左右匹配分别持有Context、Program、Queue、Kernel及完整工作区；V1.4B显式构建一个串行 `CustomSgbm`，复用OpenCL Context/已编译Program/Kernel及Buffer。左侧完成并输出后，再用右侧minD=-128和活动列N=688运行；左侧N=689。容量按最大N分配，kernel每次使用本侧N/minD，避免把stride、索引或边界参数误当成共享状态。执行没有并发；同一有序queue保证调用和事件完成顺序。CPU golden/Scalar/AVX2、V1.3普通GPU及GPU features均可独立选择。

## 容量

| 配置 | 算法GPU buffer | MiB | 进程显存采样峰值 | RSS |
|---|---:|---:|---:|---:|
| V1.3原始容量基线 | 766,504,720 B | 730.996 | 928 MiB | 约382 MiB |
| A独立左右Context GPU features | 769,035,792 B | 733.41 | 932 MiB | 371.36 MiB |
| B共享workspace，GPU features | 384,517,896 B | 366.84 | 466 MiB | 300.18 MiB |
| C共享+scratch复用，GPU features | 384,341,512 B | 366.67 | 464 MiB | 300.56 MiB |

B相对V1.3减少381,986,824 B（49.84%）；C减少382,163,208 B（49.86%）。A仍为两份workspace，故没有实现显存下降。进程峰值来自nvidia-smi采样，可能漏掉瞬态峰值；算法容量是OpenCL buffer分配和，不应与设备进程显存混为一谈。

## V1.4C生命周期复用

BT scratch在box_h之后没有后续读者，因此作为rolling状态，省掉 `max(H,capN)×D×sizeof(short)`，本配置176,384 B（0.172 MiB）。容量由383,525,640降到383,349,256 B（纯CPU特征共享workspace）；GPU feature对应384,517,896降到384,341,512 B。源码开关 `SGBM_V14_REUSE_BT_SCRATCH` 默认OFF；只与共享模式组合构成C。

纯共享CPU-feature样本B/C processing为49.685/50.731 ms；GPU-feature共享为48.003/48.075 ms。没有证据显示C带来速度收益；小幅差异受运行噪声影响。该复用只减少约0.046%工作区，真正降低全代价体需要后续流式/分块架构，本阶段未实现。保留分离Block、S、horizontal数据避免不安全覆盖。
