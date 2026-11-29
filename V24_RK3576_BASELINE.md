# RK3576 可信历史基线

仅复算本地已保存的历史文件，不是本轮板测。数据根目录 sgbm-benchmark-v2.0/results-v2.0/remote；每组 CSV SHA256及全指标见 V24_AUDIT_DATA.json。

| 历史方案 | 预热+正式 | Mean | P50 | P95 | P99 | CPU核时ms/帧 | 有效点均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| formal-opencv-best | 50+525 | 566.769 | 583.715 | 615.591 | 629.980 | 1106.190 | 7643.486 |
| formal-neon-best | 50+525 | 872.995 | 871.272 | 914.312 | 946.133 | 1708.051 | 7249.771 |
| priority-gpu-preview | 5+70 | 1931.524 | 1928.504 | 1981.167 | 2005.527 | 71.147 | 7249.771 |

OpenCV 4.5.4 Release baseline NEON/FP16、TBB2020.3、发行版-O2/-DNDEBUG并LTO；该轮OpenCV 2线程无affinity，左右串行，MODE_SGBM_3WAY。自研NEON -O3/-DNDEBUG、1个OpenCV线程、左右worker并行、taskset4-7，dispatch neon=1；validation.txt记载7650核用例及reference通过。GPU预览4线程、taskset4-7、T32/Ring0/WG16、左右共享workspace；仅5+70。三者均hover35、816×608、D128/K5/P1=200/P2=800、speckle100/2、LR1.5/sample4。算法不等价，线程配置/热状态不完全配对，不能仅以该表作为严格同环境性能证明。

1931.524ms GPU数据有对应二进制SHA256，未证明与715c4d0冻结源码同源；后续必须重新构建基线。历史GPU CPU核时71.147ms远低于OpenCV1106.190ms，但GPU延迟1931.524ms较长，实际价值仍依赖所需更新频率。

## 硬件证据

cpuinfo.stdout：CPU0–3 ARM0x41 part0xd03 r0p4，CPU4–7 part0xd08 r1p0，均asimd；对应A53/A72。Device Tree rk3576；OpenCL Mali-G52 r1p0，3 CU，驱动g24p0，CL3.0/C3.0，maxWG384，Local32768B typeGLOBAL，unified=yes。探针kernel preferred_multiple8、private_mem0，仅是驱动查询值。官方RK3576产品页和Brief Datasheet均写Quad-A72+Quad-A53、Mali-G52 MC3；主证据一致。Toybrick某硬件文档写A76/A55与这些证据冲突，不采用。

官方来源：[瑞芯微RK3576](https://www.rock-chips.com/a/en/products/RK35_Series/2024/1212/2033.html)，[Brief Datasheet](https://www.rock-chips.com/uploads/pdf/2024.3.18/191/RK3576%20Brief%20Datasheet.pdf)。设备CL3.0与资料CL2.1分别为驱动暴露能力与产品资料版本，不必然冲突；不得仅凭CL3.0断言所有可选特性支持。

历史CPU governor performance，标称小核2016MHz/大核2208MHz；曾记录85°C与频率上限变化，不能按严格锁频解释。GPU负载800–900MHz，空闲300MHz；DMC2736MHz为驱动频率报告。LPDDR实际种类/带宽与微架构执行宽度不在本轮确认范围。
