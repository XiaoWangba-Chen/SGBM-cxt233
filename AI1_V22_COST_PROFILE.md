# AI 1 V2.2 BT / Block / WTA 性能剖析

## 统一条件

共同代码基线 `715c4d088d74fdf4f517bbaec4b44599c0e2bacb`。V2.2 在 AI1 commit `1da697eb92234451a356d8dbe43785455ed0d0d5` 上开发。低内存 streaming T32/WG16，hover35 816×608，D128、K5、P1=200、P2=800、左右双侧；workspace sharing、horizontal/S reuse 开启。性能采集只在 `/tmp/sgbm-local-benchmark.lock` 内运行。

## 基准量级

RTX 4060 上已有 A0 5+70 对照：E2E mean/p95 132.258/134.116 ms，BT 3.196 ms，Block 17.748 ms（H 8.497、V 9.250），WTA 3.739 ms，CPU 136.728 ms，峰值分配 23,989,000 B，270 次启动。x8 水平 rolling 正式对照：127.116/128.941 ms，Block 12.419 ms（H 3.169、V 9.250）。WTA4 正式对照：124.690/126.225 ms，WTA 1.402 ms。源报告及原始 JSON 见 [`AI1_V22_BLOCK_OPT.md`](AI1_V22_BLOCK_OPT.md)、[`AI1_V22_WTA_OPT.md`](AI1_V22_WTA_OPT.md) 和 `AI1_V22/{block-results,wta-results}`。

V2.2 新增短筛（5 warmup+20）：streaming Block vec4 为 E2E 125.396 ms、Block 11.614 ms（H 2.364、V 9.249）。x8+y4+WTA4 的5+70正式组 E2E mean/p95 为119.701/121.133 ms，CPU mean124.078 ms；BT 3.195 ms、Block 7.746 ms（H 3.169、V 4.577）、WTA 1.402 ms。相对低内存 A0 5+70 (132.258 ms)，完整处理均值降低约9.5%，目标模块 BT+Block+WTA Event 总和从24.68降至12.34 ms。该比较来自同主机条件但不同运行批次，且GPU未锁频。

同候选50+525复测 E2E mean/p50/p95=119.733/119.601/121.316 ms，CPU mean123.961 ms；BT/Block/WTA=3.195/7.748/1.402 ms，H/V=3.169/4.580 ms。buffer 23,989,000 B、270 launches。完整原始 JSON/CSV/telemetry：`v1.5/results/v22-x8-y4-wta4-final525.*`。5+70与50+525均值相近，p95也保持在约121 ms。一次长测不能覆盖主机调度或频率的长期变化。

最终融合候选为 BT register16+水平 Block融合、垂直 y4、WTA4。5+70：E2E mean/p95 117.803/119.324 ms，CPU122.183 ms；融合4.569 ms、垂直4.590 ms、WTA1.402 ms。50+525：117.913/119.455 ms，CPU122.060 ms；融合4.570 ms、垂直4.590 ms、WTA1.403 ms。峰值buffer23,989,000 B、launch232。融合 Event 单独统计（BT和水平Block字段为0），不能把 Event 4.570误读成整个Block耗时；BT raw+水平Block合并后加垂直 Block 共9.160 ms。原始 JSON 位于 `v1.5/results/v22-a4reg16-y4-wta4-{formal70,final525}.json`。

Intel UHD 上 A4 5+20 exploratory 筛选 E2E mean/p95=2799.633/3107.570 ms，CPU mean1016.722 ms；融合/垂直/WTA Event分别444.905/387.464/306.907 ms，232 launches。紧邻同锁A0为3968.567/4268.006 ms，BT/Block/WTA事件为467.825/1206.598/652.421 ms，270 launches。E2E mean差约−29.5%；但GPU频率未锁，顺序运行且非交叉AB，因此只能视作探索信号。Intel A4仅完成synthetic正确性，尚未完整hover35验证。

## 资源和模型

水平 x8 rolling 将 K=5 raw 字节读取从每输出 5 次降至平均 `(5+2×7)/8=2.375` 次；这是无缓存假设的读次数模型。Block x8/y4 都只改执行方式，buffer peak 仍 23,989,000 B，启动数仍 270。WTA4 对 WG16 每组4像素、每像素4条 disparity lane，最小值与次优合法候选分两阶段；设备报告 196 B local、0 B private、6 个 barrier 调用点。驱动的资源数字与实际 occupancy 并非同义。

所有 Event 是 RTX OpenCL Event 硬件测量；访存计数和融合重复 BT 是理论推导。未收集 NVIDIA 编译器寄存器/occupancy 静态报告。CPU time 是主机侧总处理观测，不是单核归一化计算量。
