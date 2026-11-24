# 下一阶段 OpenCL 移植建议

本阶段不包含 GPU 算法实现。建议下一阶段按以下顺序推进；每步先在 Ubuntu/NVIDIA 做功能/性能验证，再在 RK3576 重建并实测。

## 1. 定义不改变数学结果的 BT 接口

输入为已经 remap 的左右 Gray8 图像与特征平面/预滤波边界；输出沿用当前 matcher 的合法 disparity 区间、行方向和 BT cost 数值类型。保留 CPU `bt_row` 作为参考，利用 `reference_sgm` 和现有内部 debug 输出逐像素检查 cost。OpenCL C 使用 1.2，不用 NVIDIA 扩展；Kernel 可以按 `(x,d)` 展开，或每 work-item 处理一个 x 的小 disparity 向量，实测两种布局。

## 2. 避免全体 D2H

当前行 ring 的生产工作集约 86 KiB/行（合法中心 N=689、D=128、uint8），完整 cost volume 为60.75 MiB。首个可比较原型可让 GPU BT 生成一行或若干行 tile 的 cost，再交给 GPU Block 窗口聚合；如果短期必须回 CPU，只读回当前行/带必要 halo 的 tile，并把传输及同步记进端到端 latency。禁止仅以 kernel event 时间宣称收益。

## 3. 接入时维持 CPU golden path

新增显式 `OpenCL` 实验后端，默认仍选现有 CPU backend。Context、queue、program 和 kernel 在 matcher 初始化期创建一次，buffer 根据图像尺寸/D 分配一次并逐帧复用。保留 Scalar/AVX2/NEON CPU backend；不要把环境检查或 GPU 失败回退逻辑塞入 SGBM 数学过程。

## 4. 正确性与基准门槛

- 用现有 `custom_sgbm_test` 的合成边界、D、block、梯度和固定点样本扩展 BT OpenCL 与 CPU cost 精确比较。
- 复用相同 35 对灰度图和校正，逐帧导出/比较 CPU 与 GPU cost、selected、最终 Q4 disparity；然后跑左右一致性、Speckle、深度点数和已有验证工具。
- GPU 结果若存在合法舍入差异，先定位具体 BT 取整/边界规则；不得降低路径数、D、分辨率或精度门槛来掩盖差异。
- 基准增加数据后按至少50 warmup + 500 measured；当前只有35帧，须说明不能满足，并采用多次完整循环时防止同一帧缓存/热状态造成偏差。报告 Mean/Median/P95/P99、进程 CPU time、host/device event、内存和未插桩总时延。
- 分别比较复用/分配 buffer、CPU→GPU、kernel、GPU→CPU 与完整 pipeline；一次性 context/编译不计逐帧，但单列冷启动。
- 在 RTX 4060 做功能调试后，部署到 RK3576 重新验证 OpenCL 版本、Work Group/local memory、runtime kernel 编译、transfer latency、频率/温度和完整匹配时延。RTX 的算力、显存带宽、驱动和调度均不能代表 RK3576。

## 当前证据导出的选择

BT 本机阶段占约11.8%，单独迁移的理论上限有限，但像素/视差候选并行度高、边界清楚；与 Block 融合后可减少中间往返。路径聚合占32.4%且历史 RK3576 profile 为44.6%，但存在路径序列依赖、状态更新和多方向调度，适合作为第二阶段。建议先做 BT + 行块聚合的最小端到端实验，再依据真实 kernel 与传输总耗时决定是否深入路径聚合。不得预设加速倍数，也不把此建议解释为算法精度或目标板速度承诺。
