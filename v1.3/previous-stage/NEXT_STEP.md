# 下一阶段建议

日期：2026-11-24（Asia/Shanghai）。实验分支 `experiment/opencl-bt-block-v1.2`；源码/工具/原始结果在 `v1.2/`。本机 i7-13650HX + RTX 4060 Laptop，GCC11.4、OpenCV4.5.4，Release `-O3 -DNDEBUG`。OpenCL C 1.2，不用 NVIDIA 扩展。全部阶段时间若未另注明，均为左右两遍匹配合计。

统一配置：hover35，816×608 Gray8，D128、K5、P1=200/P2=800、3路径、cap63、uniqueness10、speckle100/range2，LR1.5px，采样步长4。PNG 在计时前预加载，校正映射预建；`processing_ms` 包含双目 remap、左右匹配、LR及深度点生成；`submit_wait_ms` 再包含 SDK 调度与等待。最终测试统一绑定逻辑 CPU0–11（6个P核及其超线程），OpenCV线程配置1或4；未锁频、未关闭桌面其他进程。长测每组50预热+525统计，525=15×35；50帧预热后从序列第15张继续循环，完整覆盖15轮。增加的是计时样本，独立图像仍35对。

本阶段已实现并验证BT和Block OpenCL原型；正式长测GPU BT为147.925ms，GPU BT+Block为159.950ms，自研AVX2为142.030ms。纯kernel与端到端差别见RESULTS，不能仅以BT事件速度推广整个SGBM收益。

1. 优先优化和测量CPU/GPU交付边界：在相同缓冲/数学规则下比较CL_MEM_ALLOC_HOST_PTR映射、普通vector、单独transfer queue及事件批量回收；读回字节数、host累计CPU时间和最终Q4一致性必须一起记录。普通主机buffer、上下文driver线程及CPU拷贝会使PCIe event不能代表全部传输成本。
2. 复用双目六平面特征的GPU驻留，减少同一图像左右两遍的重复H2D；当前每帧上传11907072字节，而两张Gray8仅992256字节。GPU预处理若实现，逐元素验证梯度、BT上下界、边界和取整，不能跳过这部分成本。
3. 对BT+Block先保留无损uint16输出和已验证行块布局。进一步尝试BT与水平Box的局部融合前，应分析邻域feature访问重复、halo和global scratch流量，并用真实kernel/event与完整流程决定，禁止预设融合收益。
4. 完整GPU路径聚合的主要价值将是让Block结果留在设备，后续只回读Q4；当前d连续布局适合每像素disparity向量，但路径序列依赖与跨块前驱state需显式维护。GPU SGM/WTA/Speckle属于下一阶段设计，本轮没有实现。
5. 在RK3576先原样重跑环境、transfer、kernel扫描、CPU baseline与Q4验证。使用平台通用CL1.2，按实际设备local memory/work-group能力调参，不能把本机layout/WG/tile与速度比直接用于目标板。若板端OpenCL功能或性能不合适，保留CPU默认后端及显式失败报告。

继续复用本目录Scalar/AVX2/NEON源码、`reference_sgm`、原正确性测试、hover35录制/标定与Q4基准，参数保持全尺寸/D128/K5/3路径/P1/P2。重复回放有助于稳态时延统计；下一轮精度评价需要独立场景/真值数据，而非把重复帧当新增数据。

本轮实验至此停止，保留未获得收益的版本和原始结果。
