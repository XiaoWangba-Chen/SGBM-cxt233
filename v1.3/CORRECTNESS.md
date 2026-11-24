# V1.3 正确性验收

本机 i7-13650HX + RTX 4060 Laptop。验证只证明与现有 CPU 数学实现的一致性；hover35 没有真实视差真值，不能据此宣称绝对精度。全部整数比较采用零容差，没有通过放宽阈值或修改算法参数接受差异。

## 中间量参考链

`source/sgm_correctness.cpp`（完整中间量检查使用补齐事件列前的计时版本，SGM/BT/Block/WTA kernel源码与最终性能版本相同；最终入口验证及WTA注入测试使用最终二进制）：

- Scalar原CPU生产实现生成完整Block cost、三方向独立Lr、累计S和WTA阶段诊断。
- 合成图同时调用独立 `reference_sgm`，逐元素检查cost、各方向Lr、S和最终Q4；原AVX2也与Scalar比较。
- GPU debug模式回读真实宽度的Block/SGM输入、各方向Lr、每位置最小Lr及S，扩展成int32后逐元素比较。标准K5窄输入是short，原CPU Block输出是int32，二者数值逐元素相同，验证了融合窄化。
- 每个方向的每个位置都检查D个候选，包括首点、d0/dD-1、图像边界及跨tile边界。错误会打印阶段、方向、y/x/d和CPU/GPU数值；路径min错误打印方向和位置。
- 比较诊断整数argmin Q4（验证相同最小值时的最小d规则）、唯一性/整数亚像素后图、Speckle前selected及Speckle后完整图。完整数值图一致也同时保证无效掩码一致。

最初WG128运行的原始日志 `results/sgm-correctness-wg128.log`：26个合成案例 + hover35左右70张图，全量检查通过，累计18,848,197,530个整数检查（含多种中间量和重复布局，不是独立像素数）。最终追加了原窄类型守卫边界P2=6197/6198，并在正式WG64下复查全部hover35；最终32个合成案例与70张真实图全部通过，累计37,603,084,776个整数检查；Scalar/AVX2的cost、各方向Lr和S在全部70张真实图也逐元素比较。最终原始日志 `sgm-correctness.log` 为准。小图使用WG32/64、整线及tile5、两种WTA布局；真实图交替整线和tile32，检查全部像素，不抽样。

案例包含：极值、常量平局、棋盘、首末列边界、随机、cap1/63、minD0/-16/+3、D2/7/16，以及D256/K15/H5和minD0/-256。P1/P2=0、uniqueness0/10/100、P2=100000覆盖宽状态和比较边界。K5原类型判定的6197/6198跨窄/宽分支；没有人为增加饱和操作。Block int32加法、short无损转换、路径最小值归一化和累计顺序均保持原规则。

原 `custom_reference_equivalence` CPU测试通过，源码路径/选择/AVX2 headers与reference_sgm的SHA和V1.2相同（见audit）。CPU后端和OpenCV默认分派保留。

## 单独WTA分数注入

`source/wta_correctness.cpp` 对两布局、两类型直接注入构造分数，18180个像素全部通过。覆盖D2/7/16/128/256、minD0/-128/+3、uniqueness0/10/100、常量平局、无竞争候选、竞争排除best±1、正负整数插值、整数端点与高分数乘100。参考以逐候选比较检查唯一性，不使用GPU的归约实现。日志 `wta-correctness.log` 保存187个平局、1569个负插值、1525个正插值、2620个拒绝的覆盖计数（回放布局前统计）。

## 真实适配器与后处理

`run_bench.py validate` 在原标定/remap、左右匹配及SDK入口运行35帧，依次Scalar、AVX2、clbt、clblock、clsgm、clsgm_wta。每组exit0且35行统计；对照在计时后执行：

1. Scalar保存每输入帧双侧完整signed Q4（PNG用+32768无损编码），其余后端逐像素精确比较。
2. Q4图包含原CPU Speckle输出；因此验证了Speckle结果和无效掩码，而不是只比较有效深度点数量。
3. 在原CPU LR代码中仅调试时记录每个采样位置的决策：0无有效左视差/未采样，1右像素越界，2 LR拒绝，3 LR通过。整张决策图PNG逐像素一致；LR门限/取整/采样顺序没有改变。
4. 将sampled/matched/valid及LR计数连同有序hit_points_c0的每个xyz float32位写入二进制基准，逐字节比较长度与内容。验证了点数量、顺序及数值。计数均远小于2^24，存入float32无损。
5. 正式525帧又核对每帧输出计数序列，确认不同后端同帧的sampled/matched/valid/LR完全相同；完整Q4/LR/点数值检查来自上述35个不同输入的验证。

正式profiling组不设置 `SGBM_Q4_DIR`，不保留调试图及中间体，不回读Lr/S；调试检查时间不进入正式latency。GPU结果在原Q4表示下进入原CPU Speckle，然后进行LR与深度，没有提前改成整数或float disparity。

全部自研后端最终完整Q4逐像素一致率100%，无效掩码一致率100%；逐采样LR决策及有序深度点数值一致率100%。这是对同一CPU参考的等价性指标。

## 失败与证据

设备不存在时明确报告OpenCL GPU选择失败，实测exit5，不静默回退CPU。`evidence/gpu-failure.log`及`final-checks.json`保留结果；AVX2和旧GPU后续CPU分派日志确认avx2=1/cpu_kernel=3，OpenCV构建派发信息也保存，OPENCV_CPU_DISABLE未设置。构建、测试、显式后端日志、原始CSV/JSON和telemetry都保留。`audit_results.py`校验测试规模、相同二进制/kernel SHA、传输字节/次数、输出序列、原CPU数学文件SHA和V1.2文件清单；`audit.json`保留源文件及Q4/LR/深度基准SHA。

OpenCV输出与自研仍存在上一阶段已记录的差异；本阶段不改OpenCV输出去匹配自研，也不将OpenCV当作自研三路径逐位reference。
