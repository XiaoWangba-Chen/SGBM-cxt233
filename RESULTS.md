# OpenCL 阶段验证与 CPU 基线结果

日期：2026-11-24。实验副本分支 `experiment/opencl-baseline`。本阶段只验证环境、分析源码并测 CPU/传输基线，**没有实现或运行 SGBM OpenCL kernel**。

## 结果摘要

- OpenCL NVIDIA GPU 枚举、OpenCL C 1.2 编译、H2D/D2H、Kernel 执行、结果校验和 Event profiling 全部通过；smoke kernel 1,048,576 项 `bad=0`。
- 统一本机 CPU 集为已有 35 对 816×608 图像、D=128、K=5、3 paths；5 warmup + 30 measured。OpenCV SGBM 3WAY（AVX2 dispatch build）mean 42.02 ms，P95 45.84 ms；自研当前适配器 Scalar mean 168.23 ms，P95 173.99 ms。两组各处理 30 帧，无失败。
- CPU 时间显示 OpenCV 约 3.42 个核，自研约 1.02 个核。OpenCV 延迟更低但占用更多核；不能将更少 CPU 核数和更低延迟混为一谈。
- 自研本机分阶段 profile 中 SGM 路径聚合 54.39 ms（32.4%）最大，其次 WTA/唯一性/亚像素 33.13 ms（19.8%）、Block 窗口聚合25.58 ms（15.3%）、BT19.76 ms（11.8%）。
- 双目输入约0.947 MiB，单次 H2D event median 0.113 ms；朴素 uint8 完整代价体 60.75 MiB，已测单向 event median 约12.0 ms（uint16 121.5 MiB 约23 ms）。BT 是否整体获益仍需 kernel 实测，但若 D2H 完整体，传输有明显抵消风险。
- 朴素五路径 int32 状态体上界约1.187 GiB；现有实现以行 ring 和滚动状态避免了该分配。

## 答案与下一步

**当前主要瓶颈**：本机自研实现的行路径递推约占三分之一，其次是视差选择及 block 代价处理。历史 RK3576 profile（单独标注于 `CPU_PROFILE.md`）则显示路径递推约45%，方向一致但数值不可跨设备套用。

**高并行潜力**：BT 候选计算可按像素/视差并行；Block 窗口按行与 disparity 并行但要保留水平滑窗数据复用；WTA/唯一性/亚像素按像素归约；左右两遍相互独立。路径递推依赖相邻点/前一行状态，适合方向、行/块和 disparity 内部并行，但同步/布局复杂。Speckle 连通域也可并行化，需等价标签传播或连通实现。

**只迁移 BT 是否会被传输抵消**：传双目约0.95 MiB，本轮实测 H2D event 中位数约0.113 ms、host 同步约0.196 ms；实际 BT kernel 和同步成本尚未测。若设计要求把完整 60.75 MiB uint8 cost volume 拉回 CPU，测得单向约12 ms、往返约24 ms，存在抵消收益的风险。因此 BT 原型应输出当前行/滑窗所需数据或继续在 GPU 上做 Block 聚合，不能先验认定加速。

**优先顺序**：下一阶段先做 BT kernel 原型，按每行或分块输出并直接接 GPU Block 聚合验证传输边界；接着评估 Block 融合/缓存。路径代价聚合虽然耗时最大且并行潜力高，但递推依赖和路径状态容量更复杂，待数据布局与同步方案明确后再移植。算法公式、路径数量、视差范围、分辨率、精度要求不变。

**复用方式**：保留 `custom/` 已验证 CPU 实现作为 golden baseline；复用 `CustomSgbm` 配置、Q4 输出约定、BT/窗口缓冲、阶段 timing、参考全量 `reference_sgm`、`custom_sgbm_test` 正确性测试、同一数据集 `data-hover35`、原 `pairs.txt` 与适配器回放工具。GPU 后端只在独立实验副本增加 OpenCL backend 和可选 dispatch，不改默认后端。逐帧比较内部 cost/selected/disparity，再用现有左右一致性和 depth 输出验证；最后在 RK3576 重测，不用 RTX 数字预测板端性能。

## 数据局限

数据集仅35帧，未达到建议的50预热+500统计。没有真值视差图，所以只能报告当前输出计数，不能证明 OpenCV/自研输出精度一致。配置与历史测试保持同一数据、分辨率和 D；OpenCV 有 AVX2 dispatch，而当前适配器自研端没有开放其独立 AVX2 内核，因此此组比较并非对称 SIMD 后端比较。CPU 未固定核心/频率，桌面有其他进程，30样本适合阶段方向判断，不代表长时间热稳态或实时保证。RSS 是进程峰值，不是算法净增内存。

传输测试受本机内存压力影响：完整五路径状态体和稳定空 kernel 分布没有成功测完；全量代价体测量使用超出本实现工作集的朴素物化尺寸。具体成功/失败项见 `GPU_TRANSFER.md` 与 `experiment/results/transfer.csv`。

完整环境和源码结构见 [`OPENCL_ENV.md`](OPENCL_ENV.md)、[`CPU_PROFILE.md`](CPU_PROFILE.md)、[`GPU_TRANSFER.md`](GPU_TRANSFER.md)。
