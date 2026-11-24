# CPU 基线与 SGBM 阶段性能分析

> V1.2 更正：原表“Q4转换”实际对应Block cost的int32→int16窄化（`convert_ms`），Q4输出融合在选择阶段。最新CPU/GPU实验见 [CPU_BASELINE_UPDATE.md](CPU_BASELINE_UPDATE.md) 与 [RESULTS.md](RESULTS.md)。

日期：2026-11-24。对象是 `next-20261123/source` 中从 OpenCV SGBM 结构复现的三路径实现，参数保持全尺寸配置：816×608 灰度，D=128，block=5，P1=200、P2=800、prefilterCap=63、uniqueness=10、speckleWindow=100、speckleRange=2，左右两遍匹配，LR=1.5 px，输出采样步长 4。输入是既有 hover35 集的 35 对图像，图像读取/解码在计时前；5 帧预热、30 帧统计。数据不足以完成 50+500 帧，故所有分位数样本数为 30。

## 构建与 CPU SIMD

本机 GCC 11.4.0、OpenCV 4.5.4，CMake `Release`（`-O3 -DNDEBUG`）。CPU 为 i7-13650HX，`/proc/cpuinfo` 含 AVX2；OpenCV `getBuildInformation()` 显示 dispatched code generation 含 AVX2，日志还报告运行时 `avx2_available=1`。所以 OpenCV SGBM 3WAY 使用的 OpenCV dispatch 构建具备 AVX2 路径。OpenCV 内部逐热循环的实际函数 dispatch 没有独立插桩，结论限于其构建/运行时能力证据。

当前适配器的自研参数只允许 `opencv/scalar/neon`，默认自研执行 Scalar；NEON 在 x86 上不可用且显式选择会被拒绝。自研库另有独立 AVX2 路径和运行时检测，但该适配器没有暴露选择入口，所以本次完整端到端对比是 OpenCV AVX2 dispatch 对自研 Scalar，并非已完成的“自研 AVX2 vs OpenCV AVX2”公平 SIMD 对比。`Scalar` 允许编译器自动向量化，不能等同禁用 SIMD。

## 未插桩整帧基线

累计 CPU time 按所有进程线程求和；100% 代表一颗逻辑 CPU 满载。RSS 是整个进程峰值，包含预加载图像、SDK、OpenCV 和线程运行时。

| Backend | Mean ms | Median ms | P95 ms | P99 ms | CPU ms/frame | CPU 占用（一核=100%） | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| OpenCV SGBM 3WAY | 42.02 | 41.47 | 45.84 | 47.23 | 144.04 | 341.7%（约3.42核） | 109.7 |
| 自研 SGBM Scalar | 168.23 | 167.47 | 173.99 | 176.95 | 171.74 | 102.0%（约1.02核） | 120.0 |

两者均完整处理 30 帧且无失败。有效/匹配计数分别为 OpenCV 231,250/232,909、自研 218,386/219,698（每组总采样 930,240）。计数不同反映算法细节/结果不同，不作为准确率结论；当前集合没有视差真值，不能报告视差误差或宣称精度等价。已有 CPU correctness 工具 `custom/custom_sgbm_test.cpp` 与参考实现验证数学/内核等价，历史 ARM NEON 测试记录见 `custom/results/validation.txt`。

## 本机阶段 profile

同一帧集另跑 profile build，以函数/行级阶段边界计时；不在像素或视差循环中读时钟。自研单侧阶段表是左右两次结果求和，除以整帧 processing mean 得到占比，因阶段计时边界和整帧时钟边界略有差异，合计不要求严格 100%。

| 阶段（左右合计） | Mean ms | 占 processing |
|---|---:|---:|
| 特征预处理 | 11.89 | 7.1% |
| BT 像素代价 | 19.76 | 11.8% |
| Block/窗口代价聚合 | 25.58 | 15.3% |
| SGM 路径代价聚合 | 54.39 | 32.4% |
| WTA、唯一性、亚像素选择 | 33.13 | 19.8% |
| Speckle 连通域过滤 | 12.46 | 7.4% |
| Block cost 32→16位窄化 | 7.60 | 4.5% |
| 校正 remap（两目） | 1.13 | 0.7% |
| LR 检查、点生成等后处理 | 0.17 | 0.1% |

阶段耗时直接支撑的本机主要瓶颈是路径递推、视差选择、BT/块代价处理；路径聚合单项最大。Stage profile 与 plain 总时延分别为 167.68 ms 和 168.23 ms（约 -0.33%，小于运行波动，不能解读为插桩让程序变快）。插桩将计时器放在行阶段边界或预处理/过滤块边界，避免像素内层频繁调用。profile 版本额外输出阶段/计数；本次未独立做跨多轮随机 AB 的插桩方差估计，因此开销结论仅是这组样本的观测。

## 历史 RK3576 profile（另列，不与本机混比）

仓库已有 `next-20261123/results-diagnose-20261123-105326/scalar-s1-d128-profile.json`，设备为 RK3576，30 帧、5 预热、同 816×608/D128 配置。它是 ARM Scalar（编译器仍可自动向量化），非当前 RTX 4060 CPU 数据；该设备端整帧 1040.70 ms。对应阶段左右合计：预处理47.45 ms（4.56%）、BT124.82（11.99%）、窗口192.37（18.48%）、SGM路径464.13（44.60%）、选择112.92（10.85%）、speckle33.53（3.22%）、转换48.37（4.65%）、remap14.34（1.38%）、后处理0.49（0.05%）。阶段差额包含边界/调度开销。该数字只说明该 RK3576 源码快照上的 profile 结果，不可外推到 RTX 4060 的速度。

## 执行结构、依赖与缓冲区

每侧执行链为图像特征（中心强度与梯度、BT 上下界）→行环形缓存生成 BT 像素代价及 block 水平/垂直滑窗和→逐行 3 个方向 SGM 递推→累计路径分数 WTA/唯一性/二次亚像素→Speckle 过滤→Q4 输出。每条递推依赖前一像素（左右路径）或上一行相邻像素（垂直/对角路径），同一路径内不是全局独立；不同路径的代价分量可以按像素并行，但聚合分数汇总受同步/内存布局影响。左右两遍相互独立，工程已有固定线程执行选项，但默认配置仍为串行。

以 N=W-D+1=689 个合法中心列、P=496,128 为单侧像素数，实际窄状态条件满足时估算每 matcher 的主要容量：6 个特征平面约 5.68 MiB，5 行 BT ring 约 0.84 MiB，vertical 与两行/块状态和分数等约 1.35 MiB，raw/label/queue 约 4.20 MiB，合计约 11.7 MiB/侧（两侧约23.4 MiB），与进程 RSS 的其他固定开销分开。向量有容量余量且临时输出由 OpenCV 管理，故这是按维度的缓冲估计，不是 RSS 增量测量。

若朴素物化完整 `H×W×D` 代价体：`816×608×128=63,700,992` 元素，uint8 为 60.75 MiB，uint16 为 121.5 MiB；完整 16-bit 视差图为 0.949 MiB。工程实际上按有效行 N、滑动窗口 ring 和行状态在线复用，不物化整幅 volume。BT 可按像素/视差候选并行；窗口聚合可按行/视差并行但横向前缀更新和数据复用需设计；路径递推有沿路径序列依赖但可跨行、方向、图像和 disparities 分块并行；WTA 是每像素归约；Speckle 连通域适合 GPU，但需要全局连通/迭代或等价标记策略。

因此下一阶段建议先做**BT 代价计算的 GPU 原型**并与 CPU block 聚合接口衔接：它有高并行潜力，边界明确，输出仅为当前行/ring 数据；不要把完整代价体读回 CPU。若实现必须传回完整 `H×W×D`，传输将过大。后续可评估 Block 行窗口聚合与 BT 融合，避免往返；路径聚合潜力也高但递推依赖和跨行同步复杂，暂缓第一步。

## 原始结果与复现

本机逐帧原始 CSV、日志和 JSON 汇总位于 `experiment/results/`；样本 30。实验用源码副本取自 `next-20261123/source`，没有修改 `custom/` 中已验证的原始实现。OpenCL 小程序见 `experiment/opencl_smoke.cpp`，传输测试见 `experiment/transfer_bench.cpp`。
