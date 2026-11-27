# RK3576_PORTING

状态：V1.5 源码快照已在板端 V2.0 隔离目录完成 ARM64 Release 构建；首轮 OpenCL correctness 揭示并修复两处板端问题，完整 SGM correctness 正在重跑。源码镜像位于远端 `/home/hzhy/sgbm-benchmark/rk3576-v2.0/v1.5/source/`。

## 已知需检查的代码点

- `opencl_cost.cpp`、`opencl_sgm.cpp`：`SGBM_CL_DEVICE` 通过 platform/device 文本筛选设备，需确认空值和 ARM vendor 字符串的错误处理清晰，并在无候选设备时明确失败。
- OpenCL host 代码目前主要查询阶段性能；V2.0 需增加设备能力与 kernel work-group/local/private memory/preferred multiple 只读输出。
- `custom_sgbm_avx2.hpp` 的 x86 include 有架构保护；`custom_sgbm.cpp` 将 AVX2 路径限定在 x86，NEON 应由 ARM64 选择逻辑调用。显式请求不可用 SIMD 必须失败。
- 构建系统当前依赖现成 OpenCV、OpenCL、`uav_nav` SDK；RK 编译需使用已存在的板端 SDK/流程，不能重建产品默认后端。
- V1.5 OpenCL kernel 使用 CL1.2 语法目标。需保留此约束。

## 板端构建和测试记录

- RK3576 GCC/OpenCV 4.5.4 Release 构建成功；复用已有 SDK、vendor、数据集和 build 流程。V2.0 源码与结果在远端独立目录，未改旧工作树。
- CTest：CPU reference equivalence 与 AArch64 NEON kernel tests 均通过；NEON 测试覆盖 7,650 个 BT/path/argmin/competitor/fused-state fixed-point cases。
- OpenCL feature correctness：通过，尺寸4×cap3×seed3，natural/reverse planes逐项一致。
- 最小 Mali 探针：通过，结果0错误，Event profiling可读，WG32 local barrier正确。
- 首次 OpenCL cost test 报 `CL_INVALID_KERNEL_ARGS (-52)`。检查 `cost.cl::bt` 签名确认有14个参数而host只设置13个；V2.0显式设置 `reverse=0`，与目标特征已反向布局的既有 CPU reference公式相符。
- correctness工具原本无条件请求 AVX2，ARM上在 GPU 对照前退出。V2.0按架构改用 NEON，x86仍使用AVX2。
- 首轮完整 SGM 流式正确性在合成 D=7 窄int16 case遇到 `clEnqueueFillBuffer -30`。原4-byte fill pattern清零了非4字节倍数buffer；改成1-byte零pattern后重跑。残缺旧日志保留在远端 `results/sgm-correctness-t64-wg32.log`；新一轮输出见 `...retry.log` 和退出码文件。
- V2.0设备诊断输出 OpenCL设备和每个kernel limits。无 GPU fallback；任何设备/kernel构建错误保持明确失败。

本机x86 Release构建与CPU测试也通过，但板端编译已提供更强ARM验证。尚未完成最终35对完整SGM结果，待重跑日志确认。

CPU基线审计：共享GPU工作区宏在旧adapter中也作用于CPU，导致该构建下custom_parallel=1/2仍按共享matcher串行。V2.0不修改产品adapter，改用独立CPU Release构建关闭SGBM_V14_SHARE_WORKSPACE，另复用已存在的combined三开关（BT16/cache-min/fuse）重新筛选。旧cpu-screen-neon-m*仅表示共享CPU matcher的串行观测，不用于最佳NEON线程结论。
