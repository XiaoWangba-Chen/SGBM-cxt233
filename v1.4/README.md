# V1.4 特征预处理与工作区实验

本目录是 V1.3 的独立实验副本，原 V1.3 与产品源码保持不变。原有 OpenCV、Scalar、AVX2、OpenCL BT/Block/SGM/WTA 后端均保留；CPU golden 仍可选用。V1.4 GPU features 是独立 backend，不作为默认后端，也不静默回退CPU。

构建普通/A：

```bash
cmake -S v1.4/source -B v1.4/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/home/cxt/SB/zjl_uav/.unav-local/sdk
cmake --build v1.4/build -j4
```

左右共享workspace开关：`-DSGBM_V14_SHARE_WORKSPACE=ON`。C的BT scratch/rolling复用开关：`-DSGBM_V14_REUSE_BT_SCRATCH=ON`，要求同时启用workspace共享。对应已测构建为 `build`（A/普通）、`build-shared`（B）和 `build-shared-reuse`（C）。全部选项默认OFF。

正确性工具：`feature_correctness`、`sgm_correctness`、`wta_correctness`、`custom_sgbm_test`。完整真实输入双侧Q4/LR/点云比对与长测/fixed-FPS运行脚本和原始产物见 `results/`、`q4-custom/`。复现实验配置和测试范围详见本目录报告。

## V1.4报告

- [OPENCL_FEATURE.md](OPENCL_FEATURE.md)
- [BUFFER_LIFETIME.md](BUFFER_LIFETIME.md)
- [MEMORY_REUSE.md](MEMORY_REUSE.md)
- [CORRECTNESS.md](CORRECTNESS.md)
- [FIXED_FPS.md](FIXED_FPS.md)
- [RESULTS.md](RESULTS.md)
- [NEXT_STEP.md](NEXT_STEP.md)

所有性能数字均为RTX 4060 Laptop实测，不代表RK3576的性能。RK部署需要用板端驱动、内存预算和完整正确性套件重新验证。
