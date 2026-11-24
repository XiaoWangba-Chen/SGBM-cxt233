# OpenCL 环境验证

测试日期：2026-11-24（Asia/Shanghai）；工作副本分支：`experiment/opencl-baseline`，快照提交 `ebdaafb`。实验目录原来没有 Git 仓库，故只在 `sgbm-benchmark` 基准副本初始化版本控制；ACE27-UAV 产品工作树没有修改。

## 本机状态

| 项目 | 实测 |
|---|---|
| OS/CPU | Ubuntu x86_64；Intel Core i7-13650HX，20 个逻辑 CPU；AVX2 可用 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8 GiB |
| NVIDIA 驱动 | 570.211.01；`nvidia-smi` 正常 |
| ICD / Loader | `clinfo` 枚举 2 个平台；NVIDIA CUDA 与 Intel Graphics；`libOpenCL.so` 可链接 |
| OpenCL 平台/设备 | NVIDIA OpenCL 3.0 CUDA 12.8.99；设备 OpenCL 3.0，OpenCL C 1.2 |
| OpenCL C 编译 | smoke kernel 使用 `-cl-std=CL1.2` 编译成功 |
| 最大 Work Group | 1024 |
| Local Memory | 49,152 bytes（48 KiB） |
| Global Memory | 8,195,211,264 bytes（约 7.63 GiB；驱动设备容量） |
| Event Profiling | `CL_QUEUE_PROFILING_ENABLE` 创建队列成功；Kernel START/END 时间查询成功 |

OpenCL 1.2 API smoke 程序位于 [`experiment/opencl_smoke.cpp`](experiment/opencl_smoke.cpp)。它遍历平台并按 vendor 选择 NVIDIA GPU，创建 context/queue，运行整型向量加法 kernel，传输 1,048,576 项，并验证全部正确：`bad=0`。单次 kernel event 为 0.0143 ms；该次含队列写入、读回和同步的 host 端到端为 3.04 ms。该小测试用于环境连通性，不代表稳态性能。

设备运行时状态采样时 GPU 约 50°C、利用率约 17%（系统显示/其他进程影响，非本次 kernel 单独归因），显存约 11 MiB 已用。笔记本 GPU 的电源/热状态会变化，数据不用于推断 RK3576。

## 依赖与安装

本机已有 OpenCL ICD loader、NVIDIA ICD、`clinfo` 和头文件，无需安装。若新 Ubuntu 环境缺失，可安装通用 loader/头文件和诊断工具：

```bash
sudo apt update
sudo apt install ocl-icd-libopencl1 ocl-icd-opencl-dev opencl-headers clinfo
```

还需为目标 GPU 安装对应厂商驱动/ICD；不要把 CUDA Toolkit 当作 OpenCL Runtime 的替代品。NVIDIA 驱动安装方式应依 Ubuntu 发行版和设备选择。程序只链接 `-lOpenCL` 并使用 OpenCL 1.2 C API，无 NVIDIA 专用 kernel/API。

## 复现

```bash
clinfo
g++ -O3 -DNDEBUG experiment/opencl_smoke.cpp -lOpenCL -o /tmp/opencl_smoke
/tmp/opencl_smoke
```

完整设备清单可从本机 `clinfo` 重新采集。OpenCL 3.0 的设备版本不意味着所有 OpenCL 2.x/3.x 可选特性都启用；本阶段只依赖设备报告支持的 OpenCL C 1.2 核心接口。
