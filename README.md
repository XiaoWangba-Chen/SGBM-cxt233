# SGBM Benchmark V2.4 AI2 验收版源码

本仓库保留 V2.4 AI2 验收交付使用的最新版 SGBM 源码。相较直接使用 OpenCV `StereoSGBM`，本实现重点优化了计算并行度和运行时内存管理，同时保留 OpenCV 后端作为对照选项。

## 相对 OpenCV SGBM 的优化特点

- **多硬件后端**：除 OpenCV 后端外，提供自定义 CPU 和 OpenCL 实现。CPU 路径支持 AVX2/NEON SIMD；GPU 路径将匹配代价、SGM 聚合和视差选择放到 OpenCL 执行。
- **减少临时内存与重复分配**：复用持久化工作区，以滚动状态缓冲区处理 SGM 聚合；在数值范围满足条件时使用 16 位中间状态，降低缓冲区占用。
- **GPU 流式处理**：支持按行块（tile）处理图像，并复用设备侧缓冲区；GPU 特征也可在同一帧左右匹配间复用，减少重复准备和主机到设备的数据传输。
- **保持结果可核对**：自定义路径保留三路径 SGM 配置及正确性测试，并可切换 OpenCV 后端进行同环境对照。具体速度和内存收益取决于设备、OpenCL 驱动、图像尺寸和参数；本源码包不附带基准结果。

旧实验目录、基准测试输出、报告、数据集和本地构建产物已从当前工作树中移除；需要追溯时，可在此前的 Git 历史中查看。

## 目录结构

- `v1.5/source/`：C++17 实现、OpenCL 内核、CMake 配置，以及源码级正确性和安全测试程序。
- `vendor/`：基准程序依赖的源码，包括 VIO 接口、Eigen、ACE 和 `uav_nav`。
- `calibration.hpp`：编译进基准程序的标定参数。

源码目录保留了历史路径名 `v1.5`，因为当前 CMake 工程和验收源码快照都使用此路径。

## 环境依赖

- CMake 3.16 或更高版本，以及支持 C++17 的编译器。
- OpenCV 开发文件，包含 `core`、`imgproc`、`imgcodecs` 和 `calib3d` 模块。
- OpenCL 头文件、动态库和运行时。
- 可被 CMake 找到的 `uav_nav` 包（目标名为 `uav_nav::framework`）。该 SDK/软件包依赖具体环境，未作为构建产物打包；请通过 `CMAKE_PREFIX_PATH` 指定其安装前缀。

当前配置中的 AI1 故障注入测试使用 GNU 风格的链接器包装参数，因此受支持的构建环境为 Linux 和兼容的 GNU 链接器。macOS 尚未验证；尤其是其链接器可能需要调整这些安全测试目标。

## 编译

```sh
cmake -S v1.5/source -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/path/to/uav_nav/sdk
cmake --build build -j
```

如果 `uav_nav` 已安装在 CMake 的标准软件包搜索路径中，可以省略 `CMAKE_PREFIX_PATH`。

主程序为 `build/custom_benchmark`。数据集目录需包含 `pairs.txt`、`left/` 和 `right/`，图像尺寸为 816×608：

```text
custom_benchmark DATA THREADS SCALE WARMUP FRAMES DISPARITIES BACKEND PATHS PARALLEL_MODE
```

可用后端名称请以 `v1.5/source/main.cpp` 中的检查为准，包括 `opencv`、`scalar`、`neon`、`avx2`、`clbt`、`clblock`、`clsgm`、`clsgm_wta`、`gpu_features` 和 `gpu_stream`。硬件相关后端需要匹配的 CPU/GPU 和 OpenCL 运行时。

## 源码测试

CMake 工程通过 CTest 注册了保留的正确性测试。成功编译后可运行：

```sh
ctest --test-dir build --output-on-failure
```

编译和测试结果取决于本机安装的 OpenCV、OpenCL、`uav_nav` 以及可用硬件。本源码精简版不包含基准测试结果文件或数据集。
