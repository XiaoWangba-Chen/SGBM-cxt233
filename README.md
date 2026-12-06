# SGBM Benchmark V2.4 AI2 Acceptance Source

This repository has been reduced to the latest retained implementation: the V1.5 source snapshot used by the V2.4 AI2 acceptance delivery. Historical experiment folders, benchmark outputs, reports, datasets, and local build products were removed from the working tree. They remain available in earlier Git history.

## Layout

- `v1.5/source/`: C++17 implementation, OpenCL kernels, CMake configuration, and source-level correctness/safety executables.
- `vendor/`: pinned source dependencies used by the benchmark, including VIO contracts, Eigen, ACE, and `uav_nav` sources.
- `calibration.hpp`: calibration values compiled into the benchmark executable.

The source directory keeps its historical `v1.5` name because the CMake project and acceptance snapshot use that path.

## Requirements

- CMake 3.16 or newer and a C++17 compiler.
- OpenCV (`core`, `imgproc`, `imgcodecs`, `calib3d`) development files.
- OpenCL headers and loader/runtime.
- A discoverable `uav_nav` CMake package (`uav_nav::framework`). The SDK/package is environment-specific and is not bundled as a build artifact here; set `CMAKE_PREFIX_PATH` to its install prefix.

The included configuration uses GNU-style linker wrapping for the focused AI1 fault-injection executables, so Linux with a GNU-compatible linker is the supported build environment. macOS has not been validated; in particular, its linker may require adapting those safety-test targets.

## Build

```sh
cmake -S v1.5/source -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/path/to/uav_nav/sdk
cmake --build build -j
```

If `uav_nav` is already installed in a standard CMake package location, omit `CMAKE_PREFIX_PATH`.

The main executable is `build/custom_benchmark`. It expects a dataset directory containing `pairs.txt`, `left/`, and `right/` images at 816×608 resolution:

```text
custom_benchmark DATA THREADS SCALE WARMUP FRAMES DISPARITIES BACKEND PATHS PARALLEL_MODE
```

Available backend names are checked in `v1.5/source/main.cpp` (including `opencv`, `scalar`, `neon`, `avx2`, `clbt`, `clblock`, `clsgm`, `clsgm_wta`, `gpu_features`, and `gpu_stream`). Hardware-specific backends require a matching CPU/GPU and OpenCL runtime.

## Source tests

The CMake project registers the retained correctness tests with CTest. After a successful build, run:

```sh
ctest --test-dir build --output-on-failure
```

Build and test outcomes depend on the local OpenCV, OpenCL, and `uav_nav` installations and the available hardware. No benchmark result files or datasets are included in this source-only checkout.
