# SGBM V1.5 内存与流式处理实验

V1.5 是 V1.4 的独立实验副本；不改产品源码和历史版本。新增开关均为实验选项，默认关闭。当前完成 A（大型Buffer复用）和 B（共享workspace回归诊断）。C 的全图行流式实现及 D 的ring-buffer/DRAM实验尚未完成，不能把既有 `cl_sgm_tile` 扫描轴分块称为流式SGM：它仍保留全图 C/S。

## 构建

```bash
cmake -S v1.5/source -B v1.5/build-v15-base -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/home/cxt/SB/zjl_uav/.unav-local/sdk
cmake --build v1.5/build-v15-base -j4
```

V1.5独有选项：`SGBM_V15_REUSE_HORIZONTAL_S`（窄int16下复用Horizontal槽保存S）、`SGBM_V15_REUSE_GPU_FEATURES`（同一帧左右调用间复用GPU特征）、`SGBM_V15_SHARE_CONTEXT`（共享OpenCL context/program，但保留独立queue）。它们默认OFF；各阶段的组合及构建目录见报告和 `CMakeLists.txt`。

## 报告和证据

- [LARGE_BUFFER_REUSE.md](LARGE_BUFFER_REUSE.md)：A的正确性、buffer容量及正式性能。
- [SHARED_WORKSPACE_PROFILE.md](SHARED_WORKSPACE_PROFILE.md)：B的对照、回归定位和修复结果。
- [STREAMING_TILE.md](STREAMING_TILE.md)：C的真实行Tile架构、性能和限制。
- [TILE_DEPENDENCY.md](TILE_DEPENDENCY.md)：边界halo及跨Tile路径状态。
- [MEMORY_BUDGET.md](MEMORY_BUDGET.md)：各Tile实际Buffer容量和最大单Buffer。
- [RING_BUFFER.md](RING_BUFFER.md)：D阶段Halo Ring、复制量和性能结果。
- [MEMORY_ACCESS.md](MEMORY_ACCESS.md)：GPU内部源码访问模型与profiling分析。
- [CORRECTNESS.md](CORRECTNESS.md)：V1.5A/C/D正确性及剩余验证限制。
- [FIXED_FPS.md](FIXED_FPS.md)：5/10/15 FPS历史与当前结果。
- [STABILITY.md](STABILITY.md)：最新60秒稳定性、RSS/温度/频率采样。
- [RESULTS.md](RESULTS.md)：统一基线、Pareto候选、最终建议和限制。
- [NEXT_STEP.md](NEXT_STEP.md)：结论及后续建议。
- `results/`：benchmark原始CSV/JSON、遥测、日志；失败/无效批次保留并在报告标注。

## 流式运行

构建时启用既有共享工作区和H/S生命周期复用，然后以独立后端运行：

```bash
cmake -S v1.5/source -B v1.5/build-v15-stream -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/home/cxt/SB/zjl_uav/.unav-local/sdk -DSGBM_V14_SHARE_WORKSPACE=ON -DSGBM_V15_REUSE_HORIZONTAL_S=ON
cmake --build v1.5/build-v15-stream -j4
SGBM_STREAM_TILE=128 v1.5/build-v15-stream/custom_benchmark <data-dir> 4 1 50 525 128 gpu_stream 3 0
```

`SGBM_STREAM_RING=1`单独启用跨Tile Horizontal Halo Ring；默认关闭。完整体对照用`gpu_features`后端且不设置Stream Tile。窄/宽分支由原range guard决定。

所有设备性能均为 RTX 4060 Laptop 实测，不能外推RK3576。板端需重跑正确性、内存和性能验证。
