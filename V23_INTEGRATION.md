# SGBM GPU V2.3 源码级联合集成说明 (`V23_INTEGRATION.md`)

## 1. 分支隔离与冻结提交核查

本轮集成严格在独立分支与独立工作树中完成，未连接 RK3576，未修改任何历史实验工作树（`v2.0`、`v2.0-baseline`、`v2.1-*`、`v2.2-*`、`v2.3-ai1-ready`、`v2.3-cpu-post`）及产品默认后端（`StereoDepthBackend::OpenCvSgbm`）。

| 基线 / 来源分支 | 工作树路径 | 冻结 Git Commit SHA | 核查状态 |
|---|---|---|---|
| **V2.0 共同冻结基线** | `/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.0-baseline` | `715c4d088d74fdf4f517bbaec4b44599c0e2bacb` | `merge-base` 精确一致，工作树零改动 |
| **AI 1 V2.2 最终有效提交** (`experiment/rk3576-v2.2-cost-memory`) | `/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.2-cost-memory` | `b05b1bd86524253db01a9b1364145f90c72aa85d` | 含 `1da697e → aacbb82 → 4132821 → 647cebb → b05b1bd`，只读零改动 |
| **AI 2 V2.2 最终有效提交** (`experiment/rk3576-v2.2-sgm-fusion`) | `/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.2-sgm-fusion` | `db829ff5c9921f6718b6f6385c2c02e803e6d5ac` | 含 V2.1 链 `2337b8f..ca3ea7b` 及 V2.2 `a0abbef → db829ff`（覆盖 `A1/A2/A3` 融合、`COALESCED_SUB8`、`HOST_OPT`），只读零改动 |
| **V2.3 独立联合集成分支** (`experiment/rk3576-v2.3-integrated`) | `/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated` | 基于 `db829ff` 双亲合并 `b05b1bd` 并完成逻辑集成 | 独立构建目录 `experiment-build/host-v23`、`host-cpu`、`host-cpu-opt` |

*(注：经核查 AI 2 另有一早期中间分支 `experiment/rk3576-v2.2-sgm-path` (`3a3d853`)，仅含 `FUSE_WTA=0/1` 原型；`experiment/rk3576-v2.2-sgm-fusion` (`db829ff`) 完整包含 `FUSE_WTA=0/1/2/3` (`A0/A1/A2/A3`) 及 `final_50plus525.json` 全部实验记录，确认为 AI 2 V2.2 最终有效提交。)*

---

## 2. 核心源码合并清单

| 文件路径 | AI 1 V2.2 改动 | AI 2 V2.2 改动 | V2.3 联合集成处理 |
|---|---|---|---|
| [cost.cl](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/v1.5/source/cost.cl) | 新增 `bt_sample`、`bt_vec4`、`bt_box_h_fused`、`bt_box_h_local8`、`bt_box_h_register`、`box_h_vec4`、`box_h_stream_vec4`、`box_h_stream_slide`、`box_v_stream_slide` | 未改动 | 完整保留 AI 1 全部 Kernel，保持公共 `horizontal_` (`ushort`) 与 `cost_` (`[tileRows][N][D]`) 内存契约不变 |
| [sgm.cl](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/v1.5/source/sgm.cl) | 在文件末尾新增 `wta_top4_16/32`、`wta_tile_coop16/32`、`wta_tile_top4_16/32` | 在 `WTA_KERNEL` 前新增 `path_red*`、`path_sub*`、`path_bidir*`、`path_sub8_coal*`、`path_ud_wta*` (`A1`)、`path_ud_grp*` + `wta_slim*` (`A2`) | 逐段审查宏定义、辅助函数与局部内存声明（如 `wta_tile_coop16/32` 固定 `__local int [16]`），确认零符号碰撞并对齐启动维度 |
| [opencl_cost.hpp](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/v1.5/source/opencl_cost.hpp) | `ClMetrics` 增加 `bt_block_fused_ms` | 未改动 | 保留 `bt_block_fused_ms` 并补充 `device_copy_ms`、`events_profiled`、`bt_scratch_allocated`、`fast_queue_active` 及 `active_*` 实际分派审计字段 |
| [opencl_sgm.hpp](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/v1.5/source/opencl_sgm.hpp) | 增加 14 个 BT/Block/WTA `cl_kernel` 成员 | 增加 `SgmEnvPlan`、`KernelResInfo`、`queue_fast_`/`active_q_`、5 组静态参数缓存及 33 个 SGM/融合 `cl_kernel` 成员 | 统一整合全部 51 个 `cl_kernel` 句柄、双队列状态与统一环境变量结构体 `SgmEnvPlan` |
| [opencl_sgm.cpp](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/v1.5/source/opencl_sgm.cpp) | 流式与非流式 BT/Block/WTA 候选分派、`kind=14` 统计 | `Mode 4` / `BIDIR_H` / `A1/A2/A3` 分派、`HOST_OPT` 参数缓存、`active_q_` 快队列、时间线追踪 | 人工逐行重构合并，解决下方全部 7 类逻辑冲突与生命周期耦合问题 |
| [stereo_depth_adapter.cpp](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/v1.5/source/stereo_depth_adapter.cpp) / [custom_sgbm.cpp](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/v1.5/source/custom_sgbm.cpp) / [main.cpp](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/v1.5/source/main.cpp) | `main.cpp` 输出 `bt_block_fused` | 未改动 | 解耦 `Profile=0` 生产模式统计（保留真实 `device_bytes`、`launches`、左右 `speckle_ms`、`enqueue_ms`、`wait_ms`，并拆分 `lr_ms` 与 `depth_ms`） |
| [sgm_correctness.cpp](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/v1.5/source/sgm_correctness.cpp) / [v23_buffer_switch_test.cpp](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/v1.5/source/v23_buffer_switch_test.cpp) | `opencl_correctness.cpp` 增加 `--synthetic-only` | `sgm_correctness.cpp` 扩展至 44 组 `D128` 窄/宽与极窄 `N` 边界 | 在流式校验分支补齐 `SGBM_CL_WG`/`SGBM_CL_LAYOUT`/`SGBM_SGM_WG` 解析以真实覆盖 `wta_tile_coop`，并新增 17 步连续多帧 Buffer 复用与动态配置切换测试 |

---

## 3. 七项关键 Host / Kernel 逻辑冲突解决细节

### 3.1 Event `kind` 编号冲突消除
- AI 1 使用 `kind = 14` 统计 `bt_box_h_register`（写入 `metrics_.bt_block_fused_ms`）；AI 2 原实验代码将已淘汰的 `transpose_cost` 也标为 `kind = 14`。
- **解决方案**：`kind = 14` 专供 AI 1 的 `bt_block_fused_ms`，`transpose_cost` 迁至 `kind = 15`；同时 `kind = 8`（`haloRing_` 设备内拷贝与 `rolling_` 填充）独立统计至 `metrics_.device_copy_ms`，`kern_sum_ms` 集合严格覆盖 `{1, 2, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15}`。

### 3.2 `ClMetrics` 与生产模式（`Profile=0`）统计解耦
- 原 V2.2 中当 `SGBM_PROFILE` 未设置时，`StereoDepthAdapter` 向 `CustomSgbm::compute` 传入 `timing = nullptr`，导致 `OpenClSgm` 已无开销统计出的 `device_bytes`、`launches`、`enqueue_ms`、`wait_ms` 以及 CPU `speckle_ms` 全部被丢弃并在 JSON 中误记为 `0.0`。
- **解决方案**：在 `CustomSgbmConfig` 中引入 `profile_cpu_stages`（`Profile=0` 时跳过逐行 CPU 计时器但保留单次左右 `speckle_ms` 计时与 `t.gpu` 汇总），并在 `ClMetrics` 中记录 `events_profiled` 布尔位；当 `events_profiled == false`（`HOST_OPT=1 + Profile=0` 快队列）时，评测器将未采集的 GPU Event 与时间线字段统一输出为 `null`，绝不伪造为 `0.0`。

### 3.3 `HOST_OPT=1` 静态参数绑定完整覆盖 AI 1 新 Kernel
- 在 Tile 循环外对 AI 1 全部新增流式核完成静态参数外提：
  - `btHregister_`（15 参数）：循环外静态绑定 `0..8, 11, 12, 14`，循环内仅更新 `arg 9 (y0)`，并在首块/尾块行高变化时按需更新 `arg 10 (btRows)` 与 `arg 13 (carry_off)`；
  - `btHfused_` / `btHlocal_` / `btVec4_` / `bhStreamSlide_` / `bhStreamVec4_`：同样外提全部跨 Tile 不变参数；
  - `bvStreamSlide_`（8 参数）：循环外静态绑定 `0..3, 5..7`，循环内仅在尾块 `tileRows != prev_tileRows` 时更新 `arg 4`；
  - `wtaTileCoop16/32_`（13 参数）：在 `fmode == 0` 时静态绑定 `0..8, 11, 12 (coopLanes)`，并固定以 `coopWg = 16` 启动以严格匹配其 `__local int [16]` 共享内存上界（消除任意外部 `SGBM_CL_WG` 下潜在越界隐患）。

### 3.4 `active_q_` 双队列统一与同步安全
- AI 1 新增的所有 Kernel 启动与 `haloRing_` `copy_device` 均统一路由至 `active_q_`（`Profile=1` 走带 Profiling 的 `queue_`，`HOST_OPT=1 && Profile=0 && !debug` 走零 Event 的 `queue_fast_`）。
- 当跨帧动态切换 `SGBM_PROFILE=1 ↔ 0` 时，入口处自动检测 `active_q_ != next_q` 并执行 `clFinish(active_q_)` 排空前序队列，防止跨队列读写竞争。

### 3.5 51 个 Kernel 句柄的创建、属性查询与析构释放
- `OpenClSgm` 构造函数通过统一描述符表创建全部 51 个 Kernel 并校验返回码，析构函数先 `clFinish(queue_)` / `clFinish(queue_fast_)`、释放 `last_sync_event_` 与 `events_`、清空全部 17 个 `cl_mem` Buffer，再逐一 `clReleaseKernel` 释放全部 51 个 Kernel 句柄。

### 3.6 消费关系驱动的 `bt_scratch_` 生命周期与防空绑定保护
- 在 Buffer 分配**之前**先执行 `resolve_fusion_strategy` 求解实际生效的 `fmode`（而非仅读取 `SGBM_SGM_FUSE_WTA` 环境变量），综合判定 4 个消费条件：
  1. `streaming == true`；
  2. `useBtBlockFusion == true`（如 `AI1_BT_BLOCK_REGISTER_X ∈ {4,8,16}` 且 `K == 5`）；
  3. 水平 SGM 不写 `rolling`（即 `(BIDIR_H && D == 128)` 或 `mode_d[0] != 0 && mode_d[1] != 0`）；
  4. 垂直/WTA 阶段不使用 `bt_scratch_` 存放分组摘要（即实际解析出的 `fmode != 2`）。
- 仅当 `SGBM_OMIT_BT_SCRATCH=1` 且上述 4 项全部满足时跳过 `bt_scratch_` 分配（`T=32` 净省 `3,174,912 B = 3.028 MiB`）；水平 `Mode 1..4` 在 `carry == 0 && save_rolling == 0` 下自动绑定已分配的 `rolling_` 作为只读占位句柄，杜绝向 `clSetKernelArg` 传入空 `cl_mem`，并在所有真实消费 `bt_scratch_` 的分支入口设置 `require_mem` 强断言。

### 3.7 环境变量集中解析与 WTA 互斥分派
- `make_sgm_plan` 单次集中解析全部 `SGBM_*` 与 `AI1_*` 环境变量（同时修复 `SGBM_PROFILE=0` 字符串显式置零语义）。
- WTA 三条执行路径在运行期严格互斥：`fmode == 0`（独立 WTA：优先 `wta_tile_coop16/32`，否则 `wta_tile16/32`）、`fmode == 1`（`path_ud_wta*` 全融合，独立 WTA 启动数为 `0`）、`fmode == 2`（`path_ud_grp*` + `wta_slim*`，跳过 `wta_tile_coop`），绝无重复执行或双重计费。
