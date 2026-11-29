# SGBM GPU V2.3 面向 RK3576 Mali-G52 板端测试计划 (`V23_RK3576_TEST_PLAN.md`)

> [!IMPORTANT]
> **硬件隔离确认**：本轮（V2.3 联合集成阶段）严格遵守指令，**全程未连接 RK3576、未执行 SSH、未外推或虚构任何板端毫秒数**。历史 RK3576 V2.0 参考数据（`priority-gpu-preview.json`：`Processing Mean = 1931.524 ms`，`H2D = 0.238 ms`，双侧 `D2H = 0.628 ms`，`SGM+WTA = 1120.396 ms`，`BT+Block = 749.658 ms`，`CPU Speckle = 41.239 ms`）仅用于界定测试重点与验收基线。

---

## 1. RK3576 板端硬件特征与关键检验假设

RK3576 搭载 **ARM Mali-G52 GPU**（`3 Compute Units`，`preferred_work_group_size_multiple = 8`，128-bit SIMD ALU，`32 KiB` Global-backed Local Memory，与 Cortex-A72/A53 共享 LPDDR4X 统一内存控制器）及 **OpenCL C 1.2** 驱动：

1. **假设 H1（显式传输非瓶颈）**：V2.0 板端实测 `H2D + D2H` 合计不足 `0.9 ms`（占 `0.05%`），板测无需开展 `CL_MEM_ALLOC_HOST_PTR` 零拷贝微调，直接聚焦 GPU 内部 DRAM 流量与寄存器占用。
2. **假设 H2（`Ring=1` 在共享 LPDDR4X 上的正向收益）**：本机 Intel 统一内存实测表明 `Ring=1` 相较 `Ring=0` 节省 `37.1 ms` 端到端与 `38.8%` CPU 耗时；板端需验证 `Ring=1` vs `Ring=0` 是否同样在 Mali-G52 上取得净正收益（注意 V2.0 `priority-gpu-preview.json` 当时为 `ring: false`！）。
3. **假设 H3（`A1` 全融合 vs `A2` 单 Barrier 分组归约的寄存器拐点）**：
   - `J7/J8`（`FUSE_WTA=1` + `SUB_WG_V=8`）消除 `100%`（`428.65 MB/帧`）最终 `Sum` 写回且释放 `bt_scratch_`（省 `3.03 MiB`），但跨栅栏驻留 `4 × short8 = 64 B` 向量寄存器；
   - `J5`（`FUSE_WTA=2`）仅需 `1` 次 Barrier/像素与 `32 B` 向量状态（本机 Intel 统一内存 `5+70` 夺得全场最快 `345.37 ms` 与最低 CPU `147.02 ms`）；
   - `J_Sub16Safe`（`SUB_WG=16` + `FUSE_WTA=1`）跨栅栏同样仅持有 `32 B` 向量状态且可释放 `bt_scratch_`。
   - **板测核心悬念**：Mali-G52 `clGetKernelWorkGroupInfo` 的 `private_mem`（检验是否发生 Spill）及 `A1 (sub8)`、`A2 (grp8+slim)`、`A1 (sub16)` 三者在真实 Mali 寄存器分配器下的胜负关系。
4. **假设 H4（`BIDIR_H=1` 全局栅栏 vs 纯 `Mode 4` 水平聚合）**：
   - `BIDIR_H=1` 令水平并发翻倍但中点含 1 次 `CLK_GLOBAL_MEM_FENCE`；板测需与 `J_Sub8Mode4`（无全局 Fence，纯 8-lane 单 Mali Warp 局部归约）做同锁 A/B 对比。

---

## 2. 板端部署隔离与互斥锁规程

当后续阶段获准连接 RK3576 时，必须严格遵守以下隔离与串行规范：
- **独立板端目录**：部署至 `/home/hzhy/sgbm-benchmark/rk3576-v2.3-integrated/`，严禁覆盖 `/home/hzhy/sgbm-benchmark/rk3576-v2.0/` 或 V2.1/V2.2 历史目录。
- **板端全局互斥锁**：所有板端 GPU 正确性与性能命令必须包裹在 `flock -x /tmp/rk3576-sgbm-benchmark.lock` 内串行运行，并在锁内检查 `ps` 无其他竞争进程、记录板端 CPU/GPU 频率（`/sys/class/devfreq/*/cur_freq`）与 SoC 温度（`/sys/class/thermal/thermal_zone*/temp`）。
- **大核绑核一致**：与 V2.0 基线保持一致，统一使用 `taskset -c 4-7`（绑定 4 颗 Cortex-A72 大核，`THREADS = 4`）。

---

## 3. 分步执行清单（预计板端总耗时约 45–60 分钟）

### Step 1：板端编译与静态 Kernel 资源审计（~3 分钟）
1. 在板端配置独立构建目录 `build-rk3576-v23`：
   ```bash
   cmake -S v1.5/source -B build-rk3576-v23 -DCMAKE_BUILD_TYPE=Release \
     -DSGBM_V14_SHARE_WORKSPACE=ON -DSGBM_V14_REUSE_BT_SCRATCH=OFF \
     -DSGBM_V15_REUSE_GPU_FEATURES=ON -DSGBM_V15_REUSE_HORIZONTAL_S=ON \
     -DSGBM_V15_SHARE_CONTEXT=ON
   cmake --build build-rk3576-v23 -j4
   ```
2. 持锁运行 `v23_buffer_switch_test` 一次，捕获 Mali-G52 驱动输出的全部 51 个 Kernel `max_wg / local_mem / private_mem / preferred_multiple`：
   - **硬性门槛检查**：重点核查 `bt_box_h_register`、`box_v_stream_slide`、`path_bidir_coal_h16`、`path_ud_wta8_16`、`path_ud_wta16_16`、`path_ud_grp8_16` 的 `private_mem` 是否为 `0`（若某核出现显著 Spill，立即关注其备选核表现）。

### Step 2：板端分层正确性门禁（~8 分钟）
在 `flock -x /tmp/rk3576-sgbm-benchmark.lock` 下依次通过：
1. `ctest --test-dir build-rk3576-v23 --output-on-failure`（含 AArch64 `custom_neon_kernels` 测试！）；
2. `v23_buffer_switch_test data-hover35`（17 步 `bt_scratch_` 动态释放/回退与 `Profile=1↔0` 切换）；
3. `sgm_correctness`（44 组合成边界：测 `J7`、`J5`、`J_Sub8Mode4`、`J_Sub16Safe`）；
4. `custom_benchmark` + `SGBM_Q4_DIR` 对 `hover35` 全部 35 对双目比对 **140 个 Q4/LR/Depth 金标准文件**（要求 `mismatches = 0`）。

### Step 3：板端 `5+20` 快速筛选矩阵（~12 分钟）
在固定 `T=32, WG=16, Ring=1, Profile=1` 下快速筛选 8 组核心配置：
1. `RK-J0-Ring0`（复刻 V2.0 原始 `Ring=0` 基线，锚定同锁当日温度基线）与 `RK-J0-Ring1`；
2. `RK-J1`（仅 AI 1：`BT_REG16 + SLIDE_Y4 + COOP_WTA4`）；
3. `RK-J3`（AI 1 + AI 2 纯 SGM + `COOP_WTA4`, `FUSE_WTA=0`）；
4. `RK-J7`（主力候选：`BT_REG16 + SLIDE_Y4 + BIDIR_H(WG16/32) + A1(sub8) + OMIT_BT_SCRATCH=1`）；
5. `RK-J5`（低寄存器单栅栏候选：`BT_REG16 + SLIDE_Y4 + BIDIR_H + A2(grp8+slim)`）；
6. `RK-Sub8Mode4`（Mali 单 Warp 对齐无全局 Fence 候选：`MODE=4, SUB_WG=8, WG=16, COAL=2, A1, OMIT=1`）；
7. `RK-Sub16Safe`（`32B` 最低融合寄存器候选：`MODE=4, SUB_WG=16, WG=32, A1, OMIT=1`）。

### Step 4：板端 `5+70` 正式对照、Tile (`T16/T32/T64`) 与 OpenCV/NEON 对照（~25 分钟）
1. 对 Step 3 前 3 名胜出配置执行 `5+70`（`Profile=1` 与 `Profile=0` 生产快队列各一轮），以及 `T=16`、`T=32`、`T=64` 三档 Pareto 验证；
2. 在同一 `taskset -c 4-7` 下测量板端 `opencv`（`StereoSGBM 4T`）与自研 `neon`（串行及双线程 `parallel=1`）的 `5+70` 端到端延迟、CPU 核时与温度功耗；
3. 对最终冠军配置与 V2.0 基线执行交叉 `A/B/A/B` 复测，确认无热降频假象后方可申请切换产品默认配置。
