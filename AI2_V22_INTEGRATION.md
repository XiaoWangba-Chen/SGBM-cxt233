# AI 2 V2.2 实验 E：与 AI 1 联合版本接口准备及集成说明 (`AI2_V22_INTEGRATION.md`)

## 1. 分支隔离状态与修改边界核查

| 核查维度 | 状态确认 |
|---|---|
| **共同冻结基线** | `715c4d088d74fdf4f517bbaec4b44599c0e2bacb` (`experiment/rk3576-v2.0-baseline`) |
| **V2.1 继承提交链（完整保留）** | `2337b8f` → `7241606` → `401a513` → `de69e80` → `ca3ea7b` (`experiment/rk3576-v2.1-sgm-path`) |
| **本轮 AI 2 独立分支与工作树** | `experiment/rk3576-v2.2-sgm-fusion`（[sgbm-benchmark-v2.2-sgm-fusion](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.2-sgm-fusion)） |
| **AI 1 V2.2 对接分支（只读核对，零改动）** | `experiment/rk3576-v2.2-cost-memory`（`/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.2-cost-memory`，HEAD `b05b1bd`） |
| **其他工作树与板端状态** | `sgbm-benchmark-v2.0`、`v2.0-baseline`、`v2.1-cost-wta`、`v2.1-sgm-path` 均零修改；**全程未连接 RK3576** |
| **AI 2 修改的核心源码文件（仅 3 个）** | [sgm.cl](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.2-sgm-fusion/v1.5/source/sgm.cl)（仅 `WTA_KERNEL` 之前的 SGM 与融合区）、[opencl_sgm.hpp](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.2-sgm-fusion/v1.5/source/opencl_sgm.hpp)、[opencl_sgm.cpp](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.2-sgm-fusion/v1.5/source/opencl_sgm.cpp) |
| **零触碰共享文件** | `cost.cl`、`opencl_cost.*`、`custom_sgbm.*`、`stereo_depth_adapter.*`、`main.cpp`、`CMakeLists.txt` 及 `sgm.cl` 中的 `wta16/32`、`wta_tile16/32` 均**一字未改** |

---

## 2. 与 AI 1 V2.2 (`b05b1bd`) 六项核心接口逐一对齐契约

我们已只读核查 AI 1 的 V2.2 推荐组合（`AI1_BT_BLOCK_REGISTER_X=16`、`AI1_BLOCK_SLIDE_Y=4`、`AI1_WTA_COOP_LANES=4`），双方六项接口契约完全兼容：

### 2.1 BT / Block 融合后的 `cost_` 输出与 SGM 输入布局契约
- **AI 1 输出行为**：AI 1 的 `bt_box_h_register`（`AI1_BT_BLOCK_REGISTER_X=16`）直接输出至 `horizontal_`，随后由 `box_v_stream_slide`（`AI1_BLOCK_SLIDE_Y=4`）输出至公共 `cost_`。
- **公共 `cost_` 布局**：保持行主序 `[tileRows][N][D]`（`D` 连续，窄分支 `narrow=true` 以 `ushort` 位模式写入 `[0, 32767]` 非负代价，宽分支 `narrow=false` 写入 `int32`）。
- **AI 2 SGM 消费行为**：AI 2 淘汰了改变 `cost_` 布局的实验，所有 SGM 与融合 Kernel（`path_sub*`、`path_bidir_coal_h*`、`path_ud_wta*`、`path_ud_grp*`）均直接只读消费 `[tileRows][N][D]` 布局的 `cost_`（`short` / `int`），**无需任何格式转换或中间拷贝，100% 即插即用**。

### 2.2 WTA 共享语义与双路线并存机制
AI 1 的独立协作 WTA（`wta_tile_coop16/32`）与 AI 2 的 SGM+WTA 融合原型（`A1` / `A2` / `A3`）在源码与运行期正交共存：
- **源码级零冲突**：AI 1 的 `wta_top4_*` 与 `wta_tile_coop16/32` 追加在 `sgm.cl` 文件末尾 `wta_tile32` 之后；AI 2 的 `path_ud_wta*`、`path_ud_grp*`、`wta_slim*` 位于 `WTA_KERNEL` 宏之前，Git 合并零行重叠。
- **运行期互斥分派规则**：
  - 当 `SGBM_SGM_FUSE_WTA=0`（默认 `A0`）或自动回退（如 `D != 128`）时：`dir=2` 执行纯 SGM 写回 `sum_buffer`，随后进入独立 WTA 分支——若设置了 `AI1_WTA_COOP_LANES=4/8/16`，则调用 AI 1 的 `wta_tile_coop16/32`；否则调用原版 `wta_tile16/32`。
  - 当 `SGBM_SGM_FUSE_WTA=1`（`A1`）时：`path_ud_wta*` 直接写出与 AI 1 完全同构的 `out_`（含内联无效列填充）及诊断 `dbgWta_`，自动跳过独立 WTA 启动。
  - 当 `SGBM_SGM_FUSE_WTA=2`（`A2`）时：`path_ud_grp*` 写精简摘要至空闲 `bt_scratch_`，再由 `wta_slim16/32` 写出 `out_`，同样跳过原独立 WTA。
  - 当 `SGBM_SGM_FUSE_WTA=3`（`A3`）时：按硬件 `narrow` / `private_mem` / `local_mem` 动态择优路由至 `A1`、`A2` 或 AI 1 独立 WTA（`A0`）。

### 2.3 Workspace 缓冲区生命周期协同（含联合减容新收益！）
在流式每个 Tile 迭代中，各 Buffer 的精确时序与读写边界如下：
1. **`haloRing_` → `horizontal_`（Ring 开启时）**：Tile 入口先由 `copy_device` 将上一 Tile 保存的 `2r` 行复制到 `horizontal_[0..2r-1]`。
2. **`bt_scratch_` 生命周期与联合释放机会**：
   - 非融合 BT 模式下：`bt_` 写 `bt_scratch_` → `bh_` 读 `bt_scratch_` 写 `horizontal_` → 此后 `bt_scratch_` 在本 Tile 剩余阶段（`bv_`、SGM、WTA）完全空闲（AI 2 的 `A2` 安全复用该空闲时段存放 `32 B/px` 分组摘要，不破坏任何前序数据）。
   - **联合优化减容亮点**：AI 1 在 `AI1_V22_MEMORY_OPT.md` 中指出，单靠 `AI1_BT_BLOCK_REGISTER_X=16` 不能释放 `bt_scratch_`，是因为原版 `path16` 在水平方向向 `bt_scratch_` 写了无用的 `rolling`。而 **AI 2 的 `Mode 4` 与 `BIDIR_H` 已经彻底消除了水平方向的 `rolling` 写操作**！因此在联合分支中，当 `(registerFusionX > 1) && (bidir_h || (mode_h0 == 4 && mode_h1 == 4)) && (fuse_wta != 2)` 时，**可完全跳过分配 `bt_scratch_`，使 `T=32` 峰值 Buffer 再降 `3.03 MiB`（从 `22.21 MiB` 降至 `19.18 MiB`，Ring 模式下从 `22.88 MiB` 降至 `19.85 MiB`）**！
3. **`horizontal_` 与 `sum_buffer` 复用边界**：
   - `bv_`（或 `bvStreamSlide_`）消费 `horizontal_` 写出 `cost_`；Ring 模式下紧接 `copy_device` 将末尾 `2r` 行拷入 `haloRing_`；
   - 此后 `horizontal_` 变为空闲，窄分支 `SGM` 将其复用为 `sum_buffer`（写 `S_horiz`，再由 `U→D` 读入）；`A1` 融合核读完 `S_horiz` 后不再写回，下一 Tile 即可安全覆写 `horizontal_`。

### 2.4 环境变量命名空间划分（零命名冲突）

| 负责方 | 命名空间前缀 | 核心环境变量清单 |
|---|---|---|
| **公共基线** | `SGBM_CL_*` / `SGBM_STREAM_*` | `SGBM_CL_DEVICE`, `SGBM_STREAM_TILE`, `SGBM_STREAM_RING`, `SGBM_CL_WG`, `SGBM_CL_LAYOUT`, `SGBM_PROFILE`, `SGBM_Q4_DIR` |
| **AI 1 (BT/Block/独立WTA)** | **`AI1_*`** | `AI1_BT_BLOCK_REGISTER_X` (`16`), `AI1_BLOCK_SLIDE_Y` (`4`), `AI1_BLOCK_SLIDE_X`, `AI1_WTA_COOP_LANES` (`4/8/16`), `AI1_BT_VEC4`, `AI1_BLOCK_VEC4`, `AI1_WTA_TOP4` |
| **AI 2 (SGM/融合WTA/Host调度)** | **`SGBM_SGM_*` / `SGBM_FUSE_*`** | `SGBM_SGM_MODE` (`_H0/_H1/_V`), `SGBM_SGM_SUB_WG` (`_H0/_H1/_V`), `SGBM_SGM_WG` (`_H0/_H1/_V`), `SGBM_SGM_ROLLING_MIN`, `SGBM_SGM_BIDIR_H`, `SGBM_SGM_COALESCED_SUB8`, `SGBM_SGM_PREFETCH_C`, `SGBM_SGM_FUSE_WTA` (`0/1/2/3`), `SGBM_SGM_HOST_OPT`, `SGBM_FUSE_MIN_WGS_PER_CU`, `SGBM_TIMELINE_TRACE` |

双方环境变量前缀 `100%` 正交，无任何重名或隐式覆盖。

### 2.5 Host 调度与 Event Kind 合并注意事项

在独立集成测试分支合并双方 `opencl_sgm.cpp` 时，仅需对齐以下 3 处细节：
1. **Event `kind` 编号对齐**：AI 1 在 `ClMetrics` 中使用 `kind = 14` 统计 `metrics_.bt_block_fused_ms`（`bt_box_h_register`）；AI 2 已淘汰 `transpose_cost`，合入时应将 `kind = 14` 专供 AI 1 的 `bt_block_fused_ms`（若保留 `transpose_cost` 实验开关则改用 `kind = 15`），并在 `SGBM_TIMELINE_TRACE` 的 `kern_sum_ms` 集合中保留 `ev.second == 14`。
2. **`HOST_OPT=1` 静态参数外提适配 AI 1 新 Kernel**：
   - 当启用 `btHregister_`（15 个参数）时：参数 `0..8, 11, 12, 14` 在 Tile 循环外静态绑定，Tile 循环内仅按需更新 `arg 9 (rowOffset)`、`arg 10 (btRows)`、`arg 13 (carry_off)`；
   - 当启用 `bvStreamSlide_`（8 个参数）时：参数 `0..3, 5..7` 在循环外静态绑定，循环内仅在尾块 `tileRows != prev_tileRows` 时更新 `arg 4 (tileRows)`；
   - 当 `fmode == 0` 且启用 `wtaTileCoop16/32_`（13 个参数）时：循环外额外静态绑定 `arg 12 (coopLanes)`，启动线程数按 `groups * c.cl_work_group` 计算。
3. **队列统一使用 `active_q_`**：将 AI 1 新增的 `copy_device` 与新 Kernel 启动统一走 AI 2 的 `launch(...)`（自动使用 `active_q_` 并在 `Profile=0` 时走零 Event 快路径）。

---

## 3. 联合版本预期协同收益（基于 RTX 4060 实测分项推演与 RK3576 待测清单）

- **在本地 RTX 4060 (`T = 32`, `5+70` 实测分项叠加校核)**：
  - AI 1 单独将 `BT + Block` 从 `22.65 ms` 压降至 **`9.16 ms`**（净省 `13.49 ms`，少 `38` 次 Launch）；
  - AI 2 单独将 `SGM + WTA` 从 `94.64 ms` 压降至 **`15.35 ms` (`T=32`) / `9.99 ms` (`T=64`)**（净省 `79.29–84.65 ms`，少 `76` 次 Launch）；
  - 双方正交合入后，全流水线 GPU 计算总耗时将从 `117.36 ms` 降至 **`~24.5 ms` (`T=32`, `156` Launches) / `~19.2 ms` (`T=64`, `84` Launches)**，整帧端到端（含 `~14.1 ms` CPU Remap/Speckle/Post）预计达 **`~39–41 ms` (`T=32`) / `~34–35 ms` (`T=64`)**！
- **RK3576 板端恢复连接后的联合对比矩阵（持锁 `/tmp/rk3576-sgbm-benchmark.lock` 执行）**：
  1. `J0`：V2.0 基线复测（确认板端锁内基线）；
  2. `J1`：AI 1 (`BT_BLOCK_REGISTER_X=16 + SLIDE_Y=4 + WTA_COOP_LANES=4`) + AI 2 (`FUSE_WTA=0` 纯 SGM 最优候选 A/B/C) —— 检验 AI 1 独立协作 WTA 路线；
  3. `J2`：AI 1 (`BT_BLOCK_REGISTER_X=16 + SLIDE_Y=4`) + AI 2 (`FUSE_WTA=1` 全融合 `sub8` / `sub16` + 免分配 `bt_scratch_`) —— 检验消除 `428.65 MB/帧` `Sum` 往返与 `-3.03 MiB` 减容路线；
  4. `J3`：AI 1 (`BT_BLOCK_REGISTER_X=16 + SLIDE_Y=4`) + AI 2 (`FUSE_WTA=2` 单 Barrier 分组归约 + `wta_slim`) —— 检验单 Barrier 低寄存器压力路线。
