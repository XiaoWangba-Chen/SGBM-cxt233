# AI 2 SGM 路径优化正确性验证报告（`AI2_CORRECTNESS.md`）

## 1. 验证原则与覆盖范围

所有优化候选严格保持原始三路径 SGM 数学定义（`P1/P2`、边界 `d=0` 与 `d=D-1` 截断规则、`int16`/`int32` 分支守卫、累计方向 `0→1→2`、流式跨 Tile 垂直 `rolling` 完整状态、Block `C` 输入布局、累计 `S` 输出布局、WTA/Speckle/LR/depth 全链路语义），容差为 **0（逐位/逐整数完全一致）**。

验证在两套完全独立的 OpenCL 1.2 编译器与硬件架构上交叉执行：
- **Intel(R) UHD Graphics**（OpenCL 3.0 NEO `25.18.33578`，OpenCL C 1.2，统一内存架构）
- **NVIDIA GeForce RTX 4060 Laptop GPU**（OpenCL 3.0 CUDA `570.211.01`，OpenCL C 1.2，独立显存架构）

原始校验日志保存于 `experiment-build/local-results-v2.1/corr-*.stdout` 与 `local-verification-and-profile.json`。

---

## 2. 八项必检维度验证矩阵

| 验证项目 | 测试工具与验证方法 | 覆盖工况 | 检查规模 | 结果 |
|---|---|---|---:|---|
| 1. CPU 参考等价回归 | `ctest` (`custom_sgbm_test`) | Scalar / AVX2 / Reference 全分支 | 全部单测套件 | **PASS (0 mismatch)** |
| 2. 三路径 `Lr` 逐元素验证 | `sgm_correctness` (`debugL` 逐元素比对 `expected.directions[0..2]`) | 44 合成用例 × 24 组模式/设备 + 3 组完整 `hover35` 双侧 | 合成 1,056 组 + 实拍双侧 210 幅方向体 | **PASS (0 mismatch)** |
| 3. 路径最小值 `minima` 验证 | `sgm_correctness` (`debugMin` 对照每像素 `min_d Lr[d]`) | `Mode 0, 1, 2, 3, 4`、`rolling_min=0/1`、`bidir_h=0/1` | 全像素 × 3 方向 | **PASS (0 mismatch)** |
| 4. 累计 `S` 逐元素验证 | `sgm_correctness` (`sum_buffer` 对照 CPU `expected.sum`) | 含 `SGBM_V15_REUSE_HORIZONTAL_S=ON` 窄分支复用及 `int32` 宽分支 | 全部候选体逐元素 | **PASS (0 mismatch)** |
| 5. 跨 Tile 垂直状态验证 | `SGBM_CORRECTNESS_STREAMING=1` (`T = 1, 3, 5, 32`) + 非流式 `cl_sgm_tile = 0, 5` | 覆盖 `T < K` (`T=1, 3` vs `K=5`)、非整除尾块（`H=9, T=5`；`H=608, T=32` 共 19 块）、`rolling_min=1` | 全部跨块边界逐元素 | **PASS (0 mismatch)** |
| 6. 左右匹配交替与特征复用 | `hover35` 双侧交替（左 `minD=0, N=689` 奇数；右 `minD=-128, N=688` 偶数） | `SGBM_V14_SHARE_WORKSPACE=ON`, `SGBM_V15_REUSE_GPU_FEATURES=ON` | 35 对 × 双侧 = 70 次匹配/轮 | **PASS (0 mismatch)** |
| 7. `int16` 与 `int32` 双分支验证 | 扩展 `sgm_correctness.cpp` 新增 `D=128` 窄分支 (`P1=200, P2=800`) 与宽分支 (`P1=1800, P2=40000`) + `D=256` 宽分支 (`P2=7200`) + 极大代价 (`P2=100000`) | 覆盖 `N = 1, 2, 3, 25, 28, 43, 44, 300, 688, 689`，确保 `path_sub*_{16,32}`、`path_wi_vec{16,32}`、`path_bidir_h{16,32}` 双位宽全覆盖 | 44 合成用例 × 24 轮 = **1,056 case-runs** | **PASS (0 mismatch)** |
| 8. 最终双侧 Q4 + Speckle/LR/float32 Depth 端到端验证 | `custom_benchmark` 启用 `SGBM_Q4_DIR` 对照 CPU AVX2 生成的 35 对黄金真值（70 张 Q4 PNG + 35 张 LR 决策图 + 35 个 float32 三维点云 `.bin`） | 双设备 × 6 种代表模式（`Mode 1`, `B2`, `B3`, `Mode 4 sub8+rmin`, `bidir_h+sub8+rmin`, 异构 `H=sub8/V=wi_vec`）= 12 轮完整 35 对 | 12 × 140 文件逐像素/逐字节 `memcmp` | **PASS (0 mismatch)** |

---

## 3. 重点验证明细记录

### 3.1 扩展后的 44 项合成与边界压力用例（双设备 × 12 配置全通过）
在原有 32 项合成用例（全零/全常值/棋盘格/单列脉冲/`cap=1`/奇数 `D=7, K=3`/极小 `D=2, P1=P2=0`/`int16` 守卫临界点 `P2=6197` vs `int32` 临界点 `P2=6198`/`D=256, K=15`）基础上，`v1.5/source/sgm_correctness.cpp` 新增 12 项专门针对 **`D = 128` 专用向量 Kernel** 的正反例：
- `cols ∈ {129, 130, 171}` × `minD ∈ {0, -128}` → 覆盖合法宽度 **`N = 1`（最小奇数，专门检验 `path_bidir_h` 单像素中点会合）**、**`N = 2`（最小偶数，检验 `path_bidir_h` 零中点栅栏切换）**、**`N = 3`**、**`N = 43`（奇数多子组越界填充）**、**`N = 44`（偶数）**。
- 每个几何组合同时测试 `wide = false`（`P1=200, P2=800` → `int16` 窄分支）与 `wide = true`（`P1=1800, P2=40000` → `int32` 宽分支）。
- 在 Intel UHD 与 RTX 4060 上分别对以下 12 种配置执行全部 44 项检查，全部输出 `PASS synthetic cases=44`（`mismatches=0`）：
  - `m0-base-stream5`、`m1-red-wg8-stream3`、`m1-red-wg32-full`、`m2-b2-scalar-stream5`、`m3-b3-vec-stream1`、`m3-b3-vec-full`、`m4-sub4-wg16-rmin-stream3`、`m4-sub8-wg16-rmin-stream5`、`m4-sub16-wg32-rmin-stream5`、`m4-sub32-wg32-rmin-stream5`、`bidir-wg32-vsub8-stream3`、`bidir-wg16-full`。

### 3.2 完整 35 对真实飞行序列 `hover35` 全量中间体逐元素校验
在 `T = 32` 流式模式下，对全部 35 对 816×608 双目图像（左右共 70 次完整立体匹配）逐元素回读并比对 `Block C`、三方向 `Lr`、三方向 `minima`、累计 `S`、原始 `WTA`、唯一性/亚像素及 Speckle 后 `Q4`：
1. `RTX` + `Mode 4 (SUB_WG=8, WG=16, ROLLING_MIN=1)`：`PASS hover35 both sides exact_elements=37602388629`（0 误差）
2. `RTX` + `BIDIR_H=1 (WG_H0=32) + V=Mode 4 (SUB_WG=8, WG=16, ROLLING_MIN=1)`：`PASS hover35 both sides exact_elements=37602388629`（0 误差）
3. `Intel UHD` + `Mode 4 (SUB_WG=8, WG=16, ROLLING_MIN=1)`：`PASS hover35 both sides exact_elements=37602388629`（0 误差）

三轮累计完成 **112,807,165,887 次（1,128 亿次）** 精确整数中间量与输出校验，零差异。

### 3.3 RK3576 板端正确性门禁配置
在 `v2.1-sgm-tools/rk3576_sgm_suite.py` 中已固化两级强制门禁（在板端互斥锁保护下自动执行）：
1. **短测前小规模门禁**：编译完成后首先运行 `ctest`（含 ARM64 `custom_sgbm_neon_test` 7,650 项用例）及 5 组 `sgm_correctness`（44 项合成用例，`T=5`），任一失败立即中止。
2. **正式复测前全量门禁**：对最优候选运行 35 对 `hover35` `SGBM_Q4_DIR`（Q4 + LR + float32 三维点云二进制逐字节比对）及完整 `sgm_correctness data-hover35` 中间体逐元素验证。
