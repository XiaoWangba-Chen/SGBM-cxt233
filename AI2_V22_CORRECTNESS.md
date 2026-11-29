# AI 2 V2.2 正确性全量验证报告 (`AI2_V22_CORRECTNESS.md`)

## 1. 验证准则与加锁隔离执行环境

所有 V2.2 新增与继承的优化候选（`A0`、`A1` 局部全融合含内联边界填充、`A2` 单 Barrier 分组归约 + `wta_slim`、`A3` 资源感知混合调度、`COALESCED_SUB8=1/2`、`PREFETCH_C=1/2`、`BIDIR_H=1`、`ROLLING_MIN=1`、`HOST_OPT=1` 静态参数缓存与无 Event 生产队列 `queue_fast_`）均遵循**零数学近似准则（逐像素、逐中间元素、逐浮点比特 `0 mismatch`）**。

- **双平台独立交叉编译与硬件验证**：
  1. **NVIDIA GeForce RTX 4060 Laptop GPU**（OpenCL 3.0 CUDA `570.211.01`，`-cl-std=CL1.2`，独立显存架构）
  2. **Intel(R) UHD Graphics**（OpenCL 3.0 NEO `25.18.33578`，`-cl-std=CL1.2`，统一内存架构）
- **全程互斥锁保护**：验证脚本 [verify_v22_correctness.py](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.2-sgm-fusion/v2.2-sgm-tools/verify_v22_correctness.py) 通过 [v22_common.py](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.2-sgm-fusion/v2.2-sgm-tools/v22_common.py) 对每一次 GPU 验证进程加独占锁 `flock -x /tmp/sgbm-local-benchmark.lock`，并校验 `foreign_gpu_procs == []`。
- **完整结果存档**：`experiment-build/v2.2-results/correctness/v22_correctness_summary.json`。

---

## 2. 五层正确性验证汇总总表

| 验证层级 | 验证工具与比对基准 | 覆盖配置矩阵 | 总验证规模 | 实测结果 |
|---|---|---|---:|---|
| **1. CPU 参考等价回归** | `ctest` (`custom_sgbm_test`) | Scalar / AVX2 / Reference 全算子 | 全套单元测试 | **`PASS (0 mismatch)`** |
| **2. 基础 OpenCL 算子门禁** | `feature_correctness`, `wta_correctness`, `opencl_correctness` | RTX 4060 + Intel UHD 双平台 | 18,180 组手工构造 WTA 边界/并列用例 + `hover35` BT/Block 校验 | **`6 / 6 PASS (0 mismatch)`** |
| **3. 44 组合成压力与极端边界矩阵** | `sgm_correctness`（逐元素比对 `Block C`、`Lr[0..2]`、`minima[0..2]`、`Sum S`、`raw WTA`、`unique`、`speckle Q4`） | 双平台 × 14 组配置（覆盖 `A0, A1, A2, A3`、`Cand A/B/C`、`HostOpt 0/1`、`Prefetch 2`、`Hybrid StepDown`）× 3 种分块模式（`nonstream`, `streamT3`, `streamT5`） | `84 轮 × 44 用例` = **`3,696 case-runs`** | **`3,696 / 3,696 PASS (0 mismatch)`** |
| **4. 真实序列 `hover35` 端到端金标准比对** | `custom_benchmark` 开启 `SGBM_Q4_DIR` 对照 CPU AVX2 金标准（逐字节比对双侧 Q4 PNG + LR 决策图 + float32 三维点云 `.bin`） | 双平台 × 12 组核心候选（`A0`, `A1-Sub8 T32/T64`, `A1-Sub16 T32/T64`, `A1-Bidir T32/T64`, `A2-GrpSlim8/16 T32`, `A3-Hybrid T32/T64`） | `24 轮 × 35 对` = **`840 对双目帧`**（`3,360` 份输出文件逐字节比对） | **`840 / 840 PASS (0 mismatch)`** |
| **5. 真实序列 `hover35` 全量中间体逐元素校验** | `sgm_correctness data-hover35`（流式 `T=32`，开启 `debug` 同步回读并校验 `C, Lr, minima, S` 与融合输出的 `raw WTA, Q4`） | RTX (`A1`, `A2`, `A3`) + Intel UHD (`A1`, `A2`) 共 5 轮完整 35 对双侧 | `5 × 37,602,388,629` = **`188,011,943,145`（1,880.1 亿个元素）** | **`5 / 5 PASS (0 mismatch)`** |

---

## 3. 实验 A 九项融合语义的专项边界覆盖说明

1. **`argmin` 并列最小索引（Tie-breaking）与极端代价位宽**：
   - 44 组合成用例包含全零图、全常数图、脉冲图、棋盘格图，大量像素在多个视差 `d` 上具有完全相等的最小聚合代价 $S_{\text{tot}}(d)$；无符号打包键 `(uint(cost) << 8) | uint(d)` 在全部 `int16` 窄分支（`P2=800` 及临界点 `P2=6197`）与 `int32` 宽分支（临界点 `P2=6198`、`P2=40000`、极大值 `P2=100000`）上与 CPU 参考实现 100% 一致。
2. **`uniqueness` 次小值与 `best ± 1` 跨线程边界排除**：
   - 当 `best` 落在子工作组线程分界处（如 `d = 7, 8, 15, 16, ..., 119, 120`）以及视差域端点（`best = 0` 或 `best = 127`）时，`A1` 的寄存器向量掩码 + `sub_ab` 局部提取与 `A2` 的跨通道分组归约 + `wta_slim16/32` 均精确排除了 `{best-1, best, best+1}` 并提取了正确的相邻视差 $S_{\text{tot}}[\text{best}\pm 1]$。
3. **极窄奇偶有效列宽与内联无效边界填充**：
   - 合成测试覆盖 `cols ∈ {129, 130, 171}` × `minD ∈ {0, -128}`（对应有效列宽 `N = 1, 2, 3, 43, 44`，此时 `W - N > N` 自动触发 `fill_wta_borders` 保底分支）以及 `hover35` `816×608`（左 `x0=127, N=689`，右 `x0=0, N=688`，此时 `W - N <= N` 激活 `flags & 8` 内联无效边界写出分支），两类分支均零误差通过。
4. **`A3` 资源感知混合路由全路径覆盖**：
   - 在 `A3-CandA/B-HybridDefault`（`MIN_WGS=6`）中，`D=128` 窄整型自动路由至 `A1`（`path_ud_wta8_16` / `path_ud_wta16_16`），`D=128` 宽整型（`P2=40000`）自动降级路由至 `A2`（`path_ud_grp8_32` + `wta_slim32`），非 `128` 视差（`D=2, 7, 16, 256`）自动回退至 `A0`；
   - 在 `A3-CandC-HybridStepDown`（设 `SGBM_FUSE_MIN_WGS_PER_CU=32` 模拟严苛局部内存受限设备）中，窄整型也被强制触发 `A1 → A2` 降级路径，同样 44/44 零误差通过。
5. **跨 Tile 流式状态与无 Event 队列一致性**：
   - 在 `T = 3`（小于窗口 `K = 5`）、`T = 5`（非整除尾块 `H = 9`）、`T = 16 / 32 / 64`（真实 `H = 608`，其中 `T = 64` 含 `9×64 + 32` 变高尾块，专门检验 `HOST_OPT=1` 动态参数增量更新缓存 `rows_h != prev_rows`）及 `Profile = 0`（`queue_fast_` 零中间 Event 模式）下，全部输出与 AVX2 金标准逐字节相等。

---

## 4. 编译后全部 Kernel 硬件资源核查表

通过 `clGetKernelWorkGroupInfo` 实测提取，所有保留的 SGM 与融合 Kernel 在双平台上 **`private_mem` 均为 `0 Bytes`（零寄存器栈溢出）**：

| Kernel 名称 | 归属方案 | RTX `local_mem` (B) | Intel `local_mem` (B) | 双平台 `private_mem` (B) | RTX / Intel `pref_multiple` |
|---|---|---:|---:|---:|---|
| `path16` | V2.0 `B1` 基线 | `3,076` | `3,072` | `0` | `32 / 64` |
| `path_sub8_16` | V2.1 候选 A | `1,538` | `1,536` | `0` | `32 / 32` |
| `path_sub16_16` | V2.1 候选 B | `1,538` | `1,536` | `0` | `32 / 32` |
| `path_sub8_coal16` | V2.2 分条合并子组 8 | `2,562` | `2,560` | `0` | `32 / 16` |
| `path_bidir_coal_h16` | V2.2 双向水平合并 | `2,306` | `2,304` | `0` | `32 / 16` |
| `path_ud_wta8_16` | **V2.2 `A1` 全融合 (`sub8`)** | **`3,716`** | **`3,712`** | **`0`** | `32 / 16` |
| `path_ud_wta16_16` | **V2.2 `A1` 全融合 (`sub16`)** | **`2,628`** | **`2,624`** | **`0`** | `32 / 16` |
| `path_ud_wta8_32` | V2.2 `A1` 宽整型 (`int32`) | `5,188` | `5,184` | `0` | `32 / 16` |
| `path_ud_grp8_16` | **V2.2 `A2` 分组归约 (`sub8`)** | **`3,588`** | **`3,584`** | **`0`** | `32 / 16` |
| `path_ud_grp16_16` | **V2.2 `A2` 分组归约 (`sub16`)** | **`2,564`** | **`2,560`** | **`0`** | `32 / 16` |
| `path_ud_grp8_32` | V2.2 `A2` 宽整型 (`int32`) | `5,124` | `5,120` | `0` | `32 / 16` |
| `wta_slim16` / `wta_slim32` | **V2.2 `A2` 精简 WTA 阶段** | **`1`** | **`0`** | **`0`** | **`32 / 64`** |
