# SGBM GPU V2.3 联合正确性与边界回退验证报告 (`V23_CORRECTNESS.md`)

## 1. 验证策略与总体结论

所有 GPU 正确性验证均在独占文件锁 `flock -x /tmp/sgbm-local-benchmark.lock` 下串行执行，由自动化套件 [verify_v23_correctness.py](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/v2.3-tools/verify_v23_correctness.py) 统一驱动，完整原始日志与结构化汇总保存在 `experiment-build/v2.3-results/correctness/correctness_v23.json`。

- **总计执行验证套件数**：**52 大项全部 PASS（`rc = 0`，`mismatches = 0`，`foreign_gpu_procs = []`）**。
- **覆盖硬件平台**：NVIDIA GeForce RTX 4060 Laptop GPU（独立显存，OpenCL C 1.2）与 Intel(R) UHD Graphics（统一内存，OpenCL C 1.2）。

---

## 2. 分项验证通过矩阵

| 验证层级 | 测试程序与规模 | 覆盖关键边界与开关 | RTX 4060 结果 | Intel UHD 结果 |
|---|---|---|---|---|
| **1. CTest 基准等价性** | `ctest` (`custom_sgbm_test`：`host-v23` 与 `host-cpu-opt`) | CPU `Reference` vs `Scalar` vs `AVX2` vs Stage-4 `AVX2` 全路径等价 | **PASS** (CPU) | **PASS** (CPU) |
| **2. 独立算子单测** | `feature_correctness` / `wta_correctness` / `opencl_correctness --synthetic-only` | 正反向 6 通道梯度特征、187 处平局最小索引、正负亚像素、唯一性拒绝、`bt_vec4`/`box_h_vec4` 20 组合成体积 | **3/3 PASS** (`0` 误差) | **3/3 PASS** (`0` 误差) |
| **3. 连续多帧复用与动态配置切换** | [v23_buffer_switch_test](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/v1.5/source/v23_buffer_switch_test.cpp)（单一持久化 `OpenClSgm` 实例连续 **17 步**跨帧切换，真图 `hover35`） | 左右特征驻留复用、`OMIT_BT_SCRATCH=1` 下跳过/重分配 `bt_scratch_`、`Profile=1↔0` 快慢队列热切换、`FUSE_WTA=1→2→0→3`、水平 `Mode 4` + `Debug` 回读、关闭 `BT_REG16`、`A3` 在 `int32` (`P2=40000`) 与局部内存受限下自动回退 `A2`、非 `D128` (`D=64`) 从 `BIDIR_H` 回退 `Mode 0`、非 `K5` (`K=3`) 回退、`Ring=1↔0`、`T=16/32/64` 动态变容 | **17/17 PASS** (`mismatches=0`) | **17/17 PASS** (`mismatches=0`) |
| **4. 44 组合成极端边界矩阵** | `sgm_correctness`（`12` 套联合配置 × 双平台 × `44` 组 = **`1,056` 组**，含全部中间体 `C`, `Lr[0..2]`, `minima`, `S`, `raw WTA`, `unique`, `Q4`） | `D ∈ {2, 7, 16, 128, 256}`、`K ∈ {3, 5, 15}`、`D128` 窄整型 `int16` (`P2=800`) 与宽整型 `int32` (`P2=40000`)、正负 `minD ∈ {0, -16, 3, -128, -256}`、奇偶与极窄有效宽 `N ∈ {1, 2, 43, 44}`、极小分块 `T=3` 强制多块与不整除尾块（`H=5, 9, 13`）、`Ring=1/0`、`HOST_OPT=1/0`、`Profile=1/0`、`J1/J3/J4/J5/J6/J7/J8/Sub16/Sub8Mode4` 及 `A3` 强制回退 | **`12 × 44 = 528` 组全 PASS** | **`12 × 44 = 528` 组全 PASS** |
| **5. `hover35` 140 文件全链路输出比对** | `custom_benchmark` + `SGBM_Q4_DIR`（每套配置比对 `70` 张左右 Q4 视差 PNG + `35` 张 LR 决策图 PNG + `35` 份浮点三维点云 `.bin` = **`140` 个文件**） | 与 CPU `Scalar` 黄金输出逐字节/逐像素完全一致，且与历史 `AI1_V22/depth-golden` 交叉比对 **`0` 字节差异**；RTX 覆盖 `12` 套（`J1, J3, J4, J5, J6, J7-Ring1, J7-Ring0, J8-Prod, J7-T16, J7-T64, Sub16Safe, Sub8Mode4`），Intel 覆盖 `5` 套（`J3, J5, J7-Ring1, J8-Prod, Sub8Mode4`） | **`12 × 140 = 1,680` 文件 0 误差** | **`5 × 140 = 700` 文件 0 误差** |
| **6. `hover35` 全量中间张量逐元素验证** | `sgm_correctness data-hover35`（35 对真实双目 × 左右双侧 = 70 次调用） | 开启完整联合主力优化 **`J7`**（`BT_BLOCK_REGISTER_X=16, BLOCK_SLIDE_Y=4, WTA_COOP_LANES=4, BIDIR_H=1, WG_H0=32, MODE_V=4, SUB_WG_V=8, WG_V=16, ROLLING_MIN=1, COALESCED_SUB8=1, PREFETCH_C=2, FUSE_WTA=1, HOST_OPT=1, OMIT_BT_SCRATCH=1, T=32, Ring=1`）逐项核对 `Block C`、`Lr[0..2]`、`minima[0..2]`、`Sum S`、`WTA`、`Q4` | **`PASS exact_elements = 37,602,388,629`（376.02 亿元素零误差）** | *(合成全覆盖 + 700 文件实景零误差)* |

---

## 3. 重点高风险项专项核查结论

1. **取消 `bt_scratch_` 分配后的空 Buffer 绑定与隐式依赖检查**：
   - 在 `J7`（`OMIT_BT_SCRATCH=1`）下，`bt_scratch_ == nullptr`。经 `v23_buffer_switch_test` 第 1–17 步与 `sgm_correctness` 44 组边界实测确认：
     - 当启用水平 `Mode 4`（`BIDIR_H=0`）时，Host 自动将未使用的 `rolling` 槽位绑定至非空 `rolling_`（且 `carry=0, save_rolling=0` 保证内核零读写），在 RTX 与 Intel 双驱动下均无空句柄报错或跨 Tile 垂直状态污染；
     - 当切换至 `FUSE_WTA=2`（`A2`）、`A3` 自动回退至 `A2`（如 `int32` `P2=40000` 或调高 `SGBM_FUSE_MIN_WGS_PER_CU=32`）、关闭 `BT_BLOCK_REGISTER_X`、遇到 `K != 5`（如 `K=3, 15`）或遇到 `D != 128` 导致 `BIDIR_H` 回退至 `Mode 0` 时，分配前消费分析均 **100% 自动恢复分配 `bt_scratch_`**（`bts = 1`），无一例遗漏。
2. **Debug 中间回读与 `FUSE_WTA=1/2/3` 兼容性**：
   - `path_ud_wta*`（`A1`）与 `path_ud_grp*`（`A2`）在 `debug == 0` 时完全跳过最终 `Sum` 全局写回，但在 `debug != 0` 时按原布局完整写出 `Sum`、`dbgL_` 与 `dbgMin_`，与 `OMIT_BT_SCRATCH=1` 组合在 `376.02` 亿元素校验中零误差。
3. **生产快队列（`HOST_OPT=1, Profile=0`）与 `Profile=1` 一致性**：
   - `J8` 在切换至无 Event 的 `queue_fast_` 后，在 44 组合成边界与 `hover35` 140 个输出文件比对中与 `Profile=1` 及 CPU `Scalar` 金标准 **100% 逐位一致**。
