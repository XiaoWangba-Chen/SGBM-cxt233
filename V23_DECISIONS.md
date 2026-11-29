# SGBM GPU V2.3 工程决策与四档推荐配置 (`V23_DECISIONS.md`)

## 1. 优化项保留、冻结与淘汰决策表

依据 V2.3 全流水线实测证据，明确本阶段各技术路线的去留决策：

| 模块 / 方向 | 决策 | 核心实测依据 |
|---|:---:|---|
| **AI 1 `bt_box_h_register` (`X=16`)** | **保留（主力默认）** | RTX `BT+BoxH` 从 `12.16 ms` 降至 `4.65 ms`（`2.62×`），Intel 统一内存从 `340.04 ms` 降至 `125.83 ms`（`2.70×`），省 `38` 次 Launch，并为释放 `bt_scratch_` 创造前提 |
| **AI 1 `box_v_stream_slide` (`Y=4`)** | **保留（主力默认）** | 消除 45% 垂直窗口重复读，RTX 从 `9.39 ms` 降至 `4.65 ms`（`2.02×`），Intel 从 `147.37 ms` 降至 `102.56 ms`（`1.44×`），零额外显存 |
| **AI 2 `BIDIR_H=1` + `COALESCED_SUB8=1` + `PREFETCH_C=2` + `ROLLING_MIN=1`** | **保留（主力默认）** | RTX 水平 SGM 从 `86.07 ms` 降至 `12.30 ms` (`T32`) / `7.07 ms` (`T64`)（`7.0×–12.2×`），Intel 从 `419.06 ms` 降至 `76.49 ms`（`5.48×`），省 `38` 次 Launch |
| **AI 2 `FUSE_WTA=1` (`A1` 全融合)** | **保留（主力默认）** | 消除 `100%` (`428.65 MB/帧`) `Sum` 全局写回与 `38` 次 WTA Launch，解锁 `-3.03 MiB` `bt_scratch_` 释放，双平台综合表现最优 |
| **AI 2 `FUSE_WTA=2` (`A2` 分组归约 + `wta_slim`)** | **保留（低 CPU / 低寄存器双保险）** | 仅 1 次 Barrier/像素、`32 B` 向量状态，复用空闲 `bt_scratch_`；在 Intel 统一内存 `5+70` (`345.37 ms`) 与 `50+525` (`408.08 ms`, **CPU 仅 `172.89 ms`，`-60.5%`**) 上夺得全场最快与最低 CPU |
| **AI 1 `wta_tile_coop16/32` (`LANES=4`)** | **保留（`FUSE_WTA=0` 及非 `D128` 自动回退主力）** | 独立 WTA 提速 `2.65×`（RTX `3.83 → 1.44 ms`，Intel `203.7 → 73.5 ms`）；当 `D != 128` 或显式设置 `FUSE_WTA=0` 时自动接管 |
| **V2.3 消费驱动释放 `bt_scratch_` (`OMIT_BT_SCRATCH=1`)** | **保留（主力默认）** | `T=32` 真实削减 `3,174,912 B`（`3.028 MiB`）显存峰值（`T=16` 压至 `14.47 MiB`），10 类回退场景 100% 自动守护重分配 |
| **AI 2 `HOST_OPT=1` + 生产快队列 `queue_fast_`** | **保留（主力默认）** | `clSetKernelArg` 削减 `>93%`，`Profile=0` 削减 `99.3%` `cl_event`，入队耗时从 `2.51 ms` 压至 **`0.69 ms` (`T32`) / `0.43 ms` (`T64`)** |
| **`SGBM_STREAM_RING=1`** | **保留（默认开启）** | 仅 `+0.673 MiB` 即在统一内存上净省 `37.1 ms` 端到端与 `38.8%` CPU 耗时；独显持平 |
| **停止 / 淘汰项** | **严格冻结 / 停止扩展** | 停止 SGM Barrier 矩阵扩展、大规模 WG 扫描、CPU/GPU 显式上传下载微调（已证实 `< 0.3–0.9 ms`）、独立 `transpose_cost`（净负收益）、`B2` 单 WI 标量核（`1024 B` Spill）、`A2/A3` 低效 BT 融合原型（`bt_box_h_fused/local8`）与 `wta_top4`（`uniqueness` 不等价风险） |

---

## 2. 四档标准部署推荐配置（可直接复现）

所有配置均基于 `experiment-build/host-v23/custom_benchmark`（编译选项：`-DSGBM_V14_SHARE_WORKSPACE=ON -DSGBM_V14_REUSE_BT_SCRATCH=OFF -DSGBM_V15_REUSE_GPU_FEATURES=ON -DSGBM_V15_REUSE_HORIZONTAL_S=ON -DSGBM_V15_SHARE_CONTEXT=ON`），默认生产模式不设 `SGBM_PROFILE`（或设 `SGBM_PROFILE=0`）。

### 档位 1：推荐主力配置（`V23-Main` / `J8-T32-Ring1`）
- **适用场景**：标准通用部署，兼顾高帧率、低尾延迟、低内存（`< 20 MiB`）与低 CPU 占用。
- **实测指标**：RTX `40.57–41.51 ms`（`P95 = 41.98–43.24 ms`，`CPU = 44.12 ms`），Intel `348.13 ms`（`5+70`）/ `410.23 ms`（`50+525`），**显存峰值 `19.852 MiB`（`20,816,844 B`），`156` Launches/帧**。
  *(注：若在显存充裕 `>= 32 MiB` 的独显平台追求最高吞吐，仅将 `SGBM_STREAM_TILE` 改为 `64` 即得 `35.03 ms / 30.618 MiB / 84 Launches`。)*
```bash
SGBM_STREAM_TILE=32 SGBM_STREAM_RING=1 SGBM_CL_WG=16 SGBM_CL_LAYOUT=4 \
AI1_BT_BLOCK_REGISTER_X=16 AI1_BLOCK_SLIDE_Y=4 AI1_WTA_COOP_LANES=4 \
SGBM_SGM_BIDIR_H=1 SGBM_SGM_WG_H0=32 SGBM_SGM_MODE_V=4 SGBM_SGM_SUB_WG_V=8 SGBM_SGM_WG_V=16 \
SGBM_SGM_ROLLING_MIN=1 SGBM_SGM_COALESCED_SUB8=1 SGBM_SGM_PREFETCH_C=2 \
SGBM_SGM_FUSE_WTA=1 SGBM_SGM_HOST_OPT=1 SGBM_OMIT_BT_SCRATCH=1 SGBM_PROFILE=0
```

### 档位 2：超低内存配置（`V23-LowMem` / `J8-T16-Ring1` 与 `J8-T32-Ring0`）
- **适用场景**：嵌入式统一内存吃紧场景（两级可选）：
  - **2A 极限低内存 (`T=16, Ring=1`)**：**显存峰值仅 `14.470 MiB`（`15,172,556 B`，较 V2.0 省 `8.41 MiB` = `-36.8%`！）**，RTX `54.04 ms`，Intel `455.43 ms`（且附带全场最低级 CPU 耗时 **`128.98 ms`**）。
  - **2B 次低内存零速度损失 (`T=32, Ring=0`)**：在主力配置上改 `SGBM_STREAM_RING=0`，显存再降 `0.673 MiB` 至 **`19.180 MiB`（`20,111,308 B`）**，RTX 耗时 **`41.54 ms`**（零性能损失）。
```bash
# 2A: 14.470 MiB 极限低内存档
SGBM_STREAM_TILE=16 SGBM_STREAM_RING=1 SGBM_CL_WG=16 SGBM_CL_LAYOUT=4 \
AI1_BT_BLOCK_REGISTER_X=16 AI1_BLOCK_SLIDE_Y=4 AI1_WTA_COOP_LANES=4 \
SGBM_SGM_BIDIR_H=1 SGBM_SGM_WG_H0=32 SGBM_SGM_MODE_V=4 SGBM_SGM_SUB_WG_V=8 SGBM_SGM_WG_V=16 \
SGBM_SGM_ROLLING_MIN=1 SGBM_SGM_COALESCED_SUB8=1 SGBM_SGM_PREFETCH_C=2 \
SGBM_SGM_FUSE_WTA=1 SGBM_SGM_HOST_OPT=1 SGBM_OMIT_BT_SCRATCH=1 SGBM_PROFILE=0
```

### 档位 3：低 CPU 占用 / 低寄存器压力配置（`V23-LowCPU` / `J5-T32-Ring1`）
- **适用场景**：CPU 大核算力高度紧张的统一内存 SoC，或编译器对 `A1` 全融合核发生寄存器溢出时。
- **实测指标**：Intel 统一内存 `5+70` **`345.37 ms`（`CPU = 147.02 ms`）**、`50+525` **`408.08 ms`（`CPU = 172.89 ms`，较 V2.0 降 `-60.5%`，较 `J7` 再降 `-15.2%` CPU！）**，RTX `41.48 ms`；显存 `22.880 MiB`（自动保留并复用 `bt_scratch_`），`194` Launches。*(若需更低 CPU 核时可进一步切 `T=16`，Intel CPU 降至 `128.17 ms`。)*
```bash
SGBM_STREAM_TILE=32 SGBM_STREAM_RING=1 SGBM_CL_WG=16 SGBM_CL_LAYOUT=4 \
AI1_BT_BLOCK_REGISTER_X=16 AI1_BLOCK_SLIDE_Y=4 AI1_WTA_COOP_LANES=4 \
SGBM_SGM_BIDIR_H=1 SGBM_SGM_WG_H0=32 SGBM_SGM_MODE_V=4 SGBM_SGM_SUB_WG_V=8 SGBM_SGM_WG_V=16 \
SGBM_SGM_ROLLING_MIN=1 SGBM_SGM_COALESCED_SUB8=1 SGBM_SGM_PREFETCH_C=2 \
SGBM_SGM_FUSE_WTA=2 SGBM_SGM_HOST_OPT=1 SGBM_OMIT_BT_SCRATCH=0 SGBM_PROFILE=0
```

### 档位 4：保守回退配置（`V23-SafeFallback`）
- **适用场景**：当目标 GPU 驱动对 `BIDIR_H` 跨全局内存栅栏（`CLK_GLOBAL_MEM_FENCE`）或 `SUB_WG=8` `64B` 状态敏感时的两级安全退守：
  - **4A 无全局 Fence 8-lane 单 Warp 保守档 (`J_Sub8Mode4`)**：禁用 `BIDIR_H`，全方向采用纯局部内存同步 `Mode 4` + `SUB_WG=8, WG=16`（100% 对齐 Mali 8-wide Warp），显存仍为 **`19.852 MiB`**，Intel `381.58 ms`（`CPU = 161.86 ms`），RTX `57.30 ms`。
  - **4B 最低寄存器 `32B` 保守档 (`J_Sub16Safe`)**：采用 `Mode 4` + `SUB_WG=16, WG=32`（每线程仅 `2 × short8 = 32 B` 向量寄存器 + `2.56 KiB` Local Memory），显存 **`19.852 MiB`**，RTX `53.36 ms`，Intel `418.20 ms`。
  - **4C 产品终极基线回退**：产品默认配置 `StereoDepthBackend::OpenCvSgbm` 始终原样保留，零风险一键回退。
```bash
# 4A: 无全局 Fence、单 8-wide Warp 保守回退档 (19.852 MiB)
SGBM_STREAM_TILE=32 SGBM_STREAM_RING=1 SGBM_CL_WG=16 SGBM_CL_LAYOUT=4 \
AI1_BT_BLOCK_REGISTER_X=16 AI1_BLOCK_SLIDE_Y=4 AI1_WTA_COOP_LANES=4 \
SGBM_SGM_MODE=4 SGBM_SGM_SUB_WG=8 SGBM_SGM_WG=16 SGBM_SGM_ROLLING_MIN=1 \
SGBM_SGM_COALESCED_SUB8=2 SGBM_SGM_PREFETCH_C=2 \
SGBM_SGM_FUSE_WTA=1 SGBM_SGM_HOST_OPT=1 SGBM_OMIT_BT_SCRATCH=1 SGBM_PROFILE=0
```
