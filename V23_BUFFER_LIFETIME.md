# SGBM GPU V2.3 Buffer 生命周期与 `bt_scratch_` 联合减容报告 (`V23_BUFFER_LIFETIME.md`)

## 1. 流式流水线 (`gpu_stream`) 全 Buffer 精确账本

对于 `hover35`（`W=816, H=608, D=128, K=5, r=2, capN=689`，窄整型 `narrow=true, sz=2`；左图 `N=689`，右图 `N=688`），`OpenClSgm::run_with_gpu_features` 在生产模式（`debug=nullptr, diag=nullptr`）下分配的每一个 `cl_mem` 对象字节数如下：

| Buffer 名称 | 容量公式（`narrow=true`） | `T=16, Ring=1` (B) | `T=32, Ring=0` (B) | **`T=32, Ring=1` (B)** | `T=64, Ring=1` (B) | 生产者 → 消费者与复用时序 |
|---|---|---:|---:|---:|---:|---|
| `a_`, `b_` | `2 × (W × H)` | `992,256` | `992,256` | `992,256` | `992,256` | 首侧 H2D 上传原图 → `feature_center`；右图调用直接跳过上传 |
| `feature_a_`, `feature_b_` | `2 × (6 × W × H)` | `5,953,536` | `5,953,536` | `5,953,536` | `5,953,536` | `feature_center/bounds` 写 → 左右两侧全部 Tile 只读复用（跨侧零重算） |
| **`bt_scratch_`** *(条件分配)* | `(T + 2r) × capN × D × 1` | **`0`** *(原 `1,763,840`)* | **`0`** *(原 `3,174,912`)* | **`0`** *(原 `3,174,912`)* | **`0`** *(原 `5,997,056`)* | **V2.3 联合释放：当 `BT+BoxH` 融合且水平无 `Mode 0` 且 `fmode != 2` 时完全不分配！** |
| `horizontal_` *(兼 `sum_`)* | `(T + 2r) × capN × D × 2` | `3,527,680` | `6,349,824` | `6,349,824` | `11,994,112` | 前半 Tile：`bt_box_h_register` 写 → `box_v_stream_slide` 读 + 尾 `2r` 行拷入 `haloRing_`；后半 Tile：作为 `sum_buffer` 供水平 SGM 写、`U→D` 读（**时分复用零冲突**） |
| `haloRing_` *(仅 `Ring=1`)* | `2r × N × D × 2` | `705,536` | `0` | `705,536` | `705,536` | `box_v` 后保存本 Tile 末尾 `4` 行水平和 → 下一 Tile 入口拷回 `horizontal_[0..3]` |
| `cost_` | `T × N × D × 2` | `2,822,144` | `5,644,288` | `5,644,288` | `11,288,576` | `box_v_stream_slide` 写 → `SGM` 三方向 / 融合核只读 |
| `rolling_` | `max(T, N) × D × 2` | `176,384` | `176,384` | `176,384` | `176,384` | 跨 Tile 保存 `U→D` 路径末尾行状态 `L_2[N][D]`（水平 `Mode 1..4` 仅作只读非空占位，零修改） |
| `rolling_min_` *(当 `ROLLING_MIN=1`)* | `max(T, capN) × 4` | `2,756` | `2,756` | `2,756` | `2,756` | 跨 Tile 保存 `U→D` 路径每列标量最小值 `min_d L_2` |
| `out_` + 占位 `dbg*` | `2 × W × H + (2+2+4)` | `992,264` | `992,264` | `992,264` | `992,264` | `path_ud_wta*` / `wta_slim*` / `wta_tile_coop*` 写整图 Q4 视差 → D2H 下载 |
| **V2.2 未释放合计** | — | `16,936,396` (`16.152 MiB`) | `23,286,220` (`22.207 MiB`) | `23,991,756` (`22.880 MiB`) | `38,102,476` (`36.337 MiB`) | `J3 / J4 / J5 / J6`（保留 `bt_scratch_`） |
| **V2.3 联合减容合计 (`J7/J8`)** | — | **`15,172,556` (`14.470 MiB`)** | **`20,111,308` (`19.180 MiB`)** | **`20,816,844` (`19.852 MiB`)** | **`32,105,420` (`30.618 MiB`)** | **净减 `1.68 MiB` (`T16`) / `3.03 MiB` (`T32`) / `5.72 MiB` (`T64`)！** |

*(注：以上字节数在 `Profile=1` 与 `Profile=0` 下完全相同，均由 `OpenClSgm::buffer()` 真实分配累加并经 `v23_buffer_switch_test` 与正式评测 CSV 逐字节核对确认。)*

---

## 2. 流式单 Tile 时序与生命周期图

```mermaid
flowchart TD
    H0["Tile k 入口 (Ring=1 且 k>0): copy_device(haloRing_ -> horizontal_[0..3])"] --> H1
    H1["bt_box_h_register (AI1): 读 feature_a/b_ -> 直接写 horizontal_ (跳过 bt_scratch_!)"] --> H2
    H2["box_v_stream_slide (AI1): 读 horizontal_ -> 写 cost_"] --> H3
    H3["Ring=1: copy_device(horizontal_[T..T+3] -> haloRing_); 此后 horizontal_ 释放为 sum_buffer"] --> S0
    S0["SGM 水平聚合 (AI2 path_bidir_coal_h 或 path_sub* Mode4): 读 cost_ -> 覆写 sum_buffer (零 bt_scratch_ 访问)"] --> S1
    S1{"实际生效 fmode"}
    S1 -->|"fmode = 1 (J7/J8 A1)"| W1["path_ud_wta*: 读 cost_ + sum_buffer + rolling_ -> 直接写 out_ + 更新 rolling_ (bt_scratch_ 全程零消费者 -> 免分配)"]
    S1 -->|"fmode = 0 (J3 CoopWTA)"| W0["path_sub* 写 sum_buffer -> wta_tile_coop16 读 sum_buffer 写 out_ (bt_scratch_ 全程零消费者 -> 免分配)"]
    S1 -->|"fmode = 2 (J5 A2 或 A3回退A2)"| W2["path_ud_grp* 写分组摘要至 bt_scratch_ -> wta_slim* 读 bt_scratch_ 写 out_ (自动保留分配 bt_scratch_!)"]
```

---

## 3. `bt_scratch_` 消费关系判定真值表（10 类边界全覆盖）

为杜绝仅凭环境变量字面值误判生命周期，`OpenClSgm::run_with_gpu_features` 在分配 Buffer 之前先调用 `resolve_fusion_strategy` 得到真实运行期 `fmode_stream`，并按以下真值表决定 `allocate_bt_scratch`（均已由 [v23_buffer_switch_test.cpp](file:///home/cxt/SB/zjl_uav/sgbm-benchmark-v2.3-integrated/v1.5/source/v23_buffer_switch_test.cpp) 实机断言通过）：

| 编号 | 场景配置 | 实际 BT/BlockH 消费者 | 实际水平 SGM 消费者 | 实际垂直 SGM/WTA 消费者 | `bt_scratch_` 决策 | 实测字节数 (`T=32, R=1`) |
|---:|---|---|---|---|---|---|
| 1 | `BT_REG16=16, K=5, BIDIR_H=1, FUSE_WTA=1, OMIT=1` (`J7`) | 无 (`bt_box_h_register`) | 无 (`path_bidir_coal_h16`) | 无 (`fmode=1`, `A1`) | **释放 (`bts=0`)** | `20,816,844 B` |
| 2 | `BT_REG16=1`（禁用 BT 融合）+ `OMIT=1` | **`bt_` 写 + `bhStream_` 读** | 无 | 无 (`fmode=1`) | **自动保留 (`bts=1`)** | `23,991,756 B` |
| 3 | `BT_REG16=16` 但 **`K=3` 或 `K=15`** (`r != 2`) + `OMIT=1` | **自动回退 `bt_` + `bhStream_`** | 无 | 无 (`fmode=1`) | **自动保留 (`bts=1`)** | `23,109,836 B` (`K=3`) |
| 4 | `BT_REG16=16, BIDIR_H=0, MODE_H0/H1=4, FUSE_WTA=1, OMIT=1` | 无 | 无 (`Mode 4` 绑定非空 `rolling_` 只读占位) | 无 (`fmode=1`) | **释放 (`bts=0`)** | `20,816,844 B` |
| 5 | `BT_REG16=16, BIDIR_H=1, FUSE_WTA=0` (`CoopWTA4`) + `OMIT=1` | 无 | 无 | 无 (`fmode=0` 读 `sum_buffer`) | **释放 (`bts=0`)** | `20,816,844 B` |
| 6 | `BT_REG16=16, BIDIR_H=1, FUSE_WTA=2` (`A2`) + `OMIT=1` | 无 | 无 | **`path_ud_grp` 写 + `wta_slim` 读** | **守护保留 (`bts=1`)** | `23,991,756 B` |
| 7 | `FUSE_WTA=3` (`A3`)，`D128 int16` 默认资源充足 + `OMIT=1` | 无 | 无 | `A3` 解析为 `fmode=1` (`A1`) | **释放 (`bts=0`)** | `20,816,844 B` |
| 8 | `FUSE_WTA=3` (`A3`)，**宽整型 `int32` (`P2=40000`) 或局部内存受限 (`MIN_WGS=32`)** + `OMIT=1` | 无 | 无 | **`A3` 自动回退 `fmode=2` (`A2`)** | **自动保留 (`bts=1`)** | `76,223,556 B` (`int32`) / `23,982,284 B` |
| 9 | **`D=64`（非 `D128`）** + `BIDIR_H=1, MODE=0, FUSE_WTA=1, OMIT=1` | 无 | **`BIDIR_H` 失效回退 `Mode 0` (`path16` 写 `rolling`)** | `fmode` 回退 `0` | **自动保留 (`bts=1`)** | `27,246,276 B` |
| 10 | `Debug` 中间量回读开启 / `Profile=1 ↔ 0` 快慢队列切换 + `OMIT=1` | 无 | 无 | `Debug` 仅读 `cost_/sum_/dbgL_/dbgMin_` | **释放 (`bts=0`)** | `38,972,100 B` (`Debug`) / `20,816,844 B` (`Prod`) |
