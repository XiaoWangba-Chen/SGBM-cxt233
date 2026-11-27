# AI 2 SGM 路径优化集成与交接指南（`AI2_INTEGRATION.md`）

## 1. 分支、基线与推荐合并 Commit

- **共同冻结基线 Commit**：`715c4d088d74fdf4f517bbaec4b44599c0e2bacb`（`experiment/rk3576-v2.0-baseline`）
- **AI 2 实验分支**：`experiment/rk3576-v2.1-sgm-path`
- **AI 2 独立工作树**：`/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.1-sgm-path`
- **板端隔离目录**：`/home/hzhy/sgbm-benchmark/rk3576-v2.1-sgm-path/`
- **统一板端互斥锁**：`/tmp/rk3576-sgbm-benchmark.lock`

### 分步独立 Git Commits（按演进顺序，支持按需选择性 `cherry-pick` 或整体合并）

1. **`2337b8f`** — `experiment(sgm): optimize path16/path32 reduction barriers and local state`
   - 实验 A/C 基础：解锁 `WG=4/8/16/32/64`，新增 `Mode 1`（`path_red16`/`path_red32`），`short` 紧凑局部状态、双缓冲单次/两级 Barrier 归约、消除冗余首尾归约与水平 `rolling` 无效写。
2. **`7241606`** — `experiment(sgm): add single-work-item scalar (B2) and vectorized (B3) scanline kernels`
   - 实验 B：新增 `Mode 2`（单 WI 标量 `path_wi_scalar16/32`）与 `Mode 3`（单 WI `short8`/`int4` 寄存器向量 `path_wi_vec16/32`）。
3. **`401a513`** — `experiment(sgm): add vectorized register-state sub-WG multi-scanline kernels (A/B4/E)`
   - 实验 A/B4/E 核心突破：新增 `Mode 4`（`path_sub{4,8,16,32}_{16,32}`），连续视差分块、100% 寄存器常驻前驱、代数精确哨兵 `m + (p2 - p1)`、单次 Barrier Halo+向量归约合一、单 WG 多扫描线打包，并将非 `D=128` 回退移至 Host 保证 `private_mem = 0`。
4. **`de69e80`** — `experiment(sgm): support per-direction kernel config, rolling min cache, and bidir horizontal`
   - 实验 D/E 扩展：支持 `L→R` / `R→L` / `U→D` 独立配置 Kernel/WG/SUB_WG、支持跨 Tile `rolling_min_` 缓存消除垂直续接入口 Barrier、新增同 WG 双子组中点会合水平 Kernel `path_bidir_h16/32`（零额外显存），同时提供编译期默认宏。
5. **HEAD（本提交）** — `test(sgm): expand D128 int16/int32 correctness, add locked RK3576 runner and AI2 reports`
   - 扩展 `sgm_correctness.cpp` 覆盖 `D=128` 窄/宽分支与极窄奇偶宽度（`N=1,2,3,43,44`），新增板端 `flock` 互斥执行脚本 `v2.1-sgm-tools/` 及五份 AI 2 交付文档。

> **合并建议**：由于上述提交保持默认 `SGM_CL_DEFAULT_MODE=0` 向后兼容且所有开关正交，推荐直接合并 `experiment/rk3576-v2.1-sgm-path` 完整分支（或按需挑选 `2337b8f`..`de69e80`），在 RK3576 锁内板测确认最优档位后，通过编译宏 `-DSGM_EXPERIMENT="SGM_CL_DEFAULT_MODE=4;SGM_CL_DEFAULT_SUB_WG=8;SGM_CL_DEFAULT_ROLLING_MIN=1"`（或 `SGM_CL_DEFAULT_BIDIR_H=1`）固化为 `gpu_stream` 默认 SGM 参数。产品默认后端 `OpenCvSgbm` 全程未改动。

---

## 2. 修改文件与函数清单（最小侵入范围）

| 文件路径 | 修改范围与函数 | 未触碰区域确认 |
|---|---|---|
| `v1.5/source/sgm.cl` | 仅在文件前部 SGM 路径区域保留 `PATH_KERNEL(path16/32)` 并新增 `path_red16/32`、`path_wi_scalar16/32`、`path_wi_vec16/32`、`path_sub{4,8,16,32}_{16,32}`、`path_bidir_h16/32` | **`WTA_KERNEL` (`wta16`, `wta32`) 及 `wta_tile16`, `wta_tile32` 一字未改** |
| `v1.5/source/opencl_sgm.hpp` | `OpenClSgm` 私有成员新增 SGM Kernel 句柄、`rolling_min_` 句柄及私有辅助方法 `dispatch_sgm_direction(...)` | 类公开签名、`ClMetrics` 接口、其他 Buffer 成员未变 |
| `v1.5/source/opencl_sgm.cpp` | SGM Kernel 创建/释放/资源打印、可选 `rolling_min_` 分配（默认不启用则 0 字节变化）、`dispatch_sgm_direction(...)` 封装三处 `for(dir=0..2)` 启动逻辑 | **特征生成、BT、`box_h`/`box_h_stream`、`box_v`、`wta16/32`/`wta_tile16/32` 启动与参数一字未改** |
| `v1.5/source/sgm_correctness.cpp` | 补充 `D=128` `int16`/`int32` 与奇偶 `N` 合成校验用例、允许小图透传 `SGBM_SGM_WG` | 原有 32 项合成测试与 `hover35` 双侧校验逻辑完整保留 |
| `v2.1-sgm-tools/*`, `AI2_*.md` | 新增 AI 2 专属板端加锁测试脚本与实验报告 | 不覆盖 V2.0 `v2.0-tools/` 及其他顶层文档 |

**完全未修改的共享文件**：`cost.cl`、`opencl_cost.hpp`、`opencl_cost.cpp`、`custom_sgbm.hpp`、`custom_sgbm.cpp`、`custom_sgbm_options.hpp`、`stereo_depth_adapter.hpp`、`stereo_depth_adapter.cpp`、`main.cpp`、`CMakeLists.txt`。

---

## 3. 与 AI 1（BT / Block / WTA）公共接口兼容性核查

| 公共契约项 | 约定要求 | AI 2 实现状态 | 兼容性结论 |
|---|---|---|---|
| **Block `C` 输入缓冲与布局** | `cost_` 行主序合法中心 `(y, x, d)`，`d` 连续；窄分支 `int16`（`box_v` 写 `ushort` 位模式），宽分支 `int32` | 完全只读消费 `cost_`，未改任何维度、对齐或位宽规则 | **100% 直接兼容 AI 1 优化后的 Block** |
| **累计代价体 `S` 输出缓冲与布局** | `sum_buffer`（窄分支在 `SGBM_V15_REUSE_HORIZONTAL_S=ON` 时复用 `horizontal_` 起始区，宽分支为 `sum_`）行主序 `(y, x, d)`，`d` 连续，三路径精确整数和 `L0 + L1 + L2` | 输出元素、顺序、位宽与复用槽位完全一致 | **100% 直接兼容 AI 1 优化后的 WTA** |
| **流式 Tile Halo 与 Ring 复用** | Ring 先将末尾 `2r=4` 行 `horizontal_` 复制至 `haloRing_`，再执行 SGM 写 `sum_buffer` | SGM 在 `copy_device` 之后按原事件链入队，不越界写 `tileRows * N * D` 之外字节 | **100% 兼容** |
| **源码合并冲突风险** | `sgm.cl` 与 `opencl_sgm.cpp` 为双方潜在共管文件 | `sgm.cl` 改动严格限制在 `WTA_KERNEL` 之前；`opencl_sgm.cpp` 未动 `bt_`/`bh_`/`bv_`/`wta*` 调用行，且未改动 `custom_sgbm.hpp` 等公共头文件 | **极低冲突，可无损合并** |

---

## 4. 独立配置开关速查表

### 4.1 运行时环境变量（无需重编译，立即生效）

| 环境变量 | 取值说明 | 默认值 |
|---|---|---|
| `SGBM_SGM_MODE` | 全局 SGM 模式：`0`=原版 B1，`1`=紧凑双缓冲归约(C)，`2`=单 WI 标量(B2)，`3`=单 WI 向量(B3)，`4`=连续向量寄存器子组多线打包(A/B4/E) | `SGM_CL_DEFAULT_MODE` (`0`) |
| `SGBM_SGM_WG` | SGM Work-Group 大小（2 的幂，`1..256`；与 BT/Block/WTA 的 `SGBM_CL_WG` 完全解耦） | `c.cl_sgm_wg` |
| `SGBM_SGM_SUB_WG` | `Mode 4` 下每条扫描线的协作线程数：`4`, `8`, `16`, `32`（每个 WG 自动打包 `WG / SUB_WG` 条扫描线） | `min(WG, 16)` |
| `SGBM_SGM_MODE_H0` / `H1` / `V` | 分别覆盖 `L→R` (`dir=0`)、`R→L` (`dir=1`)、`U→D` (`dir=2`) 的 `MODE` | 继承 `SGBM_SGM_MODE` |
| `SGBM_SGM_WG_H0` / `H1` / `V` | 分别覆盖三个方向的 `WG` | 继承 `SGBM_SGM_WG` |
| `SGBM_SGM_SUB_WG_H0` / `H1` / `V` | 分别覆盖三个方向的 `SUB_WG` | 继承 `SGBM_SGM_SUB_WG` |
| `SGBM_SGM_ROLLING_MIN` | `1`=启用跨 Tile 垂直路径最小值缓存（省去 18 个续接 Tile 入口 Barrier，仅增 `2.7 KiB` Buffer） | `SGM_CL_DEFAULT_ROLLING_MIN` (`0`) |
| `SGBM_SGM_BIDIR_H` | `1`=启用同 WG 双子组中点会合水平 Kernel（`D=128` 整行扫描时合并 `L→R` 与 `R→L`，`WG_H0 ∈ {16,32,64}`） | `SGM_CL_DEFAULT_BIDIR_H` (`0`) |

### 4.2 CMake 编译期默认宏（兼容既有 `-DSGM_EXPERIMENT="..."` 机制）
- `SGM_CL_DEFAULT_MODE`（默认 `0`）
- `SGM_CL_DEFAULT_SUB_WG`（默认 `0`，自动选 `min(wg, 16)`）
- `SGM_CL_DEFAULT_ROLLING_MIN`（默认 `0`）
- `SGM_CL_DEFAULT_BIDIR_H`（默认 `0`）

---

## 5. RK3576 SSH 恢复后的标准加锁复测流程

1. 将当前分支同步至板端独立目录 `/home/hzhy/sgbm-benchmark/rk3576-v2.1-sgm-path/`（严禁写入 `/home/hzhy/sgbm-benchmark/rk3576-v2.0/` 或 `/home/hzhy/sgbm-benchmark/rk3576-v2.1-cost-wta/`）。
2. 在板端该目录下统一通过共享互斥锁执行：
   ```bash
   flock -x /tmp/rk3576-sgbm-benchmark.lock \
       bash ./v2.1-sgm-tools/run_benchmark.sh
   ```
3. 脚本将在锁保护下自动串行完成：ARM64 Release 构建 → `ctest` 与 `sgm_correctness` 门禁 → 实验 A～E 20 帧短筛 → 最优候选 35 对 `hover35` Q4/LR/depth + `Lr/min/S` 全量验证 → `B1` 与最优候选 70 帧正式交替复测，并输出 `results/AI2_RK3576_SUMMARY.json`。
