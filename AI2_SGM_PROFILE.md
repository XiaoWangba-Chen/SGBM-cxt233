# AI 2 SGM 路径聚合性能剖析（`AI2_SGM_PROFILE.md`）

## 1. 基线与工作环境说明

- **共同冻结基线**：`715c4d088d74fdf4f517bbaec4b44599c0e2bacb`（`experiment/rk3576-v2.0-baseline`）
- **AI 2 独立分支 / Worktree**：`experiment/rk3576-v2.1-sgm-path`（`/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.1-sgm-path`）
- **源码路径**：`v1.5/source/sgm.cl`（`path16` / `path32`）与 `v1.5/source/opencl_sgm.cpp`
- **产品默认后端**：保持 `StereoDepthBackend::OpenCvSgbm` 不变；GPU 流式后端 `gpu_stream` 为显式选用的实验路径。
- **硬件计数器边界声明**：RK3576 Mali-G52 环境中无硬件性能计数器（DRAM 实际读写字节数、L1/L2 命中率、Warp 停顿周期均不可直接观测），以下剖析严格区分**实测 OpenCL Event 时间**、**驱动报告属性**与**源码名义操作数推导**，不将单一因素断言为唯一硬件瓶颈。

---

## 2. V2.0 RK3576 三方向独立 Event 耗时拆解

`v1.5/source/opencl_sgm.cpp` 的 `OpenClSgm::profile()` 已按 `kind = 4, 5, 6` 分别统计三个 SGM 方向的独立 OpenCL Event 时间（`path0_ms` = 左→右、`path1_ms` = 右→左、`path2_ms` = 上→下）。从 V2.0 板端实测记录（`results-v2.0/remote/*.json`，双目左右两遍合计，816×608 Gray8，`D=128, K=5, P1=200, P2=800`）提取如下：

| 运行标签 | Tile | WG | 样本/预热 | Processing (ms) | CPU time (ms) | SGM 三路径合计 (ms) | `path0` L→R (ms) | `path1` R→L (ms) | `path2` U→D (ms) | Launches | Buffer (MiB) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `priority-gpu-preview` | 32 | 16 | 70/5 | 1931.524 | 71.147 | **774.070** | **276.331** (35.7%) | **323.409** (41.8%) | **174.331** (22.5%) | 270 | 22.205 |
| `stability300-gpu-balance` | 32 | 16 | 179/0 | 1890.573 | 63.505 | **758.507** | 270.078 | 316.207 | 172.222 | 270 | 22.205 |
| `gpu-screen-t32-wg16` | 32 | 16 | 30/5 | 2014.515 | 77.966 | **800.848** | 286.768 | 334.251 | 179.829 | 270 | 22.205 |
| `gpu-screen-t32-wg32` | 32 | 32 | 30/5 | 2254.686 | 70.806 | **1097.880** | 381.506 | 474.893 | 241.481 | 270 | 22.205 |
| `gpu-screen-t32-wg64` | 32 | 64 | 30/5 | 2272.411 | 79.546 | **1043.978** | 327.265 | 378.065 | 338.648 | 270 | 22.205 |
| `gpu-screen-t32-wg128` | 32 | 128 | 30/5 | 2798.196 | 68.711 | **1639.804** | 534.980 | 580.111 | 524.713 | 270 | 22.205 |
| `gpu-screen-t16-wg16` | 16 | 16 | 30/5 | 2615.594 | 79.143 | **1372.360** | 548.442 | 639.411 | 184.507 | 536 | 15.476 |
| `gpu-screen-t64-wg16` | 64 | 16 | 30/5 | 2149.743 | 90.558 | **892.235** | 316.806 | 391.818 | 183.611 | 144 | 35.662 |
| `gpu-screen-t64-wg32` | 64 | 32 | 30/5 | 2088.410 | 123.097 | **780.178** | 233.454 | 291.886 | 254.839 | 144 | 35.662 |
| `gpu-screen-t128-wg16` | 128 | 16 | 30/5 | 2336.711 | 107.097 | **624.261** | 193.915 | 245.720 | 184.627 | 74 | 62.576 |
| `gpu-screen-t256-wg16` | 256 | 16 | 30/5 | 2633.945 | 194.953 | **642.225** | 199.511 | 247.463 | 195.250 | 46 | 116.404 |
| `gpu-screen-t608-wg16` | 608 | 16 | 30/5 | 2805.197 | 132.242 | **613.296** | 188.363 | 224.377 | 200.556 | 18 | 264.431 |

> 注：以上 Event 耗时与 Host `wait` 重叠，不能与 `wait_ms` 直接相加。按 `V21_COORDINATION.md` 约定，V2.0 `1931.524 ms` 为 70 帧预览记录（待锁内复现基线）。

### 关键实测现象

1. **水平路径占 SGM 总耗时 77.5%**：在代表配置 `T32/WG16` 下，水平两条路径 `L→R`（`276.331 ms`）+ `R→L`（`323.409 ms`）合计 **599.740 ms**，是 `U→D`（`174.331 ms`）单方向的 1.58～1.86 倍。
2. **`R→L` 稳定慢于 `L→R` 约 47 ms（+17.0%）**：`dir=0`（`L→R`）对累计体 `S` 只写不读，且沿 `x` 正向递增；`dir=1`（`R→L`）需先读 `S[base+d]` 再累加写回，且沿 `x = N - 1 - pos` 逆向跨步访问。
3. **随 `Tile` 缩小，`U→D` 基本恒定而 `L→R`/`R→L` 急剧膨胀**：从 `T608` 到 `T32` 再到 `T16`（同为 `WG16`），全图总像素数完全不变，`U→D` 保持在 `174～200 ms`，但 `L→R` 从 `188.4 ms` 升至 `276.3 ms`（`T32`）和 `548.4 ms`（`T16`）。原因在于 `U→D` 每次启动固定拥有 `N = 689/688` 个独立 WG，而水平方向每次仅拥有 `tileRows = 32`（或 `16`）个独立 WG，在 3 CU 的 Mali-G52 上并发驻留度显著偏低，且每个 WG 需串行穿过数千次局部同步。
4. **在 RK3576 上扩大 `WG`（32/64/128）反而显著劣化**：`T32` 下 `SGM` 从 `WG16` 的 `800.8 ms` 恶化至 `WG32` 的 `1097.9 ms` 与 `WG128` 的 `1639.8 ms`，与桌面离散 GPU（偏好大 WG）呈相反趋势。

---

## 3. 原始 `path16` / `path32` 源码逐项核查

基于 `v1.5/source/sgm.cl` 第 3～31 行 `PATH_KERNEL` 与 `v1.5/source/opencl_sgm.cpp` 第 140～238 行：

### 3.1 递推顺序与视差边界
- 合法像素水平起点 `x0 = max(0, minD + D - 1)`，有效宽度 `N = min(W, W + minD) - x0`（816×608、`D=128` 时左遍 `minD=0, N=689`，右遍 `minD=-128, N=688`）。
- 三个方向按顺序串行入队：
  1. `dir = 0`（`L→R`）：`y ∈ [0, tileRows)` 并行，`pos = 0 → N-1`（`x = pos`），覆盖写 `S = L_0`。
  2. `dir = 1`（`R→L`）：`y ∈ [0, tileRows)` 并行，`pos = 0 → N-1`（`x = N - 1 - pos`），读改写 `S += L_1`。
  3. `dir = 2`（`U→D`）：`x ∈ [0, N)` 并行，`pos = 0 → tileRows-1`（`y = pos`），读改写 `S += L_2`。
- 递推公式：无前驱时 `L_r(p, d) = C(p, d)`；有前驱时：
  $$m = \min_{k \in [0, D)} L_r(p-r, k), \quad L_r(p, d) = C(p, d) + \min\bigl(L_r(p-r, d),\ L_r(p-r, d-1)+P_1,\ L_r(p-r, d+1)+P_1,\ m+P_2\bigr) - m$$
  边界 `d=0` 不取 `d-1`，`d=D-1` 不取 `d+1`。窄分支守卫 `2*(M+P2) <= 32767`、`M+P2+P1 <= 32767`、`3*(M+P2) <= 32767` 成立时采用 `short`（`path16`），否则采用 `int`（`path32`）。

### 3.2 Work Group 与 Work Item 组织
- **每个 Work Group 处理扫描线数**：固定 **1 条扫描线**（`line = get_group_id(0)`）。
- **每个 Work Item 处理视差数**：按跨步循环 `for (int d = lane; d < D; d += wg)` 处理 `ceil(D / wg)` 个**不连续**视差。在 `D=128, WG=16` 下，每个 WI 处理 8 个间隔为 16 的视差（如 `lane 0` 处理 `d = 0, 16, 32, ..., 112`），导致单线程内部相邻视差 `d±1` 全部落在其他线程上，无法在寄存器内直接复用，也无法使用 `vload8`/`vstore8` 向量化访问。

### 3.3 `D128` 前驱状态存储位置与 Local Memory 布局
- 原始代码声明：`__local int prev[512]; __local int red[256];`，固定占用 **3,072 Bytes/WG**。
- 即使在 `path16`（`short`）分支中，`prev` 仍以 32-bit `int` 存储于 `__local` 内存并做 `side=0 / other=256` 双缓冲切换。
- **Mali-G52 关键硬件特征**（见 `RK3576_ENV.md`）：`CL_DEVICE_LOCAL_MEM_TYPE = Global`（无独立片上 SRAM Scratchpad，`__local` 映射于全局内存体系并依赖缓存），`compute_units = 3`，`preferred_multiple = 8`，驱动对所有 Kernel 报告 `private_mem = 0`（驱动占位值，非真实寄存器计数）。因此频繁标量读写 `__local prev` 与跨线程同步在 Mali 上代价高昂。

### 3.4 每像素归约级数与 Barrier 次数
在原始 `PATH_KERNEL` 中（以 `D=128, WG=16` 为例）：
- **树状归约级数**：$\log_2(\text{WG}) = 4$ 级（`s = 8, 4, 2, 1`），名义跨线程 `min` 比较 15 次 + 线程内 `min` 比较 8 次。
- **每像素 Barrier 次数**：
  1. `red[lane] = rmin; barrier(CLK_LOCAL_MEM_FENCE);`（1 次）
  2. 树归约循环每级 1 次（`log2(16) = 4` 次）
  3. `m = red[0]; side <-> other; barrier(CLK_LOCAL_MEM_FENCE);`（1 次，因 `red` 未双缓冲，防止下一像素覆写 `red[0]`）
  - 合计每像素 **`log2(WG) + 2 = 6` 次 Barrier**（`WG=32` 时为 7 次，`WG=128` 时高达 9 次）。
- **冗余初始化归约**：入口处即使 `start == 0 && !(dir == 2 && carry)`（即所有水平扫描线及首个 Tile 的垂直扫描线，首像素根本不使用 `prev` 与 `m`），原始 Kernel 仍向 `prev` 写入 0 并执行完整 `log2(WG) + 2 = 6` 次 Barrier 的归约；单条水平扫描线（`N = 689`）总计执行 **`6 + 689 × 6 = 4,140` 次 Barrier**。

### 3.5 名义访存量统计（标准 `D=128` `int16` 分支）

以下为源码级名义元素/字节访问量（不含硬件缓存合并效应）：

| 访问对象 | 单像素单方向（有前驱步） | 三方向单像素合计（`D=128`, `short`） | 双目整帧（左 `608×689` + 右 `608×688` = `837,216` 有效像素） |
|---|---|---|---|
| **Global `C` 读取** | 读 `128 × 2B = 256 B` | 读 3 次 = `768 B` | 名义读 `642,981,888 B`（`613.20 MiB`） |
| **Global `S` 读写** | `dir=0` 写 `256 B`；`dir=1,2` 各读 `256 B` + 写 `256 B` | 读 2 次（`512 B`）+ 写 3 次（`768 B`） | 名义读 `428,654,592 B` + 写 `642,981,888 B`（合计 `1,021.99 MiB`） |
| **Local `prev` 读写** | 写 `128 × 4B = 512 B`；读 `prev[d], prev[d±1]` 共 `382 × 4B = 1,528 B` | 读写约 `6,120 B`/像素 | 全帧超 `5.12 GB` 名义 `__local` 标量访问 |
| **Local `red` 读写** | 写 `WG × 4B`，树归约读写 `(WG-1)` 次 + 广播读 `WG` 次 | `WG16` 约 `564 B`/像素 | 全帧约 `472 MB` 名义 `__local` 归约访问 |
| **Global `rolling` 读写** | 原始代码**每次启动末尾无条件写 `rolling`**；`start || carry` 时读 `rolling` | `T32` 流式下：`dir=2` 读 18 次/侧、写 19 次/侧；**`dir=0,1` 无效写 `bt_scratch_` 共 38 次/侧** | 垂直有效跨 Tile 约 `12.45 MiB`；**水平冗余无效写 `0.59 MiB`/帧** |

### 3.6 跨 Tile 垂直状态与实际 Kernel 资源使用
- **跨 Tile 垂直状态**：流式 `gpu_stream` 在每侧开始前用 `clEnqueueFillBuffer`（1-byte pattern `0`）清零 `rolling_`（容量 `max(T, N) × D × sz`，`T32` 下为 `689 × 128 × 2 = 176,384 B`）。`rowBase > 0` 时 `dir=2` 传入 `carry=1` 读取上一 Tile 末行保存的 `D` 维状态，并在 Tile 结束写回 `rolling_`；但上一 Tile 末行已算出的路径最小值 `m` 被丢弃，下一 Tile 入口需再次归约。
- **Kernel 资源报告对比**：
  - RK3576 Mali-G52：`path16/path32` `max_wg = 384`, `local_mem = 3072 B`, `private_mem = 0`, `preferred_multiple = 8`。
  - 本地 Intel UHD Graphics（16 CU, Unified Memory）：`path16/path32` `max_wg = 512`, `local_mem = 3072 B`, `private_mem = 0`, `preferred_multiple = 64`。
  - 本地 NVIDIA RTX 4060：`path16/path32` `max_wg = 256`, `local_mem = 3076 B`, `private_mem = 0`, `preferred_multiple = 32`。
