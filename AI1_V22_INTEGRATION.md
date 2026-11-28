# AI 1 V2.2 集成说明

## 分支与范围

独立工作树 `/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.2-cost-memory`，分支 `experiment/rk3576-v2.2-cost-memory`，由 AI1 有效提交 `1da697eb92234451a356d8dbe43785455ed0d0d5` 派生。未改 AI2、V2.0 原始树或产品默认后端。共同低内存配置由 V2.2 的 `experiment-build/host-v22` 构建，配置启用 workspace sharing、GPU feature reuse、horizontal/S reuse。

## 当前推荐

V2.2 独立实验树中已验证的本机候选为 `AI1_BT_BLOCK_REGISTER_X=16`、`AI1_BLOCK_SLIDE_Y=4`、`AI1_WTA_COOP_LANES=4`。它们逐项保持既有公开 `cost_` / `sum_` 布局，WTA top-four 仍禁用。融合/rolling/WTA组合已通过 RTX hover35 全量逐元素精确校验和50+525本机性能测试。RK3576适配尚未验证；不要将RTX收益当作Mali性能预测。产品默认后端仍应保持基线行为，直到目标设备验证。

## 风险与平台状态

设备为 RTX 4060 Laptop GPU 与 Intel UHD，OpenCL C 1.2。Intel UHD A4 synthetic correctness、5+20候选与紧邻A0对照已完成；非锁频短筛仅作探索性结果，未完成Intel hover35全量。RK3576 本轮明确未连接、未构建、未测量；历史 RK3576 V2.0 的 1931.524 ms 不可用于推断这些候选效果。融合 A2/A3退化；A4在RTX通过，Intel/RK仍待更完整验证。

## 测试复现

本机性能测试须在共享 `/tmp/sgbm-local-benchmark.lock` 上 `flock -x`，使用 5+20 筛选、5+70 正式和最终 50+525；完整正确性验证也需锁。数据集 hover35，参数 D128/K5/P1=200/P2=800/T32/WG16，双侧 disparity，低内存 streaming ring。所有运行不得连接 RK3576。
