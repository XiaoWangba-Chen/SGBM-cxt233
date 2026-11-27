# 后续建议

V1.6–V1.7联合实验已结束。当前优先建议T256/WG64作为通用平衡档：39.694ms mean、41.072ms P95、43.130ms CPU time、116.404MiB buffers；15FPS一分零丢帧，20FPS一分仅掉1帧。速度优先可选T608/WG64，15/20FPS均零丢帧，但GPU buffers为264.431MiB。T64/WG128用于内存受限场景，20FPS掉35帧，建议目标保持15FPS。

## RK3576验证

可以进入RK3576 **兼容性与性能验证**，不能直接视作部署完成。先验证OpenCL C1.2编译、工作组/local memory限制、D128窄宽分支、跨tile垂直carry和精确hover35双侧Q4；然后在设备上重扫Tile/WG。RTX4060的T/WG最佳值、时延和内存行为不能直接外推到RK3576。板端若无法满足buffer或FPS，保留CPU后端和显式错误，不静默回退。

## 暂缓项目

- 不再继续CPU visited generation复用：正确但AB无明确收益。
- 不继续GPU label propagation：真实图要近千轮全局收敛和高频host/device同步。
- 水平双路径并发需要独立代价buffer避免S读改写冲突；当前未证明端到端收益。
- 最后路径/WTA融合预计增加local reduction/barrier，尚未实现或测量；需有明确的独立kernel设计后再做AB。
- CPU Union-Find和OpenCV Speckle语义等价尚未验证，本轮不推荐替换CPU BFS。
- 30分钟与VIO并行运行留给目标部署验证阶段。

正式输出及原始数据位于本隔离副本：`SPECKLE_OPT.md`、`SGM_OPT.md`、`KERNEL_FUSION.md`、`CORRECTNESS.md`、`RESULTS.md`、`FIXED_FPS.md`及`results/`。产品默认后端和V1.5工作树未修改。
