# V1.5阶段结论与后续

本轮C已实现独立OpenCL `gpu_stream`后端。窄int16工作集随T缩小，T128/WG128为平衡候选（62.58MiB、42.56ms、P95 43.74ms），T64/WG128为内存候选（35.66MiB、47.01ms），T256/WG64较快但116.40MiB，T608/WG64最快但仍是完整高度工作集。Tile参数扫描、统一长测、Q4/LR/depth逐文件精确检查及固定帧率结果均已归档；T64 Ring hover35逐中间体检查37,599,100,299项、0 mismatch。

跨Tile上→下SGM依赖由独立N×D滚动状态保存；上下边缘按真实图像clamp，内部Tile使用真实Halo。测试发现并修复过horizontal临时状态覆盖vertical rolling的错误，修正结果与日志已保留。

D阶段4行Halo Ring将每侧BT/Horizontal生成行数从`H+4*ceil(H/T)`降为`H+4`；新增长buffer0.673MiB。Ring长测略慢或持平，最终推荐关闭。OpenCL硬件实际DRAM计数器不可用；仅报告源码逻辑访问模型和内核事件。

5/10/15FPS三档配置均满60秒、0丢帧；平衡T128/WG128有额外60秒RSS/温度/频率采样。未执行建议性30分钟长测，也未在RK3576上验证。

本轮停止点按要求不实现GPU Speckle、不开展双目并发、不进入V1.6。后续实际部署优先板端正确性/内存/驱动测试；若继续桌面优化，CPU Speckle约12.3ms/帧最大，应先评估；GPU侧则先分析SGM左右路径和Tile launch，不应仅凭名义访存操作数声称DRAM性能。
