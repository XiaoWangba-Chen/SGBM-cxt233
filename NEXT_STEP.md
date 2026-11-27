# NEXT_STEP

2026-11-27：设备重新启动后已恢复后台串行测试，保留中断的OpenCV双线程原始记录并重新测量。中断原因尚不明确，不归因于GPU、内存或温度。

已完成：环境识别、必要兼容修复、完整SGM整数验证、最终候选35对双侧Q4/LR/float32深度逐位比较、Tile/WG短筛、OpenCV单线程正式525帧测试。

正在执行：其余正式benchmark → 固定FPS → 5/30分钟持续测试 → 内存和传输补充。后台入口为 `v2.0-tools/run_rk.py`，设备独立目录为 `/home/hzhy/sgbm-benchmark/rk3576-v2.0/`。

本机 `v2.0-tools/watch_v20.py` 已启动，使用现有SSH连接监控；完成后拉回全部原始结果、生成质量图及报告并核验实际持续时长。状态见 `results-v2.0/live-status.json`，日志见 `results-v2.0/watch.log`。只有 `results-v2.0/V2_COMPLETE.json` 生成后才能称V2.0完成；出现失败时保留异常日志，不以占位报告声称完成。

产品默认后端、驱动、内核、频率和热保护配置保持原状，完成后停止在V2.0。

用户要求优先验证关键结论后，已切换为 `prioritize_rk.py`：NEON正式结果完成后，先验证WTA、GPU70帧复核、OpenCV输出、5FPS丢帧与同完成FPS大核预算、GPU连续5分钟，再补GPU525帧及余下全套。`PRIORITY_COMPLETE`只代表这批优先项完成，不代表整个V2.0完成。

优先关键验证已完成并拉回：GPU70帧复核、WTA、OpenCV质量对照、5FPS丢帧、同输入周期26/26帧大核预算、GPU338秒/179帧连续验证。`results-v2.0/PRIORITY_VERIFIED.json` 已生成；完整V2.0仍未完成。GPU525帧正式测试正在后台运行。
