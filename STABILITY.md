# STABILITY

状态：仍在执行，未完成项不得视为通过。设备现有热保护保持启用；只读采样thermal_zone、cpufreq和devfreq。测试watchdog在100°C时结束本轮自己的benchmark，并写THERMAL_ABORT.json，低于设备报告的115°C critical trip。

| 配置 | 墙钟秒 | 完成帧 | Mean ms | P95 ms | P99 ms | RSS首/末 MiB | RSS峰值 MiB | PSS峰值 MiB | 最高温°C |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| stability300-gpu-balance | 340.055 | 179 | 1890.573 | 1979.059 | 1994.507 | 1.105/172.211 | 172.211 | 123.151 | 87.734 |

CPU短筛中已经观察到频率上限随温度变化；须结合global-telemetry.jsonl判断持续测试降频，不能仅凭governor=performance认定锁频。尚无可靠功耗传感器测量，空闲功耗/运行瓦数/单帧能耗均不可用。GPU load/DDR load是驱动指标，不是实际DRAM流量。

若某测试实际墙钟不足300/1800秒，该测试不能支持5/30分钟稳定性声明。所有OpenCL错误、异常退出及失败原始日志均保留。
