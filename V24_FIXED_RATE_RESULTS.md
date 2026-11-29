# 固定频率测试状态与口径

本轮无V24 GPU结果，5/10/15/20 FPS均未实测；这些仅探索档位，不是产品验收标准。GPU门禁前不执行性能验收。

现有main的SGBM_FIXED_FPS属于串行paced replay：提交→等待当前结果→下一个deadline；迟到1ms跳过输入。它可以记录completed/dropped/wall，但不能验证真实异步producer下的pending替换、积压和数据新鲜度。run_v24.py paced只保留此诊断语义，明确不标成产品固定频率验收。

完整系统验收仍需独立输入producer按绝对steady_clock节拍送入已配置adapter，consumer同步记录输出；不得每帧等待后才供给。每输入保存sequence、计划/实际供给、曝光时间、submit状态；每输出保存sequence、消费时间、processing、CPU核时。按适配器原单pending策略记录被替换输入，不新增长队列。benchmark最后只drain已有任务，不能悄悄强制每帧完成。

报告要区分计划输入数、实际供给数、接受数、被替换数、处理失败、消费拒绝、产出数；记录producer调度lateness和input-to-output年龄P50/P95/P99、处理延迟、输出FPS、稳态周期CPU利用率、每产出核时、上下文切换、worker wait、RSS/PSS和连续遥测。warmup与测量按供给阶段定义，不能把丢失的暖帧误计正式帧。检查原pending语义及输出新鲜度后，才可评价overlap是否降低资源竞争。

独立producer实现与GPU固定频率验收尚未完成，不能以当前paced脚本替代。未因GPU不可见而引入未经验证的产品调度改动。

## GPU环境复查更新（2026-11-29）

按用户的无GPU停止条件，本轮未实现或运行独立producer，也未执行paced；5/10/15/20FPS仍全部未测。独立producer、单槽替换计数、采集到输出帧年龄、尾延迟及CPU资源统计仍是验收缺口。宿主机现有run_v24.py paced不能替代此项；不提供将其当作固定频率验收的运行命令。
