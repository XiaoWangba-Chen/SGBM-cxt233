# P0/P1/P2/P3 消融

| 组 | GPU J8 | Speckle优化 | overlap | 实际GPU性能 |
|---|---|---|---|---|
| P0 | 开 | 关 | 关 | 未测 |
| P1 | 开 | 开 | 关 | 未测 |
| P2 | 开 | 关 | 开 | 未测 |
| P3 | 开 | 开 | 开 | 未测 |

原因：本轮执行环境无可见GPU，OpenCL平台枚举失败。未填0、未沿用AI1独立GPU耗时作为联合结果，未将理论隐藏时间作为收益。

准备脚本run_v24.py依次支持verify、screen(5+20)、formal(5+70)、final(50+525 ABBA)、tiles(T16/T32/T64)。公共hover35、816×608/D128/K5/P1=200/P2=800、Ring1/T32/WG16、4 OpenCV threads、Profile0、完整输出流程、相同显式CPU affinity。GPU环境固定J8，Speckle/overlap仅改两个独立开关。

最终测试需通过正确性并根据短筛/正式结果选候选；脚本不会自动宣称所有候选有效。每候选执行P0/C/C/P0，保留每次独立原始CSV、metadata、进程user/system time、周期遥测及smaps样本；拒绝覆盖同名记录。T16/T64只补有效候选。Intel J5保留为板端低CPU备选，不混入本轮共同J8消融。

示例（在GPU可见环境选择可用的同一CPU集合）：
```bash
python3 v2.4-tools/run_v24.py verify --affinity 0-11
# 以下仅在补齐故障/生命周期测试并获得真实完整GPU_ACCEPTANCE.json后执行
python3 v2.4-tools/run_v24.py screen --affinity 0-11
python3 v2.4-tools/run_v24.py formal --affinity 0-11
python3 v2.4-tools/run_v24.py final --affinity 0-11 --candidates P1 P3
```

上述final候选仅为语法示例，不是本轮选择结论。对未锁频硬件只做交叉测量并附遥测；共享包功耗/监控采样有扰动，不能宣称严格无竞争。

## 本轮状态更新

设备隔离仍在，未执行任何短筛/正式/长测，也未复跑CPU对照。既有verify现在仅产生矩阵记录，不能自动放行上述性能命令；缺失完整GPU故障和生命周期验证时性能入口保持关闭。宿主诊断及矩阵命令见V24_RESULTS.md。P0为当前V24二进制关闭两个开关，独立原V23二进制的当轮受控对照仍待补，不能把P0直接重命名成原V23实测。
