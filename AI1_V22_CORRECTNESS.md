# AI 1 V2.2 正确性记录

所有 correctness GPU 任务均与其它 benchmark 互斥，使用 `/tmp/sgbm-local-benchmark.lock`。黄金输出来自 V2.0 CPU/reference 路径；流式实现的 cost、sum、三方向路径状态和 minima、原始 WTA/tie、uniqueness/subpixel、speckle 前输出及最终 Q4 均逐元素检查。

## 已验证候选

| 候选 | 覆盖 | 结果 |
|---|---|---|
| Block 水平 x8 + WTA4 | 32 组 synthetic (D2…256、K3…15、窄边界、奇偶、int16/int32) + hover35 双侧 | 37,599,100,299 comparisons，0 mismatch；报告及日志见 `AI1_V22_WTA_OPT.md`、`AI1_V22/wta-results/` |
| Block 水平 x8 + 垂直 y4 + WTA4 | 32 组 synthetic、stream tile=5 ring；hover35 双侧、T32 ring | 37,599,100,299 comparisons，0 mismatch；日志 `AI1_V22/experiments/blockx8-y4-wta4-hover35.log` |
| 垂直 y4 地址/边界单独检查 | 32 组 synthetic、T5 ring | 全部中间量/Q4 exact；日志 `AI1_V22/experiments/vertical-slide-y4-synthetic.log` |
| BT register16+y4+WTA4 最终组合 | 32组 synthetic + hover35双侧、T32 ring | 37,599,100,299 comparisons，0 mismatch；`AI1_V22/experiments/a4reg16-y4-wta4-hover35.log` |
| 适配器级最终输出 | CPU scalar黄金对照 + A4最终GPU候选，hover35 | 35组 Q4左右视差、LR decision、DepthFrame hit points/counts；140个文件逐文件比较通过；目录 `AI1_V22/depth-golden/`，运行JSON `v1.5/results/v22-depth-{golden-scalar,a4-candidate}.json` |
| Intel UHD A4候选 | 32组 synthetic，T5 ring | exact；日志 `AI1_V22/experiments/a4reg16-y4-wta4-intel-synthetic.log` |

## 尚未验收

A2/A3融合与Block vec4仅完成初筛或synthetic，未进入最终组合，不作为正确性验收候选。最终A4组合的Q4/LR/Depth适配器对照已通过。Intel UHD目前通过synthetic，未运行完整hover35。RK3576未连接。
