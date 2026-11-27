# V1.5A/B 正确性验证

环境：RTX 4060 Laptop、OpenCL C1.2、Release、hover35 816×608。所有验证单独运行，没有与benchmark并发。

| 验证 | 范围 | 结果 |
|---|---|---|
| CPU reference | `custom_sgbm_test` 536案例 | PASS |
| GPU feature | 4尺寸×3 cap×3随机seed，正向/反向 | 全平面逐元素相等 |
| H/S GPU feature SGM | 32合成设置 + hover35双侧 | 37,603,084,776项比较，0 mismatch |
| WTA | 18,180像素，tie/正负subpixel/uniqueness，窄宽和两布局 | 0 mismatch |
| 最终双侧输出 | 35帧共140个Q4/LR/depth文件 | 与V1.4 golden逐文件一致 |

全尺寸SGM验证逐项比较Block cost、三方向Lr、每路径minima、累计S、WTA/unique/subpixel和Speckle Q4；调试回读不进入正式性能路径。测试源和日志分别为 `source/sgm_correctness.cpp`、`results/v15a-hs-gpu-features-correctness.log`、`results/q4-v15a-hs.*`。构建阶段的错误实验日志 `results/v15a-hs-correctness.log` 也保留，修复后正式日志为`v15a-hs-gpu-features-correctness.log`。

## V1.5C/D streaming正确性

| 验证 | Tile/范围 | 结果 |
|---|---|---|
| 合成tile输出对CPU | T=1/3/5，32案例，tile< K、短尾tile、D=2/7/16/256、正负minD、窄/宽状态边界 | 0 mismatch |
| 完整适配器输出 | T=8/16/32/64/128/256/608，hover35双侧共140文件 | 每个Tile的Q4、LR、depth均逐文件一致 |
| Ring合成和真实输入 | T=1/3/5合成；T64 hover35双侧 | Q4与Speckle结果0 mismatch |
| 最终Ring平衡输出 | T128/WG128，35帧/140文件 | H/S基准逐文件0差异 |
| Streaming逐中间体 | T=1/3/5 Ring合成；T64 Ring的32合成案例及hover35双侧 | C、三方向Lr、minima、S、WTA/unique及Q4逐项比较；hover运行累计37,599,100,299项，0 mismatch |

合成日志：`results/v15d-ring-t1-intermediate-correctness.log`、`t3-intermediate`、`t5-intermediate`；全尺寸stream日志：`results/v15d-ring-t64-hover35-intermediate-correctness.log`；Q4文件集：`q4-v15c-t*`、`q4-v15d-ring-t128`。实验早期水平路径与垂直rolling误共享的错误在合成T3测试中触发，错误记录保留在`results/v15c-failure-horizontal-rolling-overwrite.log`；修正为BT scratch暂存水平rolling、专属buffer保留垂直状态后全部通过。

Streaming debug只在正确性模式逐Tile回读C/Lr/minima/S和WTA诊断，调试时允许额外D2H及tile间wait；正式性能模式debug关闭，不保留整图debug中间Buffer，也没有中间体D2H。hover35逐中间体日志为`results/v15d-ring-t64-hover35-intermediate-correctness.log`，合成日志为`results/v15d-ring-t3-intermediate-correctness.log`。
