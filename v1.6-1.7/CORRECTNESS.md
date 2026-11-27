# V1.6–V1.7正确性

环境：RTX 4060 Laptop、OpenCL C1.2、Release。V1.5 CPU/SGM golden保留在隔离目录。

| 检查 | 范围 | 结果 |
|---|---|---|
| CPU reference | custom_sgbm_test 536案例、Block/三方向S/WTA/最终Q4 | PASS |
| CPU workspace复用 | 随机合成、同matcher连续三帧Q4对照 | PASS，逐像素一致 |
| GPU Speckle合成 | 32个合成小图；边界/无效/随机等输入 | PASS，最终Q4一致 |
| GPU Speckle真实筛选 | hover35起始方向样本 | 已完成样本逐像素PASS；1033–1102轮收敛，性能淘汰 |
| T256/WG32候选 | 32合成设置+hover35双侧 | PASS；37,599,100,299项中间量/Q4比较，0 mismatch |
| T256/WG64最终构建 | 32合成设置+hover35双侧 | PASS；37,599,100,299项比较，0 mismatch |
| T608/WG64最终构建 | 32合成设置+hover35双侧 | PASS；37,599,100,299项比较，0 mismatch |

streaming全量比较包括Block C、三方向路径状态、每方向最小值、累计S、原始WTA、unique/subpixel、Speckle前Q4以及Speckle后Q4。最终两Tile候选的日志分别为 `results/final-t256-wg64-correctness.log`、`results/final-t608-wg64-correctness.log`。合成WTA构造工具和V1.5已有Q4/LR/depth 140文件对照继续保留。

GPU候选调试日志中包含早期硬编码阈值/invalid标记错误的失败记录；修正后合成32例及真实样本逐像素通过。一个环境变量分支使用 `selected` pre-speckle图和CPU最终Q4比较，正式Speckle基准数据仍由CPU golden产生。
