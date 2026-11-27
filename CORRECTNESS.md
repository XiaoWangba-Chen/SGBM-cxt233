# CORRECTNESS

RK3576 实测：CPU reference equivalence 与 NEON kernels 均通过；NEON覆盖7,650个固定点kernel用例。GPU feature planes在4种尺寸、3种cap、3个seed及natural/reverse方向上完全一致。

`opencl_correctness` 已通过35对hover图像双侧BT/Block/最终Q4全像素比较。工具在ARM使用NEON代替显式AVX2比较项；CPU golden保持原实现。

完整流式SGM调试验证已通过32个合成case与35对图像双侧共102个case，比较37,599,100,299个整数元素，所有路径Lr、Block C、累计S、argmin、uniqueness/subpixel、pre/post-Speckle Q4均完全相等，退出码0。实际配置为T64/WG128；历史日志文件名中的wg32不是实际配置（工具流式分支未读取环境变量）。原始结果见 `results-v2.0/remote/sgm-correctness-t64-wg32.retry.log`。

该旧工具调试时在CPU端同时保留多份全图中间量，RSS约2.17GiB；GPU中间量按Tile回读，但CPU快照仍偏大。后续候选只运行轻量的双侧Q4、LR决策和float32深度逐位比较，不再次运行该全体积调试方式。

候选的35对Q4/LR/float32深度比较已完成，结果见下文。独立crafted WTA补充验证已完成；失败和修复记录见 `results-v2.0/FAILURES.json`。

ARM与x86交叉验证：本轮板端Scalar生成的140个Q4/LR/depth文件，与历史 `v1.5/q4-v15a-hs/` 的140个x86参考文件逐字节完全一致（0差异），包括35×2侧视差PNG、35个LR决策PNG和35个有序float32深度二进制。此数据集上未观察到ARM/x86浮点差异，详见 `results-v2.0/cross-architecture-files.json`。

最终候选已完成35对端到端逐位比较：独立CPU combined/mode1、GPU T16/WG16、T32/WG16、T128/WG128，全部35帧exit0。GPU速度与平衡角色是相同T32/WG16配置。每次比较含双侧Q4、LR决策及有序float32深度；没有以仅点数相同替代数值比较。

2026-11-27 优先验证：crafted WTA 18,180像素通过，覆盖narrow/wide、layouts0/1、187次并列最小值、正/负亚像素及2620次拒绝；退出码0。见 `results-v2.0/remote/wta-priority.stdout`。
