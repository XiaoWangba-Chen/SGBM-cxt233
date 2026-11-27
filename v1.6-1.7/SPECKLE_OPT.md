# V1.6 Speckle优化

## 原始语义与成本

基线在 `source/custom_sgbm.cpp` 的WTA之后执行CPU栈式BFS；reference在 `source/reference_sgm.cpp` 保留独立向量队列实现。两者都按图像行优先扫描，每个有效Q4像素最多入队一次，以四邻域建立连边，且只有相邻像素Q4差值 `<= 16*speckle_range` 时才连接。删除条件是组件大小 `<= speckle_size`。比较是逐边局部比较，因此长链上的视差首尾差值可以超过阈值。Invalid值是 `(minimum_disparity-1)*16`。

生产BFS在matcher对象中复用 `labels_` 和 `queue_` 容量；同一分辨率下不逐帧重新分配，但每帧清零标签。完整T128基线中Speckle约12.3ms，是主要CPU阶段。没有全图视差复制；选中Q4直接在输出图上过滤。

## CPU候选

新增可选 `speckle_reuse_workspace`/`SGBM_SPECKLE_REUSE=1` 路径：跨帧保留32位generation标签，正常帧不全图清零标签；组件队列容量保留到最大需要。输出仍与原始实现逐像素一致，重复帧和536组CPU正确性测试通过。

hover35两轮35帧AB的Speckle约12.43ms，baseline约12.43ms；Processing均值约43.7–44.0ms，差异小于测量波动。generation标签扩大了visited工作集，队列仍要保存组件成员用于剔除，未降低逐像素邻居搜索成本。**候选无明确收益，保留为可选实验，不启用默认。**临时工作区约为一张uint32标签图加一张按需增长的int队列；动态分配仅发生首次扩容/分辨率变化，后续帧0次。

本轮没有实现CPU Union-Find，也没有将OpenCV `filterSpeckles`列为候选：OpenCV实现的邻接边及阈值语义未先证明与当前逐边Q4规则等价，不能据此替换golden。该项保留为未完成研究，不声称已作速度比较。

## GPU Label Propagation候选

`source/sgm.cl` 增加OpenCL C1.2 seed/label-propagation kernel。标签按最小线性像素索引单调传播，只检查四邻域和Q4相邻差值；每轮kernel结束后回读changed flag确认真正收敛，没有固定迭代上限或跨Work Group自旋。32组合成图最终Q4均与CPU完全一致；hover35方向样本的最终Q4也逐像素一致。

真实hover方向样本需要907–1102轮迭代。每个样本kernel事件累计约18.9–27.1ms，changed flag/等待同步约46.5–57.8ms；每轮1次收敛flag读取和kernel完成等待，另有flag归零写入。单方向已明显慢于CPU Speckle约12.3ms，且正式实现还需GPU组件计数/剔除kernel；现有研究harness回读完整labels只用于正确性和profiling，不能用于正式性能路径。**据此提前淘汰GPU Label Propagation，不继续hover35全量扫描、不接入生产后端。**

真实样本数据见 `results/v16-gpu-speckle-hover35-correctness.log`；合成数据见 `results/v16-gpu-speckle-synthetic-correctness.log`。首轮错误invalid/阈值试验日志也保留，修正后结果为上述日志。

## 判定

当前最合适方案仍是原CPU BFS：它已经复用容量、输出语义清楚，GPU精确全局传播受host收敛同步主导。没有有效Speckle优化可以合并进SGM候选，最终Speckle仍约12.0–12.3ms/双目帧。
