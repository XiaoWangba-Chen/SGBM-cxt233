# V1.4 实验报告

独立实验副本：`sgbm-benchmark/v1.4`，由 V1.3 复制建立；本轮没有修改产品工作树或 V1.3。CPU golden、原后端和默认配置保留。主机为 i7-13650HX / RTX 4060 Laptop 8GB，OpenCL C 1.2，Release，CPU 0–11，hover35，816×608，D128、K5、P1=200、P2=800、三路径、左右串行匹配。长测为50帧预热、525帧统计。RTX数据只描述本机，不外推RK3576。

## CPU规则及GPU实现

CPU每像素保存六个uint8平面：中心灰度、BT低灰度、BT高灰度、中心梯度、BT低梯度、BT高梯度。灰度来自输入；梯度为水平Sobel整数差分（CPU golden中按原整数求和/移位顺序），限制到 `[-prefilterCap,+prefilterCap]` 后加cap映射到非负uint8。边界采用复制边界。BT上下界是中心与左右相邻值的整数中点，`(a+b)/2` 向下截断；图像最左/右列将邻居钳制到边界列。OpenCL `feature_center` 与 `feature_bounds` 保持整数运算、同一边界规则和OpenCL C1.2。

V1.3的反向x布局是对已生成特征平面逐行反转，不是反转输入后重新算梯度。这样目标的 `x-minD-d` 地址随视差递增。GPU特征路径保留自然布局，BT以反向索引读源平面，避免方向变化导致梯度符号改变。六平面直接留在GPU；正式模式没有中间特征回读，`SGBM_FEATURE_DEBUG=1` 才逐元素读回并与CPU golden比对。

## 左右共享判断

布局依赖已逐项核对：左右视图各自的特征内容是独立图像函数，但左匹配目标图恰是右匹配源图，反之亦然。只在连续左右调用的输入指针确实交换、且 `minD` 从0切到-128时交换GPU特征引用；新帧或条件不符时重传并重建。左有效宽N=689、右N=688，所有kernel索引采用当前N/minD参数，分配容量按max N，不复用另一侧逻辑stride。边界仍由各侧的活动宽和图像宽处理。

## 对比（长测均值）

| 方案 | CPU特征预处理 | GPU特征kernel事件 | H2D字节/帧 | H2D次数/帧 | Processing | CPU time |
|---|---:|---:|---:|---:|---:|---:|
| CPU特征+上传平面（V1.3同会话） | 11.704 ms | 0 | 11,907,072 | 4 | 54.289 ms | 59.124 ms |
| A GPU特征、左右不共用workspace | 0.0001 ms | 0.1043 ms | 1,984,512 | 4 | 42.069 ms | 45.809 ms |
| GPU特征+左右特征/workspace复用 | 0.0001 ms | 0.0518 ms | 992,256 | 2 | 48.003 ms | 51.517 ms |

GPU特征使CPU预处理阶段减少约11.704 ms；A端到端较同会话V1.3快12.220 ms。H2D少83.33%；共享的B/C相对V1.3少91.67%。左右复用不改变图像特征算法，只省去已驻留视图的重复上传和生成。共享工作区版本processing较A增加约5.93 ms，故收益有内存/CPU与延迟的权衡。

精确平面测试覆盖1×1、2×3、17×9、816×608，cap 1/7/63，多组随机输入、自然布局与反向索引；真实输入GPU debug六面逐元素相等。双侧Q4、LR、点云逐位检查见 CORRECTNESS.md。详细事件与原始JSON/CSV在 `results/v14a-long-gpu_features.*`、`v14b-long-gpu_features_shared.*`、`v14c-long-gpu_features_shared_reuse.*`。
