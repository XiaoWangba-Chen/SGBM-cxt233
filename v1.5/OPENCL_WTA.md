# GPU WTA、唯一性和亚像素

实现位于 `source/sgm.cl` 的 wta16/wta32。输入是三方向累计S，输出为整张816×608 signed int16 Q4。窄/宽状态分支与CPU相同，所有比较和插值用int32。没有使用float插值、快速数学或厂商扩展。

## 保留的规则

1. 最小分数相同选择最小候选索引d，再加minD；无效列填 `(minD-1)*16`。
2. 竞争分数排除best±1。没有其他候选时视为通过，否则 `competitor*(100-uniqueness) >= min_cost*100`；等号通过。uniqueness=100、D2等边界也验证。
3. best在端点时q=0。其他情况下 `den=max(1,S[d-1]+S[d+1]-2*S[d])`，`q=clamp((S[d-1]-S[d+1])*8/den,-8,8)`。有符号除法向零截断，最终 `(best+minD)*16+q`。
4. 唯一性失败直接标无效，不进行插值。没有改变比较顺序、整数范围或Q4标记。

布局0：每WI一个像素，顺序扫描d。布局1：每WG一个像素，WI处理d子集，以(cost,index)稳定归约选best，再归约排除邻域后的竞争值，lane0写结果。WG内所有lane在相同像素上执行一致控制流，越界/无效列以整个WG为单位返回，无跨WG barrier。

GPU输出就是CPU Speckle原本使用的Q4表示。原实现先完成左右各自WTA/唯一性/亚像素和Speckle，再由适配器做LR及深度；新版本保持此顺序。Speckle仍用4邻域、差值≤range×16、连通域大小≤speckle_size时剔除，没有在GPU提前变换视差。只读回CPU实际需要的Q4，未额外回读整数best、mask或三路径状态。debug模式可回读argmin和阶段中间值，正式benchmark不传debug指针。

## 验证

`sgm_correctness` 对原Scalar的diagnostics.wta/unique、selected和Speckle后完整图逐像素比较；合成图同时检查reference_sgm及AVX2路径。全部hover35两方向都检查。常量图覆盖所有d平局；随机及边界图覆盖一般插值。

`wta_correctness` 另外直接注入分数，避免只靠图像偶然覆盖规则：D2/7/16/128/256，minD=0/-128/+3，uniqueness0/10/100，int16和int32及两布局。18180个像素检查全部通过；原始构造集合187个平局、1569个负插值、1525个正插值、2620个唯一性拒绝（这些覆盖计数在布局回放前统计）。失败会立即返回非0，未放宽任何误差阈值。

布局AB和最终525帧WTA事件见 RESULTS.md、OPENCL_SGM.md。Event为实际完成后的START/END；enqueue与CPU等待另计。不能用提交时间宣称WTA执行速度。

## 本轮实测性能

| 项目（左右合计） | ms |
| --- | --- |
| CPU AVX2 WTA/唯一性/亚像素 | 23.502 |
| GPU WTA event | 3.506 |
| clsgm完整processing | 126.245 |
| clsgm_wta完整processing | 51.819 |

GPU WTA事件相对CPU选择阶段比值6.703×。同WG64的布局0/1短测：

| 布局 | processing Mean | Median | WTA event |
| --- | --- | --- | --- |
| 0 | 51.883 | 51.828 | 3.562 |
| 1 | 52.492 | 52.430 | 4.119 |

布局0为最终选择。完整流程差异还包含累计S回读及CPU取行复制的消失，不能仅按WTA纯计算比值推导端到端收益。正式GPU读取结果后才由CPU处理Speckle/LR，最终Q4与原CPU逐像素完全相同。
