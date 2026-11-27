# V1.5A 大型Buffer生命周期分析

V1.5A在 `experiment/opencl-memory-v1.5` 分支的独立 `v1.5/` 副本内进行；V1.4、产品工作树与 `next-20261123/source` 保留。统一尺寸为816×608、D128、K5，左右匹配在一个共享workspace中串行执行；OpenCL C1.2、RTX 4060 Laptop、Release。

## 单侧生产消费顺序

```mermaid
flowchart LR
 I[Gray8上传] --> F[6特征面]
 F --> BT[BT uchar含halo]
 BT --> H[Horizontal ushort]
 H --> C[Block cost short/int]
 H -. box_v完成后复用 .-> S[累计S short/int]
 C --> S
 R[SGM rolling状态 short/int] --> S
 S --> Q[Q4输出]
 Q --> CPU[Speckle / LR / 点云]
```

OpenCL使用同一个in-order队列，Host按 BT → box_h → box_v → path L→R → path R→L → path U→D → WTA → read 顺序提交。`box_v`是Horizontal的最后一个消费者；后续路径kernel入队前，前序box_v命令已经在同一队列中，因此Horizontal可安全改作累计S，不覆盖尚未读取的数据。每条路径的rolling状态仍独立保留并跨tile保存，S在WTA结束前保留。正式实现没有跨queue并发。

左、右共享最大合法列容量N=689；右匹配活动列N=688。分配按最大N，所有Kernel仍使用当前minD、N和x0。首尾K5 halo只用于BT和窗口，S仅写H×N×D活动体；S buffer按实际字节容量检查。

## 大小与类型

窄分支的Block C、S、rolling都是2字节元素，C/S最大值由CPU原始窄化条件保证在int16范围内。Horizontal为2字节元素，分配大小为 `2×(H+4)×N×D` 字节，大于窄分支完整S的 `2×H×N×D`，无需改变元素位模式或偏移。宽分支S为int32；Horizontal容量不足以保存宽S，因此宽分支继续使用独立int32 `sum_`，不复用Horizontal。这样保留原int32语义并避免增加宽路径的峰值buffer。

Debug路径从复用后的S地址读回cost、三方向Lr、S、minima和WTA；调试回读仅发生在正确性程序中。benchmark不传debug指针。

| Buffer | 生产者 | 最后消费者 | V1.5A行为 |
|---|---|---|---|
| 灰度源 | H2D | feature kernels | 跨左右保留/按帧更新 |
| 六个特征面 | feature kernels | BT | 左右图像特征共享驻留 |
| BT | BT kernel | box_h | 保留V1.4C已验证的scratch复用选项 |
| Horizontal | box_h | box_v | 窄分支随后复用为S |
| Block C | box_v | 三路径 | 单独保留完整体 |
| S | 三路径 | WTA | 窄分支存于Horizontal，宽分支独立存储 |
| rolling | 各方向路径 | 后续tile/方向末端 | 独立保留，不与Horizontal混用 |
| Q4 | WTA | D2H完成 | 保留到CPU后处理 |

本阶段没有物化低内存tile工作集；完整BT、Horizontal/S共享槽、Block C仍按全图分配。它是生命周期复用，不是V1.5C流式SGM。
