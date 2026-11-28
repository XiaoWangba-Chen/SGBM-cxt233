# AI 1 V2.2 Buffer 生命周期与复用

## Streaming T32 ring 数据流

```mermaid
flowchart LR
  raw[host left/right] --> img[a/b device image]
  img --> feat[feature_a/feature_b]
  feat --> bt[BT or register-fused BT+horizontal]
  bt --> scratch[bt_scratch tile]
  scratch --> horiz[horizontal tile / halo]
  horiz --> cost[cost tile]
  horiz --> ring[haloRing carry rows]
  cost --> path[SGM paths + running sum]
  path --> out[WTA output]
  out --> host[Q4 host output]
```

| Buffer | Producer | Consumers / lifetime | Sharing |
|---|---|---|---|
| `a_`, `b_` | input uploads | feature generation; persistent across both sides | reused for next frame after prior work completes |
| `feature_a_`, `feature_b_` | feature kernels | BT reads; survive left/right swap for horizontal/S reuse | persist within shared context/workspace |
| `bt_scratch_` | BT raw kernel (or source for some SGM direction paths) | horizontal Block and horizontal SGM rolling input | same allocation reused tile by tile; can't release after Block |
| `horizontal_` | horizontal Block / fusion output | vertical Block reads; copies carry halo; later overwritten by next tile | two tile row regions reused each iteration |
| `haloRing_` | copy of last 2r horizontal rows | seeds next tile's first rows | fixed `2*r*N*D*sizeof(ushort)` ring |
| `cost_` | vertical Block | three SGM paths and WTA input | tile sized, overwritten each iteration after consumers queue |
| `sum_` | SGM accumulation | WTA reads | when horizontal/S reuse is enabled and narrow int16 path applies, aliases/reuses existing workspace by schedule; current low-memory setting produces recorded total 23,989,000 B |
| `rolling_` | SGM path recurrence | SGM scan directions | one tile/path scratch; reused after ordered queue consumers |
| `out_` | WTA | D2H disparity | full-resolution 16-bit output |
| `dbgL_`, `dbgMin_`, `dbgWta_` | debug path | correctness readback | debug allocations only; not present at production profile size except tiny placeholders |

`raw_` belongs to the non-streaming path; T32 streaming uses `bt_scratch_`. Feature, workspace and horizontal/S sharing were already enabled by the common baseline. They are not new V2.2 gains. The observed 23,989,000 B is the entire local RTX allocation report, not a claim that every allocated byte is simultaneously live or equivalent to AI2 board accounting.

## Reuse findings

- A4 removes one raw BT write and its horizontal Block raw read pass, but the scratch remains allocated and needed by SGM; buffer peak does not fall. It also removes one horizontal launch per tile and adds only 25% BT halo recomputation for X=16 stripes.
- A2 and A3 also avoid raw/horizontal intermediate traffic, but repeated BT evaluation and/or local synchronization made measured short-screen E2E slower. Reject them.
- Vertical y4 performs incremental K-row sum within independent short y stripes. It reuses the same horizontal/cost allocation and does not change cost layout.
- No new cross-buffer alias was introduced. Alias lifetime and kernel queue ordering remain from the baseline workspace-sharing implementation. `cost_` and `sum_` public layouts are unchanged.

## 左右代价共享的坐标检查

本轮未实现左右侧 raw/Block cost 复用。对现有 streaming BT 索引，左侧 `mind=0` 的样本是 `a[x]` 对 `b[x-d]`。右侧输入交换，`mind=-128`，内部索引 `d_R` 的样本是 `b[x_R]` 对 `a[x_R+128-d_R]`。角色交换后，非零左视差 `d=1..127` 的候选映射为 `x_R=x-d`、`d_R=128-d`；原始 BT cost 的 symmetric min 形式可在这个映射下相等。

这个关系不能直接复用现有体积：左侧 `d=0` 映射需要右侧索引128，超出 D=128；左右有效横坐标宽度及 `x0` 不同，`x_R` 只在交集内有效；横向五点 Block 的 `clamp` 边界在不同有效坐标域，靠近边缘时邻域不再一一对应。要实现必须处理部分 disparity overlap 并重新布置/裁切数据，还可能需要保留跨两次匹配生命周期的大型中间量。因当前低内存目标且缺少证明所有边界一致的实现，未尝试复用。

## 理论全局访问量（不含缓存命中）

每次 BT `cost_at` 源码读12个 byte feature 地址（左右图各自 intensity/gradient center/low/high）。K5基线每输出做1次BT并写1 byte raw，水平Block再读5个raw byte并写1个ushort；因此 BT+水平Block逻辑量为17 byte reads + 3 bytes writes/output（读写按地址宽度计）。A4 X16 完整stripe做`(16+4)/16=1.25`次BT计算；按本图左右有效宽度689和688计入末尾短stripe，平均约1.253次，即约15.04 byte feature loads + 2 bytes水平写/output。raw volume 写和K5次raw读消失。按该无缓存地址模型，水平阶段读数减少约11.5%、写数少1 byte/output。实际合并访问、缓存和复用会改变DRAM事务数；这不是内存控制器实测。

垂直 y4 baseline 每输出读取K=5个ushort。y4 stripe 先加载5个、再对每个后续输出加载离开/进入两行，理论 `(5+2×3)/4=2.75` 次ushort读/output，约少45%。WTA合作扫描仍需两遍每个 disparity 的sum读（best与competitor），但把相邻 disparity 访问分给lane；其收益来自并行度而非理论读取次数减少。
