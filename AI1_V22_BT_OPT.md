# AI 1 V2.2 BT 专项

## 结论

本轮没有确认 BT Kernel 独立加速候选。BT4（每个 work-item 计算连续 4 个 disparity）在同一流式配置中保持 raw volume 布局，不能据此推断整段 BT/Block 融合有效。测试和所有融合原型保持 opt-in；默认路径不变。

## 基线和候选

基线来自 `715c4d088d74fdf4f517bbaec4b44599c0e2bacb` 的 V2.2 派生树。RTX 4060、OpenCL C 1.2、hover35、816×608、D128/K5/P1=200/P2=800、T32、WG16、streaming ring、左右串行、共享 workspace、horizontal/S 复用。低内存基线峰值设备分配 23,989,000 B、270 次启动。此前共享配置下短筛 BT Event 约 3.18 ms。

BT 向量化候选及原始候选报告见 V2.1 [`AI1_BT_OPT.md`](AI1_BT_OPT.md)。V2.2 对照组合结果写入 `AI1_V22/experiments/`。BT4 的反向匹配仍走标量写出，因为反向遍历不能直接使用连续 vstore；所以它没有消除全部标量 disparity 工作。

## 融合成本模型

- 直接 BT+水平 Block 为每个输出重新计算 K 个 BT cost，而基线 BT 每个 raw cost 只算一次。K=5 时是约 5 倍 BT 求值，理论上少一次 raw 写、一次 raw 读以及一个 launch；raw scratch 仍需供 SGM 路径使用，峰值分配不会因此下降。
- Local8 tile 以 8 输出像素加 4 halo，WG16 和 16 B local tile 完成 K=5 水平和；每输出 BT 求值为 1.5 次，新增一次 local barrier。驱动报告 local 资源为 17 B（静态 tile 加实现开销），private 0。
- Register stripe 的 BT 求值比例为 `(X+4)/X`：X=4/8/16 分别 2/1.5/1.25 次每输出。它用边界 halo 重算代替中间 raw volume 读写，但 raw scratch 仍有其他消费者。

这些是源码/工作量推导，未等同于硬件实测收益。按“减少中间量且不大量重复 BT”的约束，只有在完整流水线和实机目标测量后才能考虑启用融合。

## 正确性与限制

T=5 ring synthetic 32组中 A2/A3/A4 均逐元素 exact。A4 register16+y4+WTA4 在 hover35 两侧逐中间量校验通过，37,599,100,299 comparisons、0 mismatch。其5+70 E2E mean/p95=117.803/119.324 ms，50+525=117.913/119.455 ms；融合Event4.570 ms，水平Block另一个launch已移除，融合重复 BT 求值为1.25次/输出。RTX设备查询显示该 kernel local1B/private0B。

A2/A3 的短筛分别回退至137.321/137.991 ms，予以拒绝。所有新 Kernel 在 RTX OpenCL C1.2程序构建中均可创建；系统无 clang，因此未单独运行 clang 前端检查。RK3576未连接、未测量；本报告不构成板端结果。
