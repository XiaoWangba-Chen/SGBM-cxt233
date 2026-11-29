# AI 1 V2.2 BT / 水平 Block 融合候选

基线 BT 每个有效 raw 输出计算一次 BT cost 并写入 uchar volume；水平 Block 再对 K 个 x 邻点读取并累加。streaming 配置仍复用 BT scratch 给 SGM 路径，因此删除 raw volume 写读并不自动降低峰值 buffer。

| 候选 | 方案 | 每输出 BT 求值（K=5） | 预期减少 | 正确性 |
|---|---|---:|---|---|
| A0 | 原始 BT + 水平 Block | 1.0 | 基线 | 已有共同基线 |
| A1 | BT4 + streaming Block4 | 1.0 | 连续 disparity 向量访问 | T5 synthetic exact；RTX短筛完成 |
| A2 | 每输出直接重算 K 个邻点 BT | 5.0 | raw volume 读写、一次 kernel | T5 synthetic exact |
| A3 | WG16 local8 tile，8输出+4 halo | 1.5 | raw volume 读写、一次 kernel | T5 synthetic exact |
| A4 | 寄存器 stripe X=16 | 1.25 | raw volume 读写、一次 kernel | T5 synthetic exact |

重复求值量为解析计数，不是硬件性能结论。A2 是上界原型；A3 需要每 tile local memory 和 barrier；A4 的 stripe 边界重复4项 BT。由于 SGM 仍需 `bt_scratch_`，这些原型只省 kernel 间 raw 读写，不释放 buffer allocation。

T=5 ring synthetic 32组 A1/A2/A3/A4 都与reference中间量/Q4逐项一致；日志分别为 `AI1_V22/experiments/a1-bt4-block4-synthetic.log` 与 `fusion-*-synthetic.log`。RTX 5+20短筛：A1 BT4+streaming Block4 E2E125.446 ms、BT3.052、Block11.614 ms（H2.364/V9.250）、270 launches；A2直接融合E2E137.321 ms、融合Event17.392 ms、232 launches；A3 local8为137.991/18.236 ms、232 launches；A2/A3回退，拒绝。A4 register16 为124.804 ms、融合Event4.570 ms、232 launches，进入完整组合验证。A1完整数据 `v1.5/results/v22-a1-bt4-block4-actual-short.json`；A2-A4见 `v1.5/results/v22-a*-*-short.json`。

A4+y4+WTA4 短筛为 E2E117.550 ms。该组合已在 T=5 ring synthetic 32组及 T32 hover35 双侧通过逐中间量/Q4验证：37,599,100,299 comparisons，0 mismatch。5+70正式测量已启动；仍需50+525最终复测后才推荐。没有 RK3576 数据。
