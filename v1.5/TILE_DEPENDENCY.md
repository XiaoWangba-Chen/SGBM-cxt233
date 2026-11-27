# V1.5C Tile跨边界依赖

## Block halo

K=5、r=2。简单Tile对输出区间 `[y0,y0+T)` 生成BT行 `[y0-r,y0+T+r)`；BT kernel按真实图像H clamp，因此只在全图上下边缘复制行，内部Tile边界取真实邻行。Horizontal Box完整覆盖上述行，Vertical Box只写T行。最后一个Tile使用`min(T,H-y0)`，高度不足K的Tile仍按全图边界规则取值。

## SGM路径

左右路径对tile内每行的完整合法宽度N按原始顺序扫描；不沿高度切断路径。上下方向每个合法x持有D维前驱状态，并在tile首行（除全图第一行）执行原始递推。Rolling buffer容量为`max(T,N)*D*sizeof(state)`，只由上下路径读写；水平路径临时状态放在BT scratch中，因为该scratch在BT和Horizontal阶段完成后才复用。下一帧/下一匹配调用前用有序queue填零，左右调用不会串用前一侧状态。

H/S窄分支复用时，box_v完成后Horizontal槽写入累计S。Ring模式先把下一Tile仍需的末尾`2r=4`行复制到单独haloRing，再允许路径覆盖Horizontal槽；没有提前覆盖活跃halo。

## 验证

Tile=1/3/5合成测试（包含T<K、奇数D、D=2/7/256、minD正负、int32条件）无差异。Tile=8/16/32/64/128/256/608在hover35双侧运行完整适配器，140个Q4/LR/depth文件分别与V1.5A H/S golden逐文件相同。Tile=64 Ring版本hover35两侧逐Tile比较C、三方向Lr、minima、S、WTA/unique及Q4，共37,599,100,299项精确检查、0 mismatch。日志见`results/v15d-ring-t64-hover35-intermediate-correctness.log`、`results/v15d-ring-t3-intermediate-correctness.log`及`results/v15c-q4-*`。

完整中间体D2H和每Tile等待仅用于correctness build运行；benchmark/debug-off路径不分配全图中间体，不执行中间体下载。
