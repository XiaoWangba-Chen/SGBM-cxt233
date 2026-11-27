# V1.5D Horizontal Halo Ring

## 实现

`SGBM_STREAM_RING=1`启用独立的4行（K=5、r=2）ushort haloRing。首Tile照常生成上下halo；其后每Tile只生成T个新BT行，将Ring前缀拷入Horizontal槽、将新Horizontal行写在其后，Vertical Box读取组合窗口。当前Tile Block完成后，把Horizontal尾部4行复制回Ring，随后才让窄分支累计S覆盖Horizontal。独立BT/Horizontal重算模式仍保留，可逐项对照。

## Halo工作量

hover35双侧、H=608时，每匹配方向BT/Horizontal行数如下：

| T | Tile数 | 无Ring行数 | Ring行数 | 双侧少算行数 | Ring设备内copy bytes/双目pair |
|---:|---:|---:|---:|---:|---:|
| 64 | 10 | 648 | 612 | 72 | 26,790,912 |
| 128 | 5 | 628 | 612 | 32 | 12,690,432 |
| 256 | 3 | 620 | 612 | 16 | 7,050,240 |

每侧最多BT/Horizontal行数`H+4`；无Ring为`H+4*ceil(H/T)`。`device_copy_bytes`是`clEnqueueCopyBuffer`单向复制长度累加（双侧），不是硬件DRAM计数器。Ring额外分配705,536 bytes（0.673 MiB）。行数来自程序计数器和T=64/128/256短测CSV。

## 性能判定

50+525正式长测：

| Tile/WG | 无Ring mean ms | Ring mean ms | 差值 ms | 无Ring buffer MiB | Ring buffer MiB | Copy bytes/双侧帧 |
|---|---:|---:|---:|---:|---:|---:|
| 64/128 | 47.228 | 47.405 | +0.177 | 35.662 | 36.335 | 26,790,912 |
| 128/128 | 42.655 | 43.037 | +0.382 | 62.576 | 63.249 | 12,690,432 |
| 256/64 | 39.684 | 39.929 | +0.245 | 116.404 | 117.077 | 7,050,240 |

六组为同一最终二进制、同条件50+525统计，按每个Tile先无Ring后Ring。Ring消除重复计算行，但端到端慢约0.18/0.38/0.25ms；copy与row counters取自同组JSON。由于新增设备copy且内存多705,536 bytes（0.673 MiB），速度/平衡/内存推荐均关闭Ring。实现保留为独立实验开关。
