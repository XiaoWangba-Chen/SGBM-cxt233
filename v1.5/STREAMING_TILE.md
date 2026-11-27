# V1.5C OpenCL Streaming Tile

## 架构

新增独立`gpu_stream`后端（`SgmKernel::OpenClSgmStreaming` / `custom_kernel=7`），默认backend保持不变；原`gpu_features`完整体及Scalar/AVX2/NEON/OpenCL路径保留。Tile高度通过`SGBM_STREAM_TILE`设定，Ring用独立`SGBM_STREAM_RING=1`开关。实验在GPU上驻留左右输入、六平面特征和全图Q4；BT、Horizontal、Block C及窄分支累计S仅分配Tile高度空间。宽int32分支C/S均为Tile局部独立buffer。

每Tile按BT→Horizontal Box→Vertical Box→左到右→右到左→上到下→WTA顺序入有序OpenCL queue，写回全图输出的对应行。垂直路径D维状态用独立rolling buffer跨Tile保留；Horizontal路径临时rolling占用已消费的BT scratch，避免覆盖垂直状态。没有每Tile host wait或中间体D2H；正式测量每双目pair H2D 992,256 bytes、Q4 D2H 1,984,512 bytes。每侧匹配在末尾同步一次，因此双目pair共两次最终同步。

H/S槽复用在每个Tile的Vertical Box完成后复用；Ring时先保存下一Tile需要的4行Horizontal尾部，再写累计S。窗口halo和状态处理细节见[TILE_DEPENDENCY.md](TILE_DEPENDENCY.md)。

## 正确性

1/3/5行合成Tile、Tile< K、最后不满Tile、多种尺寸/D/minD及宽状态条件端到端Q4对CPU结果零差异。hover35中Tile=8/16/32/64/128/256/608各自生成的140个Q4/LR/depth文件与H/S基准逐文件一致。Tile=64 Ring在hover35两侧正确性同样通过。测试日志/结果目录见`results/v15c-q4-*`、`results/v15d-ring-*`和`q4-v15c-*`。

Streaming correctness build支持逐Tile回读C、三方向Lr、minima、累计S和WTA诊断；T=1/3/5 Ring合成与T64 Ring hover35双侧逐中间体检查通过。调试路径有额外tile间等待和D2H，正式性能路径debug关闭、不回读中间体。详细证据见[CORRECTNESS.md](CORRECTNESS.md)。

## Tile扫描与正式候选

短筛选Tile=8/16/32/64/128/256/608，SGM WG=32/64/128。小Tile下WG128总体最快；T256时WG64优于WG128。正式长测选T64/WG128（内存档）、T128/WG128（平衡档）、T256/WG64（速度/内存折中）和T608/WG64（速度档对照）。完整参数表见[RESULTS.md](RESULTS.md)，分配见[MEMORY_BUDGET.md](MEMORY_BUDGET.md)。

tile数量`ceil(H/T)`；每tile提交7个处理kernel，另外GPU feature首次生成4个kernel，因此左右共享的一帧总kernel数为`14*ceil(H/T)+4`：T64 144、T128 74、T256 46、T608 18。小Tile没有减少sgm每像素方向工作，但水平路径重复启动数显著增加，Host提交和GPU事件时间上升。最小Tile不适合作为通用速度配置。
