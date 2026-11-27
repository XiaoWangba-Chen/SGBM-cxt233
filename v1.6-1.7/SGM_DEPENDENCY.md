# 原三路径依赖与 GPU 设计

来源：`source/custom_sgbm.cpp` 的 `aggregate_row` / `aggregate_avx_row`、`custom_sgbm_path.hpp`、`custom_sgbm_avx2.hpp` 和独立 `reference_sgm.cpp`。本阶段只实现现有三路径，不引入四/八路径。所有布局均为合法中心 `(y,x,d)`，d 连续。

## CPU 实际语义

合法中心 `x0=max(0,minD+D-1)`，`x1=min(W,W+minD)`，`N=x1-x0`。正式左侧 minD=0，N689，右侧 minD=-128，N688；两个方向各自完整执行三路径。左图816×608，不改变 D128/K5/P1=200/P2=800。

| 方向序号 | 方向 | 顺序 | 前驱 | 首点 |
|---|---|---|---|---|
| 0 | 左→右 | y递增、x递增 | 同行x-1 | 每行最左合法中心 |
| 1 | 右→左 | y递增、x递减 | 同行x+1 | 每行最右合法中心 |
| 2 | 上→下 | y递增、x递增 | 上行相同x | y=0 |

不同图像行的水平扫描线独立；不同x的垂直扫描线独立。CPU按每行依次处理方向0、1、2，垂直方向使用 previous/current 行状态，行结束交换；水平方向使用两个 D 向量 ping-pong。现有AVX2缓存stride按int16的16元素、int32的8元素对齐，C/S的有效候选仍是D；GPU rolling只存D个有效元素，尾部不读填充区。三路径并没有对角线，也没有下→上。GPU可以把方向顺序改为全图方向0、1、2，因为各方向状态相互独立，累计每个位置仍按0→1→2相加。

无前驱时 `Lr=C`；其他位置：

```
m = min_k previous[k]
Lr[d] = C[d] + min(previous[d], previous[d-1]+P1,
                   previous[d+1]+P1, m+P2) - m
```

不存在的d±1候选不参与最小值；P1/P2固定，不依图像梯度改变。方向0覆盖S，方向1、2分别增加Lr。不存在额外的减C或归一化累计S操作。

## 类型及边界

CPU Block 使用 int32 窗口和；水平邻域在合法中心区间内复制边界，垂直邻域复制图像首末行。窄状态判定完全保留：令 `M=(2*cap+63)*K*K`，仅当 `2*(M+P2)<=32767`、`M+P2+P1<=32767`、`paths*(M+P2)<=32767` 全部成立时使用 int16 cost/state/S，否则 int32。正式 M4725，Lr≤5525，S≤16575，所有 SIMD 中间和也满足原界限。

原标量赋值是窄化转换，AVX2有普通16位加法指令；这里没有人为增加饱和运算。原守卫保证窄分支不会实际溢出，宽分支在现有参数上界内也不溢出。GPU `box_v` 用 int32 加法，在窄分支直接写 ushort 位模式，由 path16 读取 signed short；值≤32767，因此与 CPU int32→int16 逐元素相同。宽分支直接写 int32。调试回读按实际元素宽度扩展为 int32比较，不将符号差异隐藏在容差中。

## 两种可执行扫描结构

A（SGM_TILE=0）：一个 WG 负责一条完整独立扫描线，WI按d跨步；水平共608个WG，垂直分别689/688个WG。每步前驱D向量在local memory中双缓冲，WI计算不同d，归约得到新状态最小值供下一位置使用。一次初始化归约，随后每位置一次归约；WG内barrier保证读写和归约顺序。

B（SGM_TILE>0）：同一扫描线分段，水平沿x、垂直沿y。每次kernel结束把D状态保存到global rolling buffer；下一段先加载，并重新归约其最小值，继续相同递推。每方向的段通过显式event依赖串联，方向之间同样串联，S的累加顺序不变。尾段不足tile长度仍全算，tile=5的小图测试专门覆盖跨段边界。B不是把tile起点当路径起点。

没有跨WG自旋、原子全局barrier或缺失的跨块依赖。OpenCL1.2有序队列加event依赖负责kernel边界同步。两者均复用rolling buffer：`max(H,N)*D*sizeof(state)`，正式单侧176384/176128字节。local固定前驱双缓冲512个int + 256个int归约，即3072字节/WG；d最多256，WG为≤256的2次幂，小于D时WI处理多个d，大于D时多余lane只参与归约。

正式模式不保存全体方向Lr，只保留累计S；调试模式额外保存三方向全体Lr及每位置min，并逐元素回读检查。路径、归约和状态交换在同一kernel内，event只能测完整方向kernel，不能从同一event虚构独立reduction时间。性能与分段比较见 OPENCL_SGM.md。
