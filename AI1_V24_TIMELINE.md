# AI1 V2.4 专项时序与口径

actual_gpu_overlap_ms = null。未新增未经校验的 device/Host 时钟相关性、
系统追踪或性能观察路径；没有 offset 假设，也没有用 Event span 减 Host 时间
推导真实 GPU 重叠。原 host_overlap_ms 仅是左 Speckle 与右 matcher **Host
调用区间**的交集，包含 CPU 准备、enqueue 和 wait，不是实际 GPU 执行交集。
raw CSV 保留该代理值，不能把它计作加速或与 GPU wait/Event 相加。

正常序列：
left GPU enqueue → left D2H wait 成功 → submit left post →
main 执行 right matcher（唯一 GPU workspace）→ wait left post →
right post 复用同一 CPU workspace → LR → ordered Depth → publish。

左 GPU 异常：尚未 submit post → OpenCL 作用域 guard 排空 →
原错误到 adapter processing_failures，当前帧无输出。
右 GPU 异常：左 post 已进入确定性门闩 → 右第 2 笔最终 read 注入失败 →
OpenCL guard 排空 → pipeline wait worker → adapter 记录一次失败 →
帧资源可销毁；后续合法帧恢复。
左 worker 异常：真实左 GPU 已完成 → 测试 worker 入口抛错 →
右 GPU 正常完成 → wait 重抛 worker 错误 → adapter 一次失败，无半帧输出。

临时 debug：
声明目标 vectors → 声明局部 ErrorDrain → 多笔 CL_FALSE →
enqueue/wait 失败 → guard clFinish 两队列 → vectors 析构 →
公开 API guard / Custom catch（此时仅作冗余外层保护）。
排空失败则记录原 OpenCL 错误与两个 finish 码并 exit 86；没有继续展开。

原始命令顺序、注入点、barrier 次数在 gpu-final 每 case stderr.log，
CPU worker 的门闩状态断言在 ai1_worker_lifetime。
gpu-final/*/metadata.json 的 wall_s 是专项进程总时长（包含初始化、打印及注入），
不是稳态 Processing、硬件 overlap 或性能收益。
P0–P3 golden35 输出原生 CSV 仅用于正常输出对照；没有 warmup/ABBA，
不得据此比较性能。本轮没有正式性能矩阵，也不重述独立 AI1 V2.3 收益。
