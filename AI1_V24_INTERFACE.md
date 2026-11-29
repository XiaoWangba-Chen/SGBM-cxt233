# AI1 专项接口

仅新测试可执行文件启用 SGBM_AI1_SAFETY_TEST。custom_benchmark/custom_sgbm
不定义该宏。测试 seam 不读取环境，不存在生产运行时启用方式。

| 事件 | 定义与计数 |
|---|---|
| ai1_worker_before_take | 固定线程刚启动、获取 worker mutex 之前调用一次；测试可门闩阻止首次 take，submit/pending/退出逻辑不变 |
| ai1_worker_stopping | 析构已在 mutex 内置 stopping=true、释放 mutex 后调用一次；尚未 notify/join。用于证明 pending 状态下进入析构 |
| ai1_before_left_post | adapter 左 post job 已开始、复制左 Mat header 和执行 workspace.prepare 之前调用一次；posts 累加；可注入一次 worker 异常 |
| ai1_after_left_post | 左 prepare/apply/计时正常完成后调用一次；post_ends 累加；抛错 job 不计完成 |

没有 pending 替换观测接口；本轮不改变或测试 producer 的覆盖口径。
上述 posts/post_ends 是 worker job 进入/正常完成数，不是 adapter accepted/
produced/dropped 计数，不可合并到产品调度统计。

GNU --wrap 位于 ai1_gpu_safety/ai1_adapter_safety：
read/write/flush/wait 返回值可在第 N 次调用前注入；成功命令传到真实 ICD。
每个 case 显式 reset，且验证 injections==1，防止 unrelated 错误冒充命中。
profile 第 3 次查询注入，覆盖部分释放后的清理。
finish 先执行真实 finish，再返回合成失败，只验证 exit 86 策略。
正常成功 wait/finish 清除测试 borrowed-pointer 注册表；注册中的 vector data
被 operator delete 提前释放则 abort。注册表不追踪驱动内部资源或所有 Mat 分配。

adapter-right 第 2 笔最终 read 失败前，包装器等待左 worker 进入门闩并释放；
pipeline 返回后必须 post_ends==1，且只记录一次 processing_failure。
adapter-worker 在真实 GPU 计算完成后、真实固定 worker 上抛出，要求无输出、
processing_failures+1；后续合法帧精确比较左右 Q4、LR decision、Depth ordered
float bytes 与 counts。

runner 内部独占 /tmp/sgbm-local-benchmark.lock，禁止再套外层同锁。
直接执行 GPU 测试 exe 时必须自行套 flock；推荐统一使用 runner。
每个新 --out 必须不存在，拒绝覆盖；单个子进程 timeout=120s，10s 进度，
原 stdout/stderr、command、env、exit code、二进制 SHA256 全部保存。
没有 GPU 时终止 GPU phase，不做 CPU fallback。
