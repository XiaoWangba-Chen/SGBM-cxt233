# AI1 V2.4 安全审查

2026-11-29。独立分支 experiment/rk3576-v2.4-ai1-safety，工作树
/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai1-safety。
起点 ca92e15352be967508c3fc567cc737e8ebc4736d，原 V2.4 HEAD 相同且 clean。
V2.3 联合 3035646、独立 CPU-post 226c6f5 仅作参考，未整文件移植。
冻结提交完整 SHA 见 AI1_V24/FREEZE.json；源码/Kernel/构建/二进制指纹见
AI1_V24/results/fingerprints.json。

## 发现及修复

1. streaming debug 的 c16/s16/l16、c32/s32/l32/mins 在多次 CL_FALSE
read 中途失败后，会先于 CustomSgbm catch 析构。非流式 tmp16、paths、
run 的 decode 局部 tmp，以及 CustomSgbm 调用 debug_read_features 时的局部
ga/gb，也不能只靠外层 clFinish 证明安全。
新增 ErrorDrain：公开传输入口保护借用的调用者内存；局部读回在最内层容器
**声明之后**再声明 guard。异常展开先 guard 排空，再销毁目标，再离开 API，
随后才到 CustomSgbm 和 pipeline catch。正常路径不增加 clFinish，不改 GPU
算法、命令顺序、工作空间数量或输出数学。

2. drain_after_error 原来丢弃两队列 clFinish 返回值。现在分别取得并检查两者；
成功才释放残留 event、失效 feature 指针/token/minD、参数缓存和 allocation key。
清 key 可避免分配中途异常后误复用残缺 workspace。clear 同样失效 resident
状态，防止诊断 API 切换后保留已释放 feature 的缓存标志。

3. clFinish 失败时不能把设备对象称为可恢复。check 在抛出前记录原始
OpenCL 操作名和数值；drain 同时记录两队列失败码，fflush 后 _Exit(86)，
不继续异常展开、释放借用 Host 内存或处理下一帧。此为进程级 fail-stop，
并非设备恢复。若是正常析构触发失败，可能没有前置原始异常，但仍输出两队列码。
成功 drain 时原异常原样重抛，不被排空错误替换。没有设备重置、重试计算、
CPU fallback 或自动重新启动。

4. profile 逐个释放 event 后，原 vector 中仍保留旧句柄；后面的 profiling
查询失败会导致 drain 再释放此前已释放句柄。现将已释放项置 null，drain
跳过 null。增加“第 3 次 profiling 查询失败”用例，确保已释放过先前 event。

5. queue 切换时原本也忽略 clFinish 返回值，现在 check，并由入口 guard
处理异常。析构同样使用经过检查的排空。两实验开关默认关闭，产品 OpenCV
默认后端不变。FixedWorker 和 adapter 新增的门闩/观察点仅在测试可执行文件
定义 SGBM_AI1_SAFETY_TEST 时编译；生产二进制没有这些调用。

## 所有 CL_FALSE Host 指针账本

同一 matcher/OpenClSgm 只能串行调用；禁止并发 compute、configure 或销毁。
表中的 wait 均指成功的 clWaitForEvents（队列内最后命令）或 clFinish；
此实现使用 in-order queue。错误路径不把失败 wait 当作完成证明。

| 位置/传输 | Host 指针及所有者 | 正常最后使用边界 | 异常展开边界 |
|---|---|---|---|
| run_feature_generation source upload | left/right：调用者 cv::Mat/其连续灰度存储 | 函数末 wait | 入口 guard → 调用者离开作用域 |
| 同函数 feature debug read | natural/reversed.data：调用者 vector，两个 resize 在首次 read 之前 | 同一 wait 后才返回 | 入口 guard → 调用者 vector 析构 |
| prepare_device_features raw upload | left/right：调用者原图 | 函数末 wait | 入口 guard → 调用者资源 |
| run_with_gpu_features image upload | left/right：CustomSgbm SgmFeatures.raw_image_ 借用 rectified Mat；Mat 由 adapter 当前帧作用域持有 | debug tile wait 或末尾输出 wait；函数返回前全部完成 | 入口 guard，之后才 Custom catch 和 pipeline drain |
| streaming tile cost/sum/path read，narrow | c16/s16/l16.data：当前 tile 局部 vector | tile 内 wait，之后 copyRows | tile_drain → 所有 tile vector → 入口 guard |
| 同上，wide | c32/s32/l32.data：当前 tile 局部 vector | 同上 | 同上 |
| streaming tile minima read | mins.data：当前 tile 局部 vector | 同上 | 同上 |
| streaming/nonstream final disparity | disp.data：Custom compute 的调用者 Mat，adapter 左右各自独立 | 最终 wait 后才允许 Speckle | 入口 guard → Custom catch → pipeline 等左 worker → 帧 Mat 析构 |
| streaming/nonstream diagnostics WTA | diag->wta.data：调用者 SgmDiagnostics Mat | 紧接的 wait | 入口 guard → 调用者 diagnostics |
| GPU-features nonstream debug narrow decode | tmp16.data：debug block 局部 vector，串行 resize/读回/复制 | 每个 decode 的 wait | tmp_drain（paths 存在时 paths_drain 更内层先执行）→ tmp16 析构 |
| 同路径 wide debug cost/sum/minima | debug->cost/sum/minima.data：调用者 SgmDebug vector | 每次 decode/read 的 wait | 入口 guard（局部 guard 可先排空）→ 调用者 SgmDebug |
| 同路径 wide directions 临时数组 | paths.data：debug block 局部 vector | decode 的 wait 后才拆分到 directions | paths_drain → paths 析构 → tmp guard/入口 guard |
| debug_read_features | a/b.data：调用者 vector；包括 Custom 中 ga/gb | 函数内 wait | **该 API 自己的入口 guard** → Custom 局部 ga/gb 析构 → 外层 catch |
| run CPU-feature upload | a/b：CustomSgbm 拥有/借用的 SgmFeatures.planes_ | 输出 wait | 入口 guard → compute_prepared 调用者资源 |
| run 非 full sum read | host16_/host32_.data：OpenClSgm 成员 | 输出 wait 后才 CPU 消费 | 入口 guard；析构也先排空再销毁成员 |
| run narrow debug decode | tmp.data：decode lambda 局部 vector | decode 的 wait 后复制到 dst | lambda 内 tmp_drain → tmp 析构 → 入口 guard |
| run wide debug cost/sum/minima | SgmDebug 的对应 vector | 各自 wait | 入口 guard → 调用者 |
| run wide directions 临时数组 | paths.data：debug block 局部 vector | decode 的 wait | paths_drain → paths 析构 → 入口 guard |
| debug_wta output read | out.data：函数局部 Mat；best.data：调用者 Mat | 两笔读后的 wait | out_drain → out 析构 → API guard → 调用者 best |

debug_wta 的 scores 或转换后 v 上传使用 CL_TRUE，不属于 CL_FALSE 目标；
成功返回后上传源可销毁。OpenCL buffer/kernel 参数不借用局部 C++ 标量跨调用。
guard 本身不拥有 Host 内存，必须保留声明顺序；未来新增局部读回也必须遵守。

## overlap 的生命周期与共享状态

left matcher 成功完成 D2H 才 submit 左 post；左 matcher 异常没有 post。
主线程独占 shared matcher 和两个 queue，worker 不访问 matcher/缓存/最小视差。
右 matcher 异常经 OpenCL guard 排空 GPU 后，pipeline 仍 wait 左 worker，
保留最先发生的主线程异常。worker 异常经 wait 传回并使当前帧失败，不发布
半帧；下一次 submit 清除 worker error。

worker 捕获当前帧作用域中的 post closure，并在任务中取得左 Mat 的共享头；
pipeline 在任何返回/重抛前 join，因此 closure、阈值和帧 Mat 仍存活。
右输出为另一独立 Mat，专项断言其 data 不同。左/右 minD 固定成标量；
worker 仅写 profile.left.speckle_ms，主线程右 matcher 写 profile.right；
主线程在 wait 的 mutex/condition_variable 同步之后才汇总/发布 profile。

外部 post_workspace 只有一套：左 worker 完成后主线程才右 post。
Implementation 的 post_workspace 先声明、post_worker 后声明，逆序销毁先 join。
FixedWorker 已有 stopping && !pending 退出条件；本轮没有改变调度语义，
用测试门闩分别证明尚未 take 的 pending 和已执行 job 在析构时排空。
不支持并发 matcher、并发 configure，或 scheduler 仍在调用组件时直接销毁
adapter；调用者必须先 stop/join scheduler。

frame token 由已校验的递增 sequence 提供，只有同 token、反向图像指针及
不同 minD 才复用左右 feature。错误排空/缓冲 clear 后全部失效。
正常同 adapter 连续帧及故障后新帧均真实验证。
Adapter 的 calibration/config 在构造时固定，没有热分辨率接口；提交错误
shape 被拒绝，改变 shape/K/D/minD 通过重建完成。framework Stopped 状态不允许
再次 start，测试明确拒绝，随后新建 app/adapter 完成重复生命周期。

## 证据边界与阻断项

真实 RTX/Intel 命令 + 受控 API 返回值注入用于专项；CPU 调度/ASan/UBSan 单独标记，
没有 mock 冒充 GPU。借用 vector 的提前 delete 有测试二进制注册表直接检测，
不宣称其覆盖 OpenCV/驱动的所有分配或 DMA。
finish 失败注入是在真实 finish 已执行后返回合成失败码，仅验证 fail-stop
策略，**不证明真实设备丢失或驱动卡死可以排空**；未拔设备、改驱动或安全设置。
clFinish 若永不返回仍需进程外 watchdog，专项 runner 有超时杀进程。
未知/失败排空场景禁止复用进程；本轮不支持“设备故障后继续服务”。

未发现本轮覆盖路径中的悬空指针、workspace 竞态或错误后静默继续。
这不是完整 GPU_ACCEPTANCE；完整中间量/边界矩阵、原 V2.3 独立二进制交叉验收、
producer 与资源/性能仍由 AI2 完成，完整门禁前不推荐开启 overlap。
没有算法优化、Kernel 改动、新 GPU workspace、多帧流水或每帧线程。
