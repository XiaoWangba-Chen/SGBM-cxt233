# AI1 V2.4 专项正确性

最终证据目录 AI1_V24/results/gpu-final，51/51 进程结果符合预期：
设备枚举 1 + 每设备 17 个底层 case、4 个 adapter case、4 个黄金 case。
fatal-drain 的预期值是 exit 86，不能写成“恢复成功”。
RTX4060 Laptop / NVIDIA 570.211.01、Intel UHD / NEO 25.18.33578，
实际选择设备和 kernel 限制保存在各 stderr.log。所有 GPU 测试由 runner 内部
flock 独占 /tmp/sgbm-local-benchmark.lock；无 SSH、驱动/权限修改或 CPU fallback。

## 构建与 CPU

最终源干净构建 Release、-O1 ASan+UBSan 的全部默认目标，另外构建
EXCLUDE_FROM_ALL 的 sgm_micro（其直接编译 OpenClSgm，不能遗漏）。
未使用旧工作树对象。完整日志分别为 build-release.log、build-asan.log 和
build-*-micro.log，编译器/链接参数及二进制指纹在 fingerprints.json。

Release、ASan+UBSan 均在 V24_SPECKLE_OPT=0/1 下 CTest 4/4：
- custom_reference_equivalence：536 reference/intermediate cases。
- speckle_equivalence：2200 cases、5113291 pixels、0 mismatch；
  含负 minD/invalid、threshold 边界、非连续 ROI、窄图、变尺寸及 workspace 切换。
- single_frame_pipeline：80 对 CPU/reference 左右 Q4 exact；顺序、右异常 drain、
  worker 异常后复用和析构排空。
- ai1_worker_lifetime：确定性 gate 证明 pending 尚未 take 就进入 stopping 的析构
  仍完成 job；运行中的 job 未释放 gate 时析构不能返回；left_match 异常不 submit post。

ASAN_OPTIONS=detect_leaks=0，UBSAN_OPTIONS=halt_on_error=1。
这是 CPU 内存/UB 验证，不是 GPU 驱动泄漏或 GPU DMA 的 sanitizer 证明。
完整 CTest detail 原始输出保留于两个最终 CPU 目录 ctest-opt1/ctest-detail.log。

## 真实 GPU + 可控注入

以下每项 RTX、Intel 均 PASS，逐项实际 rc、命令、env、exe SHA256 见
gpu-final/results.json 和 results.csv；每个 case 原始 stdout.log/stderr.log/
metadata.json 独立保留。

| case | 检查 |
|---|---|
| upload2 | 第一笔 CL_FALSE H2D 成功后，第二笔 write 在 enqueue 前返回 -5；排空后不同内容/同地址同 token 的恢复帧与 reference exact |
| read2 / read2-wide | 第一笔 tile debug D2H 成功后，第二笔 read enqueue 返回 -5；narrow/wide 局部 vector 在排空前不得 delete |
| flush | 第一 tile flush 返回 -5，前面的真实上传/命令已入队；排空后恢复 exact |
| wait | tile 内四笔 debug read 后 wait 返回 -5，局部容器 guard 先排空 |
| fast-wait | 无 debug、Profile0 的 fast queue 最终输出 wait 返回 -5，恢复 exact |
| nonstream-wait2 | GPU-features 非流式 debug 的局部 tmp16 读回 wait 失败 |
| host-wait2 | CPU-features run 的 lambda 局部 tmp 读回 wait 失败 |
| nonstream-paths-wide / host-paths-wide | wide debug 的局部 paths 在第 4 次 wait 失败时保持存活 |
| feature-read2 / feature-wait | 独立 feature API 的第二笔 D2H enqueue / 最终 wait 失败；公开入口自行排空 |
| debug-features-read2 | resident debug API 的第二笔 D2H enqueue 失败；入口 guard 在调用者 vector 析构前执行 |
| debug-wta-wait | 诊断函数局部 out Mat 的两笔输出 read 后 wait 失败；out guard 先排空 |
| profile | 第 3 次 profiling 查询失败，前一个 event 已释放；清理不 double-release，恢复 exact |
| shape-cache | 单 matcher 串行处理 8 帧变尺寸随机输入，逐帧与独立 reference Q4 exact |
| fatal-drain | 真实最终 wait 前注入错误，再在真实 finish 后返回合成失败；原 wait=-5、两队列 finish=-5 均记录，进程 exit86，不继续下一帧 |

底层传输合成用例固定随机种子，通常 W176/H15/D128/K5/P1=200/P2=800、
tile3；shape-cache W176/177、H9/10/11，wide case P2=40000。
这些是为局部目标/窄宽类型可定位而设的边界用例，不冒充 hover35 产品场景。
恢复计算保持各自用例配置，成功后与独立 reference 逐像素比较。
feature/diagnostic 用例恢复后只检查 API 完成和尺寸，不宣称其 recovery 输出
是完整 SGBM/Depth 等价验收；正常最终语义由黄金 case 证明。
fault wrapper 验证恰好一次注入，命令成功部分确实调用真实 ICD；没有 mock GPU。

## 真实 GPU adapter

adapter-left：第二笔左 H2D 返回 -5；posts=0，processing_failures=1，
失败帧无发布。adapter-right：左 post 已进入门闩、右最终 read 返回 -5，
主线程先排空 GPU、pipeline 再排空左 post；返回时 posts=post_ends=1，
只计一次处理失败且无半帧输出。
adapter-worker：真实左 GPU 已返回后，在实际常驻 worker 上抛错；
右 GPU 正常完成，wait 将原错误传回 adapter，processing_failures+1。
以上三者 frame1 为健康对照、frame2 注入、frame3/4 恢复；
恢复左右 Q4、LR decision、Depth 三计数与有序 3-float 字节完全一致。

adapter-lifecycle：每个 adapter 连续 4 帧，三次新建/start/stop/join/销毁；
cycle0 标准 816x608/D128/K5/minD0；
cycle1 重建为 minD16（右 -144）；
cycle2 按既有 calibration(0.5) 接口重建 408x304/D64/K3。
每周期拒绝不匹配 shape。停止后再次 start 被框架拒绝，重复 stop/join 合法；
不把框架不支持的热启动或热分辨率变更强加到产品。
pending/running worker 的析构确定性测试是 CPU 调度证据，未标作真实 GPU
adapter 在任意并发析构下安全；调用者须先停止/join scheduler。

## P0/P1/P2/P3 正常最终输出

RTX/Intel 每设备四组均为 hover35 35 帧、Profile0、4 OpenCV threads：
816x608/D128/K5/P1=200/P2=800，左右 minD0/-128，Speckle100/2、
LR1.5/sample4，其余 Depth/ROI/校正沿用原配置。
P0=(opt0,overlap0)、P1=(1,0)、P2=(0,1)、P3=(1,1)，同一个生产二进制，
独立比较左右 Q4、LR decision、7 counts、ordered Depth floats，全部 exact。
这是正确性对照，不是正式性能矩阵。

黄金来自已有 V2.3 integrated depth-golden-scalar。
运行前要求完整且仅 140 文件，与冻结 V2.4 已有 golden-integrity.json 的 before
字典逐文件 SHA256 相同，缺失/身份不一致就拒绝运行，不补生成。
gpu-final/golden-before.json 与 golden-integrity.json 记录身份及前后不变。
黄金未复制/生成/修改。

## 保留及限制

gpu-attempt1 保留第一次试跑；nonstream-wait2 使用 Streaming + tile0 被合法
构造拒绝，属于测试设置错误，已改为既有 OpenClSgmWtaGpuFeatures 非流式入口。
初次 adapter test 编译错误为 namespace 定义缺少声明，失败构建日志保留；
最终两套 clean build 和最终测试均通过。
gpu-attempt2 为补强前的完整通过记录，不能与 final 混成同一二进制证据。

专项中没有持续正确性失败或已知生命周期阻断；未测试任意真实设备故障恢复、
驱动内部竞态、并发 configure/matcher/销毁、所有GPU中间量组合。
排空无法证明成功时必须 fail-stop，绝不能继续服务。
两开关默认0；完整 GPU_ACCEPTANCE 仍未完成，未生成或复制该标记。
完整矩阵、正式性能/资源/producer 以及原 V2.3 独立二进制对照由 AI2 负责。
