# V2.4 全局审计（优化代码修改前）

2026-11-29。本次只读核查历史工作树、源码、原始日志与 CSV；未连接板端。统计脚本与完整容量/阶段/分位数记录见 V24_AUDIT_DATA.json，线性插值分位数 q=(n-1)p。实验 CSV 中的非数据前导行已剔除。Device Buffer 对共享 matcher 取左右最大值，不求和；时间阶段可按每帧左右之和求分位数。

## 源码关系

- `sgbm-benchmark-v2.0`：`d168b8c6d0c12a1af6f4a22893745ca28e411810`；分支 `experiment/rk3576-v2.0`；状态：M CORRECTNESS.md
 M NEXT_STEP.md
 M RESULTS.md
 m next-20261123/source
?? FIXED_FPS.md
?? MEMORY_PROFILE.md
?? RK3576_ENV.md
?? RK3576_PORTING.md
?? STABILITY.md
?? TILE_WG_TUNING.md
?? V2.0_PLAN.md
?? collect_rk3576_environment.sh
?? experiment-archive/
?? results-v2.0/
?? v1.4/
?? v1.5/
?? v1.6-1.7/
?? v2.0-tools/。
- `sgbm-benchmark-v2.0-baseline`：`715c4d088d74fdf4f517bbaec4b44599c0e2bacb`；分支 `experiment/rk3576-v2.0-baseline`；状态：clean。
- `sgbm-benchmark-v2.1-cost-wta`：`1da697eb92234451a356d8dbe43785455ed0d0d5`；分支 `experiment/rk3576-v2.1-cost-wta`；状态：clean。
- `sgbm-benchmark-v2.1-cost-wta-old`：`d168b8c6d0c12a1af6f4a22893745ca28e411810`；分支 ``；状态：clean。
- `sgbm-benchmark-v2.1-sgm-path`：`ca3ea7b3aabb96e1f8c44fe1fbab87110ba2d449`；分支 `experiment/rk3576-v2.1-sgm-path`；状态：clean。
- `sgbm-benchmark-v2.2-cost-memory`：`b05b1bd86524253db01a9b1364145f90c72aa85d`；分支 `experiment/rk3576-v2.2-cost-memory`；状态：clean。
- `sgbm-benchmark-v2.2-sgm-fusion`：`db829ff5c9921f6718b6f6385c2c02e803e6d5ac`；分支 `experiment/rk3576-v2.2-sgm-fusion`；状态：clean。
- `sgbm-benchmark-v2.2-sgm-path`：`3a3d8534d462b49f149abb5a2175a28a3e0e6b2f`；分支 `experiment/rk3576-v2.2-sgm-path`；状态：clean。
- `sgbm-benchmark-v2.3-ai1-ready`：`b05b1bd86524253db01a9b1364145f90c72aa85d`；分支 `experiment/rk3576-v2.3-ai1-ready`；状态：clean。
- `sgbm-benchmark-v2.3-cpu-post`：`226c6f50bf4f6a662bee1922762a2dfbb2d68c92`；分支 `experiment/rk3576-v2.3-cpu-post`；状态：clean。
- `sgbm-benchmark-v2.3-integrated`：`3035646ed035f3601e59a4f30abcaf7a8f53329f`；分支 `experiment/rk3576-v2.3-integrated`；状态：clean。

联合 HEAD 确为 3035646，集成提交 f89bcbb 的双亲来自 AI2 db829ff 与 AI1 b05b1bd，共同基线 715c4d0。AI1 cpu-post 226c6f5 从 b05b1bd 派生，缺少 AI2 Mode4、BIDIR、融合 WTA、fast queue、实际 scratch 消费关系守护。不能用其整个 cpp 覆盖联合版本。

Speckle 仅移植 helper、byte visited 成员、调用/容量统计、开关和测试。其新增成员改变 CustomSgbm 布局，所有目标必须干净构建。AI1_V23_READY.md、AI1_V23_BUFFER_AUDIT.md 在 cpu-post 根目录不存在；已有四份 AI1_V23 报告存在。V2.0 原工作树已有修改和未跟踪文件，必须保留。

## 数据核查

六份汇总 JSON 与 experiment-build 中同名文件逐字节一致（完整 SHA256 见数据附件），只统计一份。各组有可解析逐帧 CSV；复算 Processing Mean/P50/P95/P99 与 JSON 差值最大低于 2e-12 ms。RTX J8 T32 两次均值 40.706/40.570 ms，合并等样本均值40.638 ms；T64 35.030 ms。Intel J5 408.076 ms、CPU172.893 ms；J8 410.232 ms、CPU205.833 ms。70帧与525帧分别保留，不做同一受控实验的收益估计。35个输入重复回放，不是525个独立场景。

Profile=0 快队列事件未采集，JSON null 的处理正确；原始 CSV 仍含0占位，分析必须参考 events_profiled。OpenCV Speckle内部时间、各自研 CPU 未开计时的阶段同样不能按0解释。GPU wait 包含 Kernel 执行，不能与 Event 相加。现有 timeline 是左右各自 span 的和，不包含两侧之间 CPU Speckle；它不能直接测得跨侧GPU空闲窗口或重叠时间。post_ms 包含初始化/采样等开销，并不严格等于 lr_ms+depth_ms。阶段时钟调用也多于报告所称每帧5次；未做微基准不能断言总开销小于0.0002ms。

遥测主要是运行前后采样，并未连续证明整轮锁频。Intel 短筛波动明显，PL1是可能因素；无完整功耗/节流时间序列不能把所有波动确定归因于PL1。锁工具只检查有限名称的进程，不能证明不存在其他GPU负载。正式V2.4须补进程、设备及周期遥测。Intel最终组不是全套ABBA，J5/J8约2ms差异不可解读为稳定延迟优胜；J5较低CPU核时值得保留验证。

## 执行路径与已完成优化

opencl_sgm.cpp 在分配前调用 resolve_fusion_strategy，并依据实际 BT融合、水平Mode/BIDIR及fmode=2摘要消费者决定 scratch。J8实际 bt_fusion=16、slide_y=4、BIDIR=1、fmode=1、fast_q=1，独立WTA不运行；AI1 coop WTA设置存在不代表执行。J5 fmode=2，必须保留scratch；不要削弱守护。T32双侧156 launch，T64 84。现有Buffer账本与实际计数一致，T16/R1=14.470、T32/R0=19.180、T32/R1=19.852、T64/R1=30.618 MiB。

Raw中间写读消除、垂直滑窗、SGM寄存器前驱、减少barrier、BIDIR、rolling min、SGM/WTA融合、host参数缓存、快队列及event依赖缩减均已在联合路径实现。保留历史失败记录，不重跑直接/Local Tile融合、transpose、top-four和大规模WG矩阵。BT register X16增加halo计算是源码操作数模型；减少访存不等于测得DRAM字节流量。

## 报告需修正的结论

- RK3576 A72/A53、G52描述获得历史原始记录和官方资料支持；OpenCL探针报告C3.0，现有V23板测计划写C1.2是混淆源码编译目标与设备能力。preferred_multiple=8是被查询kernel的建议倍数，不证明物理8-wide warp；private_mem=0不能证明无spill。Local type=2为GLOBAL，不能当32KiB专用片上SRAM。
- 没有内存控制器计数器，不能断言唯一DRAM瓶颈或已证明拥塞解除。显式H2D/D2H历史0.866ms，确非优先优化方向；中间Buffer访问是合理研究方向。
- V23_OPENCV_COMPARISON 的“OpenCV仅水平[-1,0,1]、自研特征约复杂2倍、更抗光照、更严格精度”缺少对应OpenCV版本源码及质量实验支持，不接受。特征平面数不等于算法质量或精确算术量比例。OpenCV 3WAY与自研三路径不等价，独立reference只验证优化等价性。
- 固定FPS main在每次提交后阻塞等待，且迟到1ms就跳过输入；这是串行paced replay。无法验证实际异步pending替换、输入新鲜度和队列积压，需要独立producer测试，记录供给/接受/替换/产出。
- 原Q4_DIR遇缺失黄金会创建文件，验收前须检查140文件齐全、运行前后哈希不变，避免自我生成假通过。
- GPU源码仍执行CPU ring/vertical/raw/labels等分配与初始化。容量为数MiB数量级，不足解释291MiBRSS。驱动/运行时/输入预加载/栈等需smaps实测，RSS不能和Device Buffer简单相加。

## 产品与benchmark边界

产品 ACE27-UAV/src/sensor/stereo_depth_adapter.cpp 当前只走OpenCV左右串行；benchmark v1.5/source有独立Custom/OpenCL和profile实现，CMake直接编译实验适配器。二者均有单pending及输出consumer，不能将回放main等同无人机输入调度。产品默认后端及VIO/导航接口本轮保持不变。产品pending策略需后续真实多模块联合验收。

## 当前优化决策

RTX J7 T32：Speckle约12.33ms，与水平SGM约12.33ms并列，后处理值得集成；Intel BT/Block约229ms占56%，Speckle仅约3%。先做独立可关的Speckle，再做单GPU workspace、单常驻worker、单帧在途重叠。重叠最多隐藏左侧Speckle，并不消除CPU工作量；不能从理论上界许诺实测收益。正确性门禁通过后才跑P0/P1/P2/P3。最后根据内存证据再决定惰性CPU工作空间，不盲改所有模块。

缺失：当前板端复测、V2.0二进制与冻结源码可证明映射、真实深度参考、连续功耗/带宽/寄存器资源报告、产品最终更新频率、VIO+导航并行数据。上述缺失不以桌面倍率补造。

## 后续核验补记

全部109组历史记录（V23 106组、RK历史3组）均找到原始CSV并复算，无缺失。AI1独立Speckle ABBA重算每版本1050帧：原Speckle12.440534ms、Processing119.062181ms、CPU122.641971ms；候选10.004131/116.459448/120.073101ms，与报告一致，但不是联合V2.4测量。

已查询[OpenCV 4.5.4官方源码](https://github.com/opencv/opencv/blob/4.5.4/modules/calib3d/src/stereosgbm.cpp)：calcPixelCostBT也使用上下行加权的水平梯度及灰度，并分别构造BT插值区间。故V23“OpenCV仅[-1,0,1]、自研计算约2倍”的主要依据不成立。两者仍有边界范围、条带、内部左右检查、整型与唯一性等语义差别，不宣称完全等价或谁更精确。官方源码未单独证明发行版二进制没有补丁，板端复现时需保存发行包版本/补丁清单。

V24 实际构建环境与历史RTX主机设备可见性不同：无/dev/dri和/dev/nvidia0，nvidia-smi失败，OpenCL正确性程序报platform count:-1001。当前可完成CPU和源码验证，GPU验收、性能消融、GPU进程RSS/PSS均受阻。未修改产品及历史工作树内容。
