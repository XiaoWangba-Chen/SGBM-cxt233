# RK3576后续测试计划（本轮不执行）

## 硬件依据与V23计划修正

历史cpuinfo为4×A53+4×A72，OpenCL Mali-G52 r1p0/3CU，设备CL3.0/C3.0，kernel maxWG384、preferred multiple8、Local32KiB且typeGLOBAL。瑞芯微官方产品页支持CPU/GPU型号。kernel以CL1.2兼容源码构建不代表驱动仅C1.2。8是建议倍数，不能写“单Mali warp”已证明；private_mem0不是无spill证据；128bit向量源码不能当物理执行宽度；实际LPDDR型号与频率另采集。去掉V23“private_mem必须0”的硬门槛，用正确性、可用workgroup限制与实测决定。

## 板端隔离与基线

以后由用户开启板端阶段时，独立目录rk3576-v2.4-pipeline及build/results，不覆盖历史目录。保存源码commit/dirty状态、完整build flags、编译器/OpenCV build info、二进制和输入SHA256。先重新构建715c4d0 GPU V2.0，证明源码/二进制映射；不要求复刻1931.524ms。全局flock /tmp/rk3576-sgbm-benchmark.lock，同锁检查竞争进程、温度、CPU/GPU/DMC频率及governor。无锁频时ABBA并连续遥测，不关闭热保护。

OpenCV SGBM NEON先比较1/2/4线程，明确左右串行；自研NEON串行及左右并行。公共大核affinity4-7，必要时额外记录全核配置，不把历史无affinity2T与当前4T直接当优化收益。保存dispatch neon=1及NEON单元测试。算法参数/ROI/校正/LR/Depth/数据集固定。

核心对照：OpenCV NEON、自研NEON、重建GPU V2.0、GPU V2.3、GPU V2.4 P1（仅Speckle）、GPU V2.4 P3（含overlap），额外P2用于正交归因。J8全融合低内存、J5分组低CPU、SUB16保守、无BIDIR的Mode4均保留。先T32/Ring1短筛，胜者再Ring0/1和T16/32/64，不跑全笛卡尔积。

## 门禁与验收

依次执行CPU/NEON CTest、2200 Speckle、OpenCL feature/cost/WTA、中间状态合成边界、buffer回退/队列切换、hover35连续两轮140黄金文件对比及哈希不变。右GPU异常后左worker必须drain；静态资源查询只作提示，若可用则补Mali编译资源/系统追踪，不把private_mem当寄存器数。

正确性通过后5+20→5+70→50+525 ABBA，Profile0主验收、Profile1单独诊断。记录CPU核时/user/system、处理Mean/P50/P95/P99、左右Speckle、actual buffer/launch、Host wait/worker wait、RSS/PSS、温度频率与进出帧计数。实际GPU重叠需时钟相关性证据，host_overlap仅代理。

固定输入5/10/15/20 FPS先作为探索；使用独立producer，记录单pending替换和帧年龄，不使用串行paced回放冒充产品验收。最后分VIO单独、深度单独、VIO+深度、VIO+深度+导航，比较VIO延迟、深度新鲜度/输出FPS、CPU核时、内存竞争、丢帧与热稳态。只有板端真实数据决定最终默认配置；本轮不作任何板端毫秒预测或产品默认切换。

## GPU环境复查更新（2026-11-29）

当前具备源码候选、历史基线和板测计划，但尚未达到完成桌面GPU验收后冻结候选的条件。缺口包括GPU故障/生命周期验证、V24消融与资源实测、设备/Host时间线相关性以及独立producer。环境故障已定位到当前沙箱/dev设备暴露，不能以此推断RK3576兼容性。仍不连接板端、不执行SSH；不新建V2.5或开展桌面大规模独立算法优化。
