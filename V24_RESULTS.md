# V2.4 GPU验收补全：当前状态

2026-11-29再次检查。原实现基点41f375b，继续使用experiment/rk3576-v2.4-pipeline原工作树；本轮不开发算法优化、不创建V2.5、不重跑CPU实验、不连接RK3576、不执行SSH。两个实验开关仍默认关闭，产品默认OpenCV及历史工作树未改。

## 宿主机回传进展与中断恢复

宿主终端host-gpu-20261129-154848.json实际枚举到RTX4060和Intel UHD，三个Loader路径均返回0、2个平台，PID1为systemd，GPU设备节点齐全。这证实宿主GPU环境可用，而本会话设备不可见来自沙箱隔离；无需据此重装驱动。下面的沙箱诊断段落保留为来源记录，不代表宿主机仍然失败。

宿主已有真实结果：RTX feature_correctness通过（约4.63秒），wta_correctness通过（约0.26秒）；第三项opencl_correctness --synthetic-only在约2.38秒时被Ctrl-C中断。后者没有完成metadata/PASS，不能作为算法失败，也不能当通过。原process.time虽出现Exit status0，前面明确写terminated by signal2，应以完整状态和原始信号记录判断。原始目录不改动，完整矩阵与GPU_ACCEPTANCE均尚未完成。

已补runner进度：LOCK/START/PASSED/INTERRUPTED和每10秒RUNNING摘要；Ctrl-C保存metadata/telemetry并清理整组子进程，退出130而不是输出冗长traceback。--resume仅用于verify，匹配命令/配置/benchmark和目标二进制身份才跳过成功项。两个旧成功记录缺目标hash，额外核对原源码指纹和目标mtime早于完成记录；不升级成完整验收。中断/不匹配记录移动到runs-interrupted保留，再重试；正式性能不允许断点拼接。

在宿主终端继续：
```bash
cd /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-pipeline
python3 -u v2.4-tools/run_v24.py verify --devices RTX Intel --affinity 0-11 --resume
```

也可运行host_gpu_check.sh --resume，先复查设备再恢复。无需重编译、删除结果目录或重跑CPU实验。本次只修改runner控制和报告，算法与二进制未改；用小型进程测试了跳过、归档、超时和Ctrl-C清理，未在沙箱启动SGBM/GPU工作负载。常规矩阵完成后仍仅生成GPU_VERIFY_MATRIX.json；完整故障/生命周期验收缺口保持，未放行正式性能。

## 本轮阻塞结论

当前可用执行环境仍无法访问GPU，未启动verify、screen、formal、final或paced，不生成GPU_ACCEPTANCE.json。原因已进一步定位为当前执行沙箱中的设备节点隔离：

- PID1为codex-linux-san，uid/gid map均为`1000 0 1`，有效组为1000与65534；NoNewPrivs=1、Seccomp=2。
- mountinfo显示原/dev devtmpfs之上挂载了新的/dev tmpfs；当前没有/dev/dri及/dev/nvidia*。这是ENOENT，不是对可见设备节点open时的EACCES，不能靠本轮修改chmod/用户组解决。
- 内核/sysfs仍能看到i915、nvidia驱动绑定，以及renderD128(226:128)/renderD129(226:129)；/proc/driver/nvidia报告RTX4060 Laptop、NVIDIA570.211.01。驱动已加载不等于宿主机用户态GPU完整可用，仍须宿主终端复核。
- Intel/NVIDIA ICD文件和动态库存在，ldd未发现missing依赖。默认、系统绝对路径及CUDA11.8路径三种OpenCL Loader只读枚举全部为-1001/0平台；目前没有证据支持优先重装驱动或改ICD。
- V2.3成功日志同为Linux6.8.0-149、RTX驱动570.211.01，Intel OpenCL NEO25.18.33578。当前关键可见差异是执行命名空间与/dev内容；没有历史沙箱mount快照，不能声称已证明过去也在同一沙箱中运行。

证据：v2.4-tools/results/gpu-environment-check/sandbox-20261129.json。诊断仅查询系统、动态库和平台/设备枚举，没有GPU Kernel工作负载，没有安装软件、调整权限、创建设备节点、关闭安全机制或修改系统环境。没有可用的宿主机执行入口可供本会话独立确认nvidia-smi健康，不能把内核侧可见包装成宿主实测。

## 七个问题的回答

| 问题 | 当前证据与结论 |
|---|---|
| 1. Speckle合入联合版本实际降低多少耗时 | 尚无V24联合GPU实测，无法给出毫秒数；AI1独立历史12.441→10.004ms不是联合收益。 |
| 2. CPU/GPU overlap实际降低多少耗时 | 未测；host_overlap_ms仅Host调用窗口代理，不能替代真实GPU执行重叠。 |
| 3. 联合后是否产生额外资源竞争 | 未知；Intel共享带宽、CPU核时和尾延迟尚无P0–P3数据，保留负收益可能。 |
| 4. RTX与Intel最优配置是否不同 | V24未决；历史RTX J8/T64较快，Intel J5较低CPU核时是候选依据，不是当前最优验收。 |
| 5. CPU核时、内存和P99是否改善 | 尚未得到V24 GPU配对实测。byte visited理论少1.419MiB，不等于RSS/PSS实测改善。 |
| 6. 当前完整流水线最大剩余瓶颈 | V24不能重新排名。历史V23 RTX/T32为Speckle与水平SGM各约12.3ms，Intel为BT/Block合计约230.55ms；硬件原因未确证。 |
| 7. 是否具备RK3576实机验证条件 | 具备源码候选、历史基线及计划；尚不具备“已完成桌面GPU验收后冻结”的进入条件。缺GPU故障/生命周期验收、可靠时间线、P0–P3资源实测及独立producer验证。 |

RK3576仅保留核查后的历史值：OpenCV NEON2T无绑核，Mean566.769/P50583.715/P95615.591/P99629.980ms、CPU1106.190ms/帧；自研NEON Mean872.995ms、CPU1708.051ms/帧；GPU V2.0预览Mean1931.524ms、CPU71.147ms/帧。OpenCV2T不是性能极限，GPU历史源码/二进制映射待重建证明。未做桌面倍率外推。

## 宿主机执行与验收范围

在本机普通宿主终端执行（不是本会话隔离终端）：

```bash
bash /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-pipeline/v2.4-tools/host_gpu_check.sh
```

脚本先保存nvidia-smi、clinfo、设备节点、Loader枚举等只读诊断到独立时间戳JSON；必须实际枚举到RTX4060和Intel UHD才继续。若仍不可见立即退出，不启动SGBM实验。默认CPU affinity0-11，先用taskset验证；宿主可通过SGBM_TEST_AFFINITY统一指定同一可用集合，不能在各A/B间变动。若已存在同名试验目录，runner拒绝覆盖，保留失败记录后另行安排恢复。

随后执行的真实命令为：
```bash
cd /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-pipeline
python3 v2.4-tools/run_v24.py verify --devices RTX Intel --affinity 0-11
```

runner内部独占/tmp/sgbm-local-benchmark.lock，不能再在外层套相同flock导致自锁。此命令只运行既有GPU正确性矩阵。审查发现既有脚本未完成GPU故障注入、GPU适配器worker异常、overlap适配器分辨率/生命周期变化及独立原V23二进制对照；因此本轮收紧脚本，矩阵通过只写GPU_VERIFY_MATRIX.json（full_acceptance=false），不再自动签发完整GPU_ACCEPTANCE.json。已有CPU异常测试不能代替GPU异常验收，禁止手工生成/复制完整验收文件。

这些缺口在GPU可见后补齐并保存真实证据，才可生成完整验收标记，然后按screen(5+20)、formal(5+70)、final(50+525 ABBA)推进。当前性能入口同时拒绝旧的不完整标记；尚未开展性能验收。actual_gpu_overlap_ms仍为null，可靠GPU/Host时钟对齐及独立producer仍未实现/验证，不能把paced当真实固定频率输入。

## 本轮修改与保留

只新增可重复只读环境诊断/宿主运行脚本，收紧验收标记范围并更新既有报告；算法源码、编译目标、二进制、历史实验结果及既有CPU测试结果保持不变。仅对新增Python/Bash工具做语法和门禁schema检查，未重跑SGBM CPU实验。V2.4没有完成GPU验收，也没有冻结“有效最优配置”。
