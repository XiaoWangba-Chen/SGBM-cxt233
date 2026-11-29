# V2.4 正确性状态

## 本轮通过

- Release干净构建全部目标。
- V24_SPECKLE_OPT=0和1分别CTest 3/3通过：custom_reference_equivalence、speckle_equivalence、single_frame_pipeline。
- Speckle独立2200组、5113291像素：0 mismatch；原FIFO、byte helper、抽取后的baseline/optimized workspace对比，含阈值边界、负minD、invalid、非连续ROI、窄图、变尺寸和工作空间复用。
- 三项完整CPU测试以-O1 -fsanitize=address,undefined -fno-omit-frame-pointer重建，ASAN_OPTIONS=detect_leaks=0，3/3通过；不是GPU驱动泄漏验收。
- CPU AVX2适配器opt0/opt1分别hover35：左右Q4、LR decision、Depth有序float和7计数全部匹配既有140文件。运行前后SHA256一致，未生成缺失黄金。对应golden-integrity.json含二进制SHA256。
- 管线80对CPU/reference输出精确；确定性顺序、右异常drain、worker异常恢复及析构排空通过。

## 未通过门禁的范围（尚未测试）

RTX/Intel V24 OpenCL合成边界、中间状态、buffer切换、GPU hover35以及实际overlap路径均未完成。真实尝试失败为OpenCL SGM platform count:-1001；/dev/dri与/dev/nvidia0不可见。本轮不得以V23历史GPU结果或CPU测试替代验收，不进入正式性能测试。

脚本v2.4-tools/run_v24.py verify要求完整既有黄金，执行feature/WTA/cost/buffer、44组合成与全hover35中间量及各P0–P3、Profile0/1、连续70帧黄金对比；这些仅覆盖既有GPU矩阵，不构成用户本轮要求的完整故障/生命周期验收。按本轮收紧后的脚本，矩阵通过仅保存GPU_VERIFY_MATRIX.json（绑定二进制SHA256及设备、full_acceptance=false），不生成GPU_ACCEPTANCE.json；性能入口拒绝不完整标记。

日志在experiment-build/v2.4-results/correctness；交付包附文本日志和哈希清单。CPU测试不代表真实深度准确性；没有真实深度黄金，本轮只证明实现等价。

## GPU环境复查与验收缺口（2026-11-29）

本轮没有重复上述CPU测试，也没有在无GPU条件下启动既有verify。三种OpenCL Loader均枚举-1001；内核可见RTX4060/570.211.01与DRM节点，但/dev被沙箱tmpfs覆盖、设备节点不存在。精确诊断与宿主命令见V24_RESULTS.md。

现有verify覆盖P0–P3、Profile0/1、hover35连续70帧、合成边界与独立buffer切换工具。尚缺GPU入队/读回故障注入及drain、真实GPU适配器worker异常、同一overlap适配器的分辨率/生命周期切换、独立V23二进制交叉核验。合成用例分别创建matcher不等于同一adapter动态改分辨率；多进程跑P2/P3不等于进程内反复启动关闭overlap。未实现的case不能标为PASS。

GPU_ACCEPTANCE.json必须由补齐后的完整验证流程根据真实结果生成。本轮未生成任何GPU矩阵或完整验收标记；旧CPU证据原样保留。

## 宿主首轮实际进展

host-gpu-20261129-154848.json确认RTX/Intel均可用；RTX特征平面及WTA检查真实PASS。BT/Block合成检查在2.38秒左右被用户Ctrl-C中断，未完成，不判为正确性失败或通过。矩阵其余case尚未验收；记录摘要及SHA256见v2.4-tools/results/gpu-environment-check/host-partial-verification.json。runner现支持verify --resume并保留旧中断目录，终端有进度和10秒心跳；小进程控制测试通过，不属于SGBM CPU实验复跑。
