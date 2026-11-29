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

脚本v2.4-tools/run_v24.py verify要求完整既有黄金，执行feature/WTA/cost/buffer、44组合成与全hover35中间量及各P0–P3、Profile0/1、连续70帧黄金对比；成功才生成绑定二进制SHA256及设备的GPU_ACCEPTANCE.json。当前无该标记。GPU性能命令拒绝越过门禁。

日志在experiment-build/v2.4-results/correctness；交付包附文本日志和哈希清单。CPU测试不代表真实深度准确性；没有真实深度黄金，本轮只证明实现等价。
