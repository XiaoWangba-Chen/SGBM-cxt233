# AI1 V2.4 安全修复交接

冻结提交 F 的完整 SHA 在 AI1_V24/FREEZE.json（随后的交付记录提交只改文档/指纹）。
以 F 的生产源码为集成边界，不再修改。起点
ca92e15352be967508c3fc567cc737e8ebc4736d，分支
experiment/rk3576-v2.4-ai1-safety，工作树
/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai1-safety。

生产修改仅 OpenClSgm 的局部/入口异常 guard、排空返回值检查/fail-stop、
缓存失效、部分 profile event 清理；worker/adapter 只增加测试编译 seam 与
生命周期契约注释。没有覆盖 AI2 整文件、改 Kernel/算法/reference、
公共 run_v24.py 或产品源码。两开关默认关闭，产品默认后端仍 OpenCV。
源码/Kernel/build/binary 指纹：AI1_V24/results/fingerprints.json；
原始逐项结果：AI1_V24/results/gpu-final/results.json、results.csv。
全部交付记录 SHA256 清单：AI1_V24/results/SHA256SUMS。

最小重跑入口（runner 自己持有 flock，**不要外层再套相同锁**）：

```bash
cd /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai1-safety
cmake -S v1.5/source -B AI1_V24/build-release -DCMAKE_BUILD_TYPE=Release \
  -Duav_nav_DIR=/home/cxt/SB/zjl_uav/.unav-local/sdk/lib/cmake/uav_nav \
  -DSGBM_V14_SHARE_WORKSPACE=ON -DSGBM_V15_REUSE_HORIZONTAL_S=ON \
  -DSGBM_V15_REUSE_GPU_FEATURES=ON -DSGBM_V15_SHARE_CONTEXT=ON
cmake --build AI1_V24/build-release --clean-first -j4
cmake --build AI1_V24/build-release --target sgm_micro -j4
python3 -u v2.4-ai1-tools/run_safety.py --phase cpu --out AI1_V24/results/ai2-cpu-rerun
python3 -u v2.4-ai1-tools/run_safety.py --devices RTX Intel --out AI1_V24/results/ai2-gpu-rerun
python3 v2.4-ai1-tools/fingerprint.py
```

--out 必须不存在，脚本拒绝覆盖。可用 --devices RTX 或 Intel 分设备复跑；
未枚举到指定 GPU 即停止，不 fallback。单 case 直接命令应由调用者加锁，例如：
```bash
flock -x /tmp/sgbm-local-benchmark.lock timeout 120 \
  env SGBM_CL_DEVICE=RTX SGBM_SGM_HOST_OPT=1 SGBM_PROFILE=1 \
  AI1_V24/build-release/ai1_gpu_safety read2
```
直接入口使用当次明确环境；推荐统一 runner 保持 J8 与原验收参数一致。
adapter 入口是 ai1_adapter_safety {left,right,worker,lifecycle} DATA，
要求 V24_CPU_GPU_OVERLAP=1，完整配置优先沿用 runner。

Sanitizer 入口：
```bash
cmake -S v1.5/source -B AI1_V24/build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-O1 -fsanitize=address,undefined -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS='-fsanitize=address,undefined' \
  -Duav_nav_DIR=/home/cxt/SB/zjl_uav/.unav-local/sdk/lib/cmake/uav_nav \
  -DSGBM_V14_SHARE_WORKSPACE=ON -DSGBM_V15_REUSE_HORIZONTAL_S=ON \
  -DSGBM_V15_REUSE_GPU_FEATURES=ON -DSGBM_V15_SHARE_CONTEXT=ON
cmake --build AI1_V24/build-asan --clean-first -j4
cmake --build AI1_V24/build-asan --target sgm_micro -j4
ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 \
  python3 -u v2.4-ai1-tools/run_safety.py --phase cpu --build AI1_V24/build-asan \
  --out AI1_V24/results/ai2-asan-rerun
```

AI1 最终结果：每设备 17 底层专项 + 4 adapter 专项 + 四组35帧黄金对照符合预期；
Release/ASan+UBSan 各 opt0/opt1 均 CTest4/4。140黄金身份与前后哈希一致。
具体用例与限制见 AI1_V24_CORRECTNESS.md，Host 指针账本见
AI1_V24_SAFETY_REVIEW.md，测试事件定义见 AI1_V24_INTERFACE.md。

重要边界：exit86 是 **进程不可复用** 的排空失败策略，AI2 的 runner/系统集成必须
把它作为失败并结束该进程，不能改成吞错后继续帧循环。
真实设备丢失和驱动挂起恢复未被证明；正常调用与可恢复注入路径无已知安全阻断。
未生成 GPU_ACCEPTANCE，actual_gpu_overlap_ms=null，host_overlap_ms 仅主机代理。
本轮没有正式性能/资源矩阵，没有证明加速。

AI2 接收 F 后负责最终集成、完整矩阵、独立原 V2.3 对照、性能/资源和 producer。
原 V2.4/历史工作树未由 AI1 修改；其他 agent 的独立工作树状态只记录快照，
不对其进行 reset 或覆盖。AI1 交付后结束，不再扩展生产源码。
