# V1.3 SGM / WTA OpenCL 实验副本

从 `v1.2/source` 独立复制，分支 `experiment/opencl-sgm-wta-v1.3`。V1.2 源码、原始结果和根目录旧报告保留；旧报告另存 `previous-stage/`。原产品及 `next-20261123/source` 不参与编辑。默认仍为 OpenCV，自研默认仍为 Scalar。

```bash
cmake -S v1.3/source -B v1.3/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/home/cxt/SB/zjl_uav/.unav-local/sdk
cmake --build v1.3/build -j4
ctest --test-dir v1.3/build --output-on-failure
SGBM_CL_DEVICE=NVIDIA taskset -c 0-11 v1.3/build/sgm_correctness next-20261123/data-hover35
SGBM_CL_DEVICE=NVIDIA v1.3/build/wta_correctness
python3 v1.3/run_bench.py tune
python3 v1.3/select.py
python3 v1.3/run_bench.py validate
python3 v1.3/run_bench.py short
python3 v1.3/run_bench.py long
```

重跑前归档 `results/`，工具会覆盖同名结果。上述性能步骤串行执行，不与编译、正确性检查或其他 benchmark 并行。`selected.json` 保存实测选择；保留旧后端的 V1.2 最终参数。

单组参数保持 `DATA 4 1 50 525 128 BACKEND 3 0`；BACKEND 支持 `opencv / scalar / avx2 / clbt / clblock / clsgm / clsgm_wta`。旧 NEON 仍保留但本机不可执行。`clsgm` 回读累计 S，再复用 CPU WTA；只作为阶段架构对照。`clsgm_wta` 仅回读两张 int16 Q4，再进行原 CPU Speckle、LR、深度生成。

新变量：`SGBM_SGM_WG=32/64/128/256`，`SGBM_SGM_TILE=0` 为整条扫描线，正数为扫描轴分段长度；上→下路径的 tile 是多行推进，水平路径是多列推进。`SGBM_WTA_LAYOUT=0` 为每像素一个 work-item，`1` 为每像素一个 work-group。BT/Block 继续支持原 `SGBM_CL_LAYOUT / SGBM_CL_WG`。新后端采用完整 Block 体，旧 `SGBM_CL_TILE` 不控制新 SGM 分段。

初始化一次 context、profiling queue、program 和 kernels；首次按尺寸分配 buffer，随后复用。OpenCL C 1.2，无厂商扩展。GPU 选择或执行失败抛出明确错误，不回退 CPU。`SGBM_CL_DEVICE` 是设备名称子串，可留空按枚举选择首个 GPU；benchmark 本机默认 NVIDIA，移植时需更改环境/监控。

`sgm_correctness` 校验全体 Block、窄化输入、各方向状态、每位置最小值、累计 S、argmin、唯一性和亚像素、Speckle 输出，合成图另对 `reference_sgm`。`wta_correctness` 直接注入构造分数，验证平局和正负整数插值。`run_bench.py validate` 在真实 remap/adapter 入口比较完整双侧 Q4、逐采样像素 LR 决策及有序三维点的每个 float32 位；存储和比较在计时后执行。实际实验结论及限制见本目录报告。

RK3576重跑时需要调整CPU绑核列表和监控工具，跳过x86 AVX2组并使用Scalar/原NEON作为板端参考；当前Python监控依赖nvidia-smi。新OpenCL内核不使用NVIDIA扩展，WG/分块及内存容量仍需板端验证。
