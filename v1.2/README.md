# BT / Block OpenCL 实验副本

原始 CPU 基准为 `../next-20261123/source`；本目录 `source` 是它含已有实验改动的独立复制，保留 Scalar 和默认 OpenCV backend，扩展显式 `avx2 / clbt / clblock` 参数。原工作树没有改动。

```bash
cmake -S v1.2/source -B v1.2/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/home/cxt/SB/zjl_uav/.unav-local/sdk
cmake --build v1.2/build -j4
ctest --test-dir v1.2/build --output-on-failure
SGBM_CL_DEVICE=NVIDIA v1.2/build/opencl_correctness next-20261123/data-hover35
python3 v1.2/run_bench.py validate
python3 v1.2/run_bench.py tune
python3 v1.2/run_bench.py compact
python3 v1.2/run_bench.py short
python3 v1.2/run_bench.py long
```

`run_bench.py` 将写入同名结果，重测前先把 results 复制到新的目录。性能组串行执行，勿与编译/验证同时进行。

单组接口：`custom_benchmark DATA THREADS SCALE WARMUP FRAMES D BACKEND PATHS PARALLEL_MODE`。保持 `SCALE=1 D=128 PATHS=3 PARALLEL_MODE=0`；输入35对图像预加载一次，通过模35回放增加样本。`SGBM_PROFILE=1` 打开 CPU 行级计时；`ACE_UNAV_TRACE=summary` 抑制逐帧日志。`SGBM_CL_TILE=1/8/16/32/64/608`、`SGBM_CL_LAYOUT=1/4`、`SGBM_CL_WG=64/128/256`、`SGBM_CL_PREFETCH=0/1` 控制实验配置；`SGBM_CL_COMPACT=1` 无损打包 Block 输出为 uint16，CPU 还原 int32。

OpenCL 接口默认枚举 GPU；用 `SGBM_CL_DEVICE` 指定设备名称子串，选择失败/编译失败/执行失败显式报错。OpenCL C 1.2 kernel 文件由 CMake 的绝对源路径定位；移动源码后重新 configure 即可。Context、Program 和 Kernel 随 matcher 创建一次，buffers 在首次配置时创建后逐帧复用，初始化成本由预热排除。

`source/opencl_sweep.cpp` 测 work-group、布局和 tile；`source/upload_bench.cpp` 测上传特征但不下载 cost；`transfer.cpp` 测真正空 kernel、idle finish、单行与多行/全体拷贝，事件和 CPU 时间分别存入 CSV。`source/opencl_correctness.cpp` 对照原 bt_row、独立 feature/box 定义和 reference_sgm；`run_bench.py validate` 另对校正后的完整 Q4 输出逐像素比较。

正式基准统一使用 `taskset -c 0-11`（P核）。`python3 v1.2/select.py` 会在缺少最终固定P核调参结果时自动执行8/16/32/64行调参，再写 selected.json。长测后执行 `python3 v1.2/post_bench.py` 比较同配置预取开关及int32/uint16回读。独立传输测试：`g++ -O3 -DNDEBUG v1.2/transfer.cpp -lOpenCL -o v1.2/build/transfer`，随后运行该程序；kernel/upload扫描命令分别为 `SGBM_CL_DEVICE=NVIDIA v1.2/build/opencl_sweep next-20261123/data-hover35` 与 `SGBM_CL_DEVICE=NVIDIA v1.2/build/upload_bench next-20261123/data-hover35`，请将输出重定向到独立新文件。

正式结果审计：`python3 v1.2/audit_results.py` 校验8组×525帧、CPU/GPU输出计数序列、实际传输字节数、被测二进制SHA及原数据/工作树状态。`bash v1.2/run_all.sh` 为本机完整重跑顺序，执行前先归档results以保留已有测量。当前正确性矩阵包含x86 AVX2组，板端重跑时需跳过该组并改用Scalar/NEON对照；nvidia-smi监控也需替换为RK3576相应工具，OpenCL kernels不使用NVIDIA扩展。
