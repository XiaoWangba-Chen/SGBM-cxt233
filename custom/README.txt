自研 SGBM 在已连接 RK3576 上的 MCP 性能测试，2026-11-22。

来源：.unav-local/checkouts/ACE27-UAV-sgbm-stage4 当前工作树（含现有未提交修改）。
精确提交、状态与所有复制文件 SHA256 见 provenance.json，已提交文件的 diff 见 source.diff。
算法/适配器源码原样复制，原工作树没有改动。
默认 custom_sgbm_options.hpp 开关原样保留；Stage4 实验开关均 OFF。
scalar 表示可移植 C++，仍允许 -O3 的编译器自动向量化；neon 为显式 ARM NEON。
测试比较 3 路和 5 路自研 SGM，不声称与 OpenCV SGBM 输出逐位相同。

执行：下载的 ssh-mcp 0.2.0 通过 stdio MCP 的 ssh_scp 和 ssh_exec 工具执行。
目标：hzhy@192.168.12.67，设备树 rockchip,rk3576。
协议记录位于 mcp-logs/，记录 initialize、tools/list、tools/call、目标与退出码。
没有把密码写入文件；临时 OpenSSH ControlMaster 仅用于传输认证。

板端构建（在 /home/hzhy/sgbm-benchmark 下执行）：
cmake -S custom -B custom/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$PWD/sdk-install
cmake --build custom/build -j2
ctest --test-dir custom/build --output-on-failure

在相同目录复跑全部七组：
python3 custom/run_custom.py

单跑自研 NEON 3 路，816x608，D128：
ACE_UNAV_TRACE=summary ./custom/build/custom_benchmark data 4 1 5 30 128 neon 3
单跑自研 NEON 3 路，408x304，D64：
ACE_UNAV_TRACE=summary ./custom/build/custom_benchmark data 4 0.5 5 30 64 neon 3
参数依次是：数据目录、OpenCV线程、尺寸缩放、预热帧数、统计帧数、视差范围、后端、路径数。
后端可选 opencv / scalar / neon；路径数可选 3 / 5。

测试口径与 ../README.txt 相同：同一批35对图像，5帧预热，30帧统计。
图像预加载与缩放、校正映射初始化不计时。
processing_ms 包含两图 remap、左右两遍匹配、LR一致性、深度点生成。
CPU 为进程所有线程计时，100%为一核；峰值RSS包括35对预加载图像，不是算法净增内存。
自研匹配本身是串行的；threads=4主要控制其remap以及OpenCV对照组匹配。
记录来自软件配对，回放统一逻辑曝光时间；不据此证明硬同步或深度精度。
未锁定CPU频率、未固定核、未重建OpenCV公共库；这是同设备实际负载比较，不是严格同编译库的算法归因实验。
未与VIO/规划/相机采集并发，也未做长时间温度稳态验收。

保留产物：
本机 custom/ 中源快照、脚本、报告、MCP记录和下载结果；板端 custom/build 用于复跑。
板端依赖 ../sdk-install、../vendor、../data 和 ../calibration.hpp 也保留。
传输用本机 /tmp/rk3576-custom-source.tar.gz 与板端同名包将在交付前删除。
临时认证socket会关闭并移除；历史MCP请求中的ControlPath不是长期配置。
