RK3576 上运行工作区 StereoDepthAdapter 的离线性能测试
日期：2026-11-22（Asia/Shanghai）

目标：hzhy@192.168.12.67，设备树 HZ-RK3576_380CAM Board / rockchip,rk3576。
代码：ACE27-UAV/src/sensor/stereo_depth_adapter.cpp 原样快照，未改动工作区产品代码。
原始源码及录制图像 SHA256、提交、软件配对时差见 provenance.json。
板端 OpenCV 4.5.4；g++ 11.4.0；CMake Release；uav_nav 在板子 fresh build/install。
Eigen 为电脑上的头文件快照；无需在板子安装 Python cv2、Ceres、ROS 或完整 VIO。

目录：
  本机 /home/cxt/SB/zjl_uav/sgbm-benchmark
  板子 /home/hzhy/sgbm-benchmark
  results/ 保存首次 SSH 实测，以及 MCP 初始化、tools/list、tools/call 协议记录。
  mcp-results/ 保存通过下载的 ssh-mcp 服务执行的复测结果。

运行方法（以下命令由 ssh-mcp 的 ssh_exec 在板子目录执行）：
  cwd: /home/hzhy/sgbm-benchmark
  初次构建：bash build.sh
  跑全部五组：python3 run_bench.py
  单跑 408x304/4 线程/64 级视差：
    ACE_UNAV_TRACE=summary ./build/sgbm_benchmark data 4 0.5 5 30 64
  单跑 816x608/4 线程/128 级视差：
    ACE_UNAV_TRACE=summary ./build/sgbm_benchmark data 4 1 5 30 128
  参数依次为：图像目录、OpenCV 线程数、尺寸缩放、预热帧数、统计帧数、视差范围。
  每次全量测试创建独立 results-时间戳 目录，不覆盖已有结果。

MCP 使用方式：
  下载仓库为 ../ssh-mcp；无第三方运行依赖。
  mcp_client.py 以 PYTHONPATH=../ssh-mcp/src 启动 python3 -m ssh_mcp。
  它实际发送 initialize、notifications/initialized、tools/list、tools/call。
  ssh_scp 上传脚本/下载结果；ssh_exec 在板子执行程序。
  mcp-*-request.json 记录工具参数，results/mcp-*-transcript.json 记录服务响应。
  认证复用已用密码认证的 OpenSSH ControlMaster；密码没有写入文件。
  ControlMaster 是临时会话，测试后关闭；历史请求中的 ControlPath 不是长期配置。

测试口径：
  同一录制中均匀选取 35 对 816x608 灰度图，前 5 帧预热，后 30 帧统计。
  所有 PNG 在计时前读入内存；缩放、标定加载和校正映射初始化也在计时前。
  processing_ms：原始适配器计时，包含两张图 remap、左右两遍 SGBM_3WAY、
    左右一致性检查、量程过滤、按 sample_step=4 生成 C0 深度点。
  submit_wait_ms：还包含 submit、SDK 调度、输出回调和等待完成。
  CPU 时间为进程所有线程累计；100% 代表一个核，800% 为本板八核全部用满。
  FPS = 1000 / submit_wait_ms 均值，仅为该串行回放吞吐。
  峰值 RSS 包含 35 对预加载图、OpenCV 和 SDK，并非算法净增内存。
  blockSize=5，uniqueness=10，speckleWindow=100，speckleRange=2，LR=1.5px。
  深度范围沿用适配器默认值 0.4-8m；不等于证明这段范围可靠。

限制：
  只测独占离线深度负载，未同时运行 VIO、规划或相机采集；未测电功率。
  此录制明确为软件配对。回放给两图相同逻辑曝光时间以满足适配器入口，
  仅测试运算开销，不证明硬同步或深度精度。
  标定原快照注明了全视场缩放假设；半尺寸测试同步缩放内参，畸变/外参不变。
  半分辨率和减少视差会改变深度分辨率及匹配覆盖，不能只依据速度替换产品配置。
  每组只统计 30 帧，没有做长时间稳态、热降频或并发负载验收。

产物保留：
  本机 vendor、data、源码、脚本、结果用于复现；板端 build、sdk-build、sdk-install
  保留供用户直接复跑，build.sh 不依赖工作区其他构建目录。
  本轮传输用的本机 /tmp/sgbm-benchmark-transfer.tar.gz 和板端同名包已删除。
  没有清理用户原有目录或更改原项目源码。
