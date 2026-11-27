# RK3576_ENV

状态：2026-11-26 已通过 SSH 对真实设备进行只读采集；探针、构建及验证日志保存在板端隔离目录 `/home/hzhy/sgbm-benchmark/rk3576-v2.0/results/`，待拉回本地 `results-v2.0/environment/`。

可复采环境时，在远端以普通用户运行：

```bash
./collect_rk3576_environment.sh results-v2.0/environment
```

脚本只读取 CPU、内存、温度、OpenCL 和监控接口信息，不修改 governor、频率、内核、驱动或系统配置。每条命令单独保存 stdout、stderr 和退出码。`clinfo` 缺失时标注缺失，后续再运行项目最小 OpenCL 枚举工具。

## 本轮实际设备识别

- Device Tree compatible：`rockchip,rk3576-evb1-v10`、`rockchip,rk3576`
- 架构/OS/内核：AArch64，Ubuntu 22.04.5 LTS，Linux 6.1.141
- CPU：8核；CPU0–3 为 Cortex-A53 r0p4，CPU4–7 为 Cortex-A72 r1p0。cpufreq policy0/4 related_cpus 与此映射一致。
- 两类核心均报告 ASIMD/NEON（`asimd`）
- 频率：A53 可用档 408/600/816/1008/1200/1416/1608/1800/2016 MHz；A72 再含2208 MHz。采样 governor 均为 `performance`，当前频率分别2016/2208 MHz；读取 cpuinfo_cur_freq 权限不足。
- 缓存：L1D 256 KiB（8实例），L1I 320 KiB（8实例），L2 1.5 MiB（2实例）
- RAM：总计约3.8 GiB；采样时 MemAvailable 3.1 GiB。SwapTotal=0；存在 zram0 块设备但 swapon 无启用项。CMA总量49,152 KiB、空闲约19,404 KiB。
- 初始温度：SoC/大小核/DDR/GPU约55.5°C，NPU约53.6°C，电池24.5°C；后续测试前冷却至约37–38°C。
- OpenCL：ARM Platform，Mali-G52 r1p0，OpenCL 3.0 / OpenCL C 3.0，驱动字符串 `v1.g24p0-00eac0...`；3 CU；max WG与各维Work Item均384；驱动报告Global Memory/max allocation均4,077,494,272 bytes；Local Memory 32,768 bytes、类型Global；Unified Memory yes；preferred int vector width 4。
- 设备实际 kernel 限制：被查询kernel max WG均384、preferred multiple均8；path16/path32 local memory各3072 bytes，wta16/wta32各2048 bytes；其余查询kernel为0。private memory均由驱动报告0，不解释为实际寄存器用量。
- `clinfo` 未安装。已发现GPU devfreq `/sys/class/devfreq/27800000.gpu/`：空闲采样时当前频率及max_freq为300MHz，GPU负载时自动升至800–900MHz、max_freq恢复900MHz，available频率300–900MHz；governor为performance。300MHz不是整轮固定上限。DDR devfreq `/sys/class/devfreq/dmc/` 当前2736MHz。二者load节点可读，作为驱动报告load记录，不当作已验证DRAM字节流量；GPU物理内存/功耗计数器尚未找到。GPU温度使用thermal_zone5（gpu-thermal）。Global/max allocation是驱动报告，不等于可分配物理容量。
- 初始 load average 1.09/0.86/0.52，Xfce/Xorg桌面运行中，未停止服务。

## 当前访问状态

SSH 最初拒绝本机公钥；用户提供账号密码后恢复连接。未安装软件或修改设备系统配置。因 `clinfo`、OpenCL开发头和链接symlink缺失，采用隔离目录内的 Khronos headers 与系统 loader 构建探针；Mali Context、Queue、Buffer、CL1.2 kernel、Local barrier、整型计算、读回和 Event Profiling 均通过，`result_bad=0`。

CPU短测中温度达到约85°C，观察到policy0/4频率上限变化；不锁频、不修改设备热保护。启动状态与热稳态结果不可直接混比。所有sysfs完整值/失败读取见 `results-v2.0/remote/environment/sysfs.json`。

OpenCV板端实际构建信息：4.5.4，Release，CPU/HW baseline为NEON FP16，线程框架TBB 2020.3；发行版库Release flags为-O2/-DNDEBUG（含LTO），未重建OpenCV。自研V1.5 benchmark使用-O3/-DNDEBUG，C++17。OpenCV完整信息存于每个benchmark的SGBM_BUILD_INFO日志；自研实际NEON路径由dispatch neon=1日志与7,650个NEON kernel用例验证。
