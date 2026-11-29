# 内存构成审查

状态：Device Buffer为历史实测及未改变源码的静态核查；V24 GPU RSS/PSS尚无实测。不能解释成已经量化约291MiB中的驱动占比。

历史J8真实分配计数：T16/R1 15172556B=14.470MiB；T32/R0 20111308B=19.180MiB；T32/R1 20816844B=19.852MiB；T64/R1 32105420B=30.618MiB。共享左右matcher取最大值，不相加。GPU分配与正常调度未改，V24仍须重新运行buffer验证，不以静态一致替代测量。

默认编译宏、816×608、D128、K5、N689、narrow=true下CPU workspace理论容量约7210496B（6.877MiB）：ring32 1763840、vertical352768、prev/current16 352768、cost/sum16 352768、horizontal16 512、horizontal32 1024、raw417792、int labels+queue3969024。实际vector capacity受历史shape影响，以运行指标为准。优化byte visited+queue=2480640B（2.366MiB），比原3969024B少1488384B=1.419MiB。Overlap内部Speckle不分配，外部仅一套，避免重复保留；新增线程栈、同步状态、allocator开销另计。

回放工具预加载35对Gray8像素本身34728960B=33.12MiB（不含对象/解码临时分配），不是产品只持有当前帧的内存模型。GPU特征在device上为两个6平面，runtime映射/驱动驻留、OpenCL程序/编译缓存、共享库、匿名页和线程栈都需/proc smaps分解。二进制含-g不等于全部调试段常驻。线程栈虚拟保留不等于RSS。RSS和Device Buffer不直接相加，尤其统一内存下可能重复统计。

run_v24.py在benchmark子进程运行时采样smaps_rollup、status，每轮保存sample.smaps及/usr/bin/time -v。监控在外部Python进程，不计入benchmark的进程CPU核时，但仍有系统扰动。PSS为周期样本，不能冒充精确峰值；Peak RSS由time提供。无可见GPU，本轮没有这些GPU样本，历史原始目录未找到可用smaps来倒推各项占比。

未做F1惰性CPU workspace或Remap复用修改：当前GPU性能门禁未通过，缺少受控端到端证据。源码显示GPU-only路径仍分配CPU raw/ring/vertical等，值得后续少量独立实验；理论可省仅数MiB，不足单独解释GPU与OpenCV约182MiB RSS差值。不得把残差全部归因于驱动。

## GPU环境复查更新（2026-11-29）

本轮仅复查环境，未采集GPU进程RSS/PSS，未改变算法workspace。内核可见GPU而设备节点被隔离，历史约291MiB仍不能分摊成可靠Runtime/匿名页/共享库份额。恢复设备后按P0–P3同条件采样，分别标注Peak RSS与采样最大PSS；smaps映射名只能识别映射归属，匿名页不能仅按映射名区分回放与算法对象，需结合容量账本和生命周期差分，不能把剩余匿名RSS一律归驱动。
