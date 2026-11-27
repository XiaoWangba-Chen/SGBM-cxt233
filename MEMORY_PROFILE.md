# MEMORY_PROFILE

状态：仍在执行，未完成项不得视为通过。clCreateBuffer请求容量与RSS/PSS及MemAvailable独立报告，统一内存平台不将它们相加。

| 配置 | 算法Buffer MiB | 最大单Buffer公式 MiB | RSS峰值 MiB | PSS峰值 MiB | MemAvailable末减首 MiB |
|---|---:|---:|---:|---:|---:|
| formal-neon-best | 0.000 | 0.000 | 114.066 | 106.255 | -93.066 |
| formal-opencv-best | 0.000 | 0.000 | 99.691 | 92.122 | -72.488 |
| formal-opencv-t1 | 0.000 | 0.000 | 98.695 | 90.827 | -6.039 |
| formal-scalar | 0.000 | 0.000 | 114.031 | 106.228 | -79.191 |

Buffer来自运行时统计；最大单Buffer为与源码一致的分配公式，单独标明推导，非GPU硬件内存计数器。独立memory-t*工具记录Context初始化、首次使用及左右交替的Buffer容量与/proc快照。

传输独立测试transfer.stdout采用4096字节对齐Host Pointer；USE_HOST_PTR生命周期延伸到buffer释放；Map/Unmap在CPU访问前后同步，并逐字节验证。普通、ALLOC_HOST_PTR、USE_HOST_PTR各15次，其中前5次可视为预热。上传原图992,256 bytes、回读Q4 1,984,512 bytes，行块与T64代表Buffer另测；这些API对照不能证明物理零拷贝。
