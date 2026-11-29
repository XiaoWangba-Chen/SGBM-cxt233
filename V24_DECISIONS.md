# V2.4 决策与未完成项

保留：V23所有实际消费者驱动scratch守护和运行开关；AI1 byte-visited Speckle独立候选；单常驻阻塞worker、单帧在途、单GPU workspace重叠候选；两个新开关默认关闭；J8/J5/SUB16/无BIDIR候选供板端比较。

本轮实现：选择性移植Speckle；抽取可复用CPU workspace；安全异常drain；修复FixedWorker析构pending丢弃；新增CPU生命周期/reference测试；CPU与sanitizer门禁；独立GPU验收和P0-P3/ABBA/遥测工具。

测量失败：OpenCL平台枚举-1001；nvidia-smi驱动不可见，无/dev/dri和/dev/nvidia0。本次没有GPU候选正确性失败，但也没有通过GPU正确性；不进入正式性能验收。曾一次直接git apply因AI2工具上下文不同而原子失败，未带入部分覆盖，随后仅移植必要文件；没有以失败构建或中间对象作为验收。

修正：V23 OpenCV特征“计算量2倍/更准确”无依据且Sobel比较错误；硬件preferred multiple/private_mem/Local memory表述过强；显式传输和中间访存分开；timeline不含两侧间CPU；post不严格等于LR+Depth；原paced回放不是异步产品负载。

暂缓：GPU CPU-workspace惰性分配、Remap存储复用、Intel少量新映射候选、真实质量代理分析，等待GPU门禁与系统证据。冻结历史已失败的直接/Local融合、transpose、top-four和大规模WG矩阵。不能以增加优化数量为目的扩展。

仍缺：RTX/Intel V24 GPU正确性和P0-P3实测；GPU RSS/PSS分解；独立producer固定频率实现/测试；产品最终更新频率；目标板重建基线、实际深度参考与VIO/导航联合结果。V2.4尚未完整验收；在GPU可见环境完成前不能推荐开启overlap或发布产品。

下一步恢复本机GPU验证，不需SSH；本机门禁后仅做要求内的消融与资源对照。板端架构依赖的剩余优化保留候选，不继续桌面盲扫。

最终异常审查发现原生产OpenCL入队失败可能留有非阻塞Host传输，增加drain_after_error并使缓存失效；另立修复提交，未改Kernel和成功帧分配。真实设备故障注入未完成，继续受GPU门禁约束。
