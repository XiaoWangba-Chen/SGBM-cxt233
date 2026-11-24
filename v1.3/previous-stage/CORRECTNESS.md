# 正确性验证

日期：2026-11-24（Asia/Shanghai）。实验分支 `experiment/opencl-bt-block-v1.2`；源码/工具/原始结果在 `v1.2/`。本机 i7-13650HX + RTX 4060 Laptop，GCC11.4、OpenCV4.5.4，Release `-O3 -DNDEBUG`。OpenCL C 1.2，不用 NVIDIA 扩展。全部阶段时间若未另注明，均为左右两遍匹配合计。

统一配置：hover35，816×608 Gray8，D128、K5、P1=200/P2=800、3路径、cap63、uniqueness10、speckle100/range2，LR1.5px，采样步长4。PNG 在计时前预加载，校正映射预建；`processing_ms` 包含双目 remap、左右匹配、LR及深度点生成；`submit_wait_ms` 再包含 SDK 调度与等待。最终测试统一绑定逻辑 CPU0–11（6个P核及其超线程），OpenCV线程配置1或4；未锁频、未关闭桌面其他进程。长测每组50预热+525统计，525=15×35；50帧预热后从序列第15张继续循环，完整覆盖15轮。增加的是计时样本，独立图像仍35对。

## 对照链与通过结果

1. `cpu_bt_volume`调用原生产 `bt_row`，不重写参考BT；独立图像公式检查六个特征平面的强度、梯度截断、半像素上下界和反向目标布局。
2. GPU BT逐元素对比CPU BT；失败会打印具体y/x/实际disparity候选及CPU/GPU值，不放宽阈值。
3. Block对比独立水平/垂直直接整数求和，合法中心边界和图像边界分别复制；小图再对 `reference_sgm` 最终Q4比较，避免只比较相同实现。
4. AVX2、GPU BT+CPU、GPU BT+Block+CPU分别与Scalar最终Q4逐像素相等；CPU现有 `custom_reference_equivalence` 通过。

原int32 Block和uint16回读各有一次完整正确性运行。合成集合18个常量/极值/棋盘/边缘/随机案例，覆盖minD=0/-16/+3、D16与非4整除D7、cap1/63、K3/5、tile1/8、layout1/4；uint16额外加入minD=0/-256、D256、K15、H5（窗口大于高度）两例，直接检查reference_sgm Q4。日志 `correctness.log`、`correctness-compact.log` 的所有BT/Block/特征/Q4差异均为0。

hover35全部35对、左右两个方向：每侧逐元素验证BT与Block，再比较Scalar/AVX2/GPU两种路线的Q4；70张输出都完全相同。两种BT布局在实际集交替使用。随后通过原标定remap后，在真实适配器入口再次运行35帧，`SGBM_Q4_DIR` 保存Scalar Q4基准并让AVX2、GPU BT、GPU BT+Block逐像素核对（任何差异返回exit11）；三个后端均exit0/35帧，保证接入与校正后输出一致。Q4基准SHA见 `q4-summary.json`。

GPU设备选择失败测试：`SGBM_CL_DEVICE=DOES_NOT_EXIST` 返回exit5并明确报告 `OpenCL GPU selection failed`；没有伪装成CPU成功。实际GPU日志明确设备名与CL1.2后端；GPU CPU后续的分派证据为 `cpu_kernel=3`。

## 类型与数值范围

强度uint8在[0,255]、梯度截断后[0,126]；BT≤126+floor(255/4)=189，uchar存储精确；K15水平和≤2835，ushort精确；K15完整Block≤42525，ushort回读精确、int32求和不会溢出。正式K5≤4725，继续满足原CPU narrow-state判断。GPU原始cost回读后恢复原int32接口；所有路径分数、唯一性比较、整数子像素截断、Q4无效标记及Speckle连通规则沿用CPU代码。

## OpenCV输出与有效率

OpenCV不是自研数学reference；其3WAY实现、边界/校验/过滤细节与自研并不保证逐位相同。GPU正确性以原Scalar和reference_sgm为准。实际校正后图像上的全图非无效视差覆盖率：

| 方向 | 像素数 | 自研非无效比例% | OpenCV非无效比例% | 共同有效中逐Q4相同% | 共同有效中≤1px% |
| --- | --- | --- | --- | --- | --- |
| 0 | 17364480 | 34.054 | 35.290 | 33.911 | 97.866 |
| 1 | 17364480 | 39.877 | 41.472 | 34.432 | 98.318 |

统计是输出一致性/覆盖率，不是精度：35对数据没有真值。自研四后端的上述比例完全相同；OpenCV差异保留，不调整算法参数去匹配或制造收益。正视差比例、joint-valid细项和PNG SHA见 `v1.2/results/q4-summary.json`。长测下sampled/matched/valid计数也按同一输入循环完全一致（OpenCV除外），报告 RESULTS 的有效深度比例由valid/sample计算。

原AVX2头文件、路径/选择/Speckle数学代码、reference_sgm未被优化改写。源码快照SHA及原工作树状态见 provenance-final.json；实验源码单独保存于v1.2/source，产品工作树保持原状态。
