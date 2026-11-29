# V2.4 当前交付与验收状态

审计和CPU可验证部分已完成，GPU验收受当前执行环境限制，V2.4未完整完成。独立工作树/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-pipeline，分支experiment/rk3576-v2.4-pipeline。两个实验开关默认关闭，未连接板端、未执行SSH，未改产品默认OpenCV。

## 五个关键问题

| 问题 | 目前有证据的回答 |
|---|---|
| RK3576 OpenCV NEON有多快 | 历史50+525：Mean566.769ms、P95615.591ms；CPU1106.190ms/帧。OpenCV2T无affinity，不能当全部配置的理论极限。 |
| 实际CPU/GPU是什么 | 历史cpuinfo+OpenCL探针+官方资料支持4×A72+4×A53、Mali-G52 MC3；驱动暴露CL3.0/C3.0、3CU。 |
| Speckle合入联合版本收益 | 已移植，CPU等价验证通过；联合GPU收益未测。AI1独立历史ABBA为12.441→10.004ms，不代替联合结果。 |
| 重叠是否降低延迟且不增加竞争 | 已实现安全候选，CPU调度/reference测试通过；实际GPU延迟、CPU核时与竞争尚未验证。 |
| 为什么GPU RSS约291MiB | 不能仅凭历史RSS确定。算法device约19.85MiB、CPU约6.88MiB、回放预载像素33.12MiB是已知构成；驱动/运行时/共享库等剩余占比待smaps实测，不能直接相加或全归驱动。 |

OpenCV历史准确分位数：Mean566.769、P50583.715、P95615.591、P99629.980ms。自研NEON872.995ms、CPU1708.051ms/帧；GPU V2.0历史预览1931.524ms、CPU71.147ms/帧，源码映射仍待重建证明。

已通过：干净Release构建；两种Speckle模式CTest3/3；2200组/5113291像素Speckle零差异；完整CPU ASan/UBSan3/3；hover35 opt0/opt1的140份Q4/LR/Depth文件全一致且SHA256不变；80组CPU管线/reference及异常/销毁排空测试。

未完成：V24 OpenCL边界与整帧正确性、RTX/Intel四组消融/长测、GPU RSS/PSS、独立producer固定频率。环境无/dev/dri和/dev/nvidia0，OpenCL平台枚举-1001。未生成GPU_ACCEPTANCE.json，不执行正式性能验收；无V24 GPU速度或板端外推结果。

交付包含13份报告、历史109组逐帧复算数据、实验源码、分阶段提交、正确性文本证据与可复现脚本。恢复GPU可见环境后先run_v24.py verify，再screen/formal/final；实际固定输入还需独立producer。最终候选在实测前保持默认关闭。
