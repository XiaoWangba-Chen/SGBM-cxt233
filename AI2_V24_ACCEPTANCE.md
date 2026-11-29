# AI2 V2.4 ACCEPTANCE 修订交付

2026-11-29 修订交付。生产身份 G=`06aa4926455d2cc5c6f16be3e70731bd96e055d3`，AI1冻结 F=`a4c558619349c0f5ff14314042953eb2252c2abc`；交付提交H指包含本次文件的提交，完整SHA见提交后离线验证记录。旧G证书和原始实验未改写。本次接续仅做离线复核、工具收尾和文档冻结；此前中断的c10已完成，不重复运行。

## 结果与范围

原GPU_ACCEPTANCE.json继续绑定G，full_acceptance/dual_platform_complete为true。常规GPU矩阵42项、补充配置20项、实际可用配置元组28个；AI2代表性安全重跑14项。AI1旧清单369条，最终51条记录含设备枚举和两个预期exit86，不能称51个成功恢复。

原V2.3独立构建3035646已完成双设备70帧输出交叉对照。同步P0–P3/Profile0/1黄金与中间量证据保留。c07/c08的60次性能运行未启用黄金，旧golden_check_rc=0不能标PASS；本次c10专门补异步输出验证：

| 运行 | 供给 | 产出且已验证 | 覆盖且无输出 | 状态 |
| --- | --- | --- | --- | --- |
| RTX-P0-no_overwrite-fps5 | 40 | 40 | 0 | pass |
| RTX-P0-forced_overwrite-fps60 | 80 | 26 | 54 | pass |
| RTX-P3-no_overwrite-fps5 | 40 | 40 | 0 | pass |
| RTX-P3-forced_overwrite-fps60 | 80 | 31 | 49 | pass |
| Intel-P0-no_overwrite-fps1 | 40 | 40 | 0 | pass |
| Intel-P0-forced_overwrite-fps20 | 80 | 8 | 72 | pass |
| Intel-P3-no_overwrite-fps1 | 40 | 40 | 0 | pass |
| Intel-P3-forced_overwrite-fps20 | 80 | 8 | 72 | pass |

无覆盖的四组各覆盖全部35对输入；强制覆盖只验证产出序号对应黄金，被覆盖输入没有输出且未验证。c10不是性能实验，不能将其耗时加入旧性能表。

## 源码事实

run_single_frame_pipeline在调用线程顺序执行左右GPU，worker执行左Speckle，wait后才右Speckle。特征是灰度/梯度的BT六平面，不是Census。adapter-lifecycle通过重建配置，停止后start被拒绝，不是热重启。CTest名称为custom_reference_equivalence、speckle_equivalence、single_frame_pipeline、ai1_worker_lifetime。finish失败时_Exit(86)终止整个进程，注入是在真实finish完成后返回合成失败码，不证明设备丢失恢复。clFinish不返回时仍需外部监督，kill请求不能证明驱动恢复；产品同进程部署未验收。

## 身份门禁

同HEAD和工具/文档提交变化均核查完整已记录生产源码/Kernel/CMake身份、所选CMake配置项及全部15个生产目标哈希，不只凭HEAD或benchmark单个哈希。新producer工具单独绑定当前源码、构建缓存、目标哈希和c10记录，不能冒称仍是原G producer二进制。详见AI2_V24_DELIVERY_PROVENANCE.json和verify-closeout离线输出。
