# AI2 V2.4 HANDOFF 修订交付

2026-11-29 修订交付。生产身份 G=`06aa4926455d2cc5c6f16be3e70731bd96e055d3`，AI1冻结 F=`a4c558619349c0f5ff14314042953eb2252c2abc`；交付提交H指包含本次文件的提交，完整SHA见提交后离线验证记录。旧G证书和原始实验未改写。本次接续仅做离线复核、工具收尾和文档冻结；此前中断的c10已完成，不重复运行。

## 冻结关系

G标识生产算法与旧验收；H为本次工具、修订报告、证据索引的交付提交。H生产源码/Kernel相对G零差异。完整H在提交后由 `git rev-parse HEAD` / 离线verify结果读取；清单不自嵌所在提交哈希，避免自引用。AI1收尾提交4bad14ddb50f1abe5c8ff9df4a61bfce4391807e已读取，未改AI1文件。

## 交付入口

七份主报告全部修订，另有CORRECTIONS；AI2_V24/下RECOMPUTE_V2、ASYNC_CORRECTNESS、DELIVERY_PROVENANCE、EVIDENCE_INDEX_V2、ORIGINAL_ABBA_RECHECK及SHA256SUMS。MASTER_METRICS和旧GPU_ACCEPTANCE保持历史原样。旧文档与旧二进制保存在pre-revision-snapshot-G，接续前半成品在resumed-closeout-input-snapshot；它们和原始campaign不清理。

## 原G构建命令（归档复现说明，不要求重新运行）

```bash
cmake -S /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai2-acceptance/v1.5/source -B /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai2-acceptance/experiment-build/host-v24 -DCMAKE_BUILD_TYPE=Release -Duav_nav_DIR=/home/cxt/SB/zjl_uav/.unav-local/sdk/lib/cmake/uav_nav -DSGBM_V14_SHARE_WORKSPACE=ON -DSGBM_V14_REUSE_BT_SCRATCH=OFF -DSGBM_V15_REUSE_HORIZONTAL_S=ON -DSGBM_V15_REUSE_GPU_FEATURES=ON -DSGBM_V15_SHARE_CONTEXT=ON
```

```bash
cmake --build /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai2-acceptance/experiment-build/host-v24 --clean-first -j4
```

```bash
cmake --build /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai2-acceptance/experiment-build/host-v24 --target sgm_micro -j4
```

```bash
cmake -S /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai2-acceptance/v2.4-ai2-tools -B /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai2-acceptance/experiment-build/host-v24-ai2 -DCMAKE_BUILD_TYPE=Release -Duav_nav_DIR=/home/cxt/SB/zjl_uav/.unav-local/sdk/lib/cmake/uav_nav -DSGBM_V14_SHARE_WORKSPACE=ON -DSGBM_V14_REUSE_BT_SCRATCH=OFF -DSGBM_V15_REUSE_HORIZONTAL_S=ON -DSGBM_V15_REUSE_GPU_FEATURES=ON -DSGBM_V15_SHARE_CONTEXT=ON
```

```bash
cmake --build /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai2-acceptance/experiment-build/host-v24-ai2 --clean-first -j4
```

```bash
cmake -S /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai2-acceptance/experiment-build/v23-src-3035646/v1.5/source -B /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai2-acceptance/experiment-build/host-v23-ref -DCMAKE_BUILD_TYPE=Release -Duav_nav_DIR=/home/cxt/SB/zjl_uav/.unav-local/sdk/lib/cmake/uav_nav -DSGBM_V14_SHARE_WORKSPACE=ON -DSGBM_V14_REUSE_BT_SCRATCH=OFF -DSGBM_V15_REUSE_HORIZONTAL_S=ON -DSGBM_V15_REUSE_GPU_FEATURES=ON -DSGBM_V15_SHARE_CONTEXT=ON
```

```bash
cmake --build /home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai2-acceptance/experiment-build/host-v23-ref --target custom_benchmark --clean-first -j4
```

以上直接取自BUILD_MANIFEST，包括共享workspace、scratch复用关闭、horizontal/feature/context选项及sgm_micro目标。当前producer因黄金状态记录修订已单独重建，缓存与二进制身份见DELIVERY_PROVENANCE；不冒称它与原producer相同。代码/配置可复现，不保证不同环境下二进制字节一致；新构建产物须重新记录身份并按范围验证。

## 离线核验（不启动GPU/构建）

```bash
python3 v2.4-ai2-tools/finalize_closeout.py verify --require-clean
```

离线检查清单、原始证据hash、生产源码/所有目标/缓存、当前producer、黄金/输入身份、c10逐项结果及G→H只改工具文档。输出包含实际H；如需保存，请写到新的experiment-build或外部交付目录，不改旧证书。

接续收尾没有新增正式性能实验。原108腿/16660帧复算成立；c10已有8组/233个产出通过。下一步仅准备独立板测，实际执行等用户授权。
