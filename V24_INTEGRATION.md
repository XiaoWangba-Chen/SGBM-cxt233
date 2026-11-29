# V2.4 集成说明

基点3035646，独立分支experiment/rk3576-v2.4-pipeline，工作树/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-pipeline。阶段提交：9687b5c审计；0780c1d最小Speckle移植；c83ffbd单帧重叠与workspace抽取；c78e55e异常传输排空。未改变产品默认OpenCV后端；cost.cl、sgm.cl、opencl_cost.cpp/.hpp保持V23一致；OpenClSgm仅新增异常排空方法，正常GPU调度与分配不变。

从226c6f5选择移植speckle_filter.hpp、speckle_equivalence.cpp、CustomSgbm成员/调用/容量统计及CTest注册。联合sgm_correctness已解析WG/layout，未覆盖AI2工具。随后将原始FIFO实现抽入SpeckleWorkspace，与优化helper共享单个int queue；互斥int labels或byte seen，切换释放旧标记，避免保留双份无用容量。

运行开关V24_SPECKLE_OPT=0/1、V24_CPU_GPU_OVERLAP=0/1；均默认0。AI1_SPECKLE_OPT编译宏仍可作为前者缺省值，明确环境值优先。推荐对照全部使用同一二进制，避免编译差异。仅shared workspace + custom kernel7 + custom_parallel0允许overlap，其余自研配置显式拒绝。Overlap不自动打开Speckle优化。

新增CustomSgbmConfig::defer_speckle仅供拆分后处理，默认false。串行路径仍在原计时位置准备baseline labels；外部worker路径计时覆盖其prepare+apply，因此Speckle阶段口径有初始化差别，Processing与CPU核时才是统一验收指标。新增workspace字段会改变ABI，所有目标已clean-first重建；不能混用历史对象。

构建：
```bash
cmake -S v1.5/source -B experiment-build/host-v24 -DCMAKE_BUILD_TYPE=Release \
 -Duav_nav_DIR=/home/cxt/SB/zjl_uav/.unav-local/sdk/lib/cmake/uav_nav \
 -DSGBM_V14_SHARE_WORKSPACE=ON -DSGBM_V15_REUSE_HORIZONTAL_S=ON \
 -DSGBM_V15_REUSE_GPU_FEATURES=ON -DSGBM_V15_SHARE_CONTEXT=ON
cmake --build experiment-build/host-v24 --clean-first -j4
```

回退：将两开关置0回到联合串行基线；需完全撤回时使用上述阶段提交的父版本建立新实验分支。未cherry-pick整个AI1分支，未替换AI2 GPU实现；异常路径追加队列排空。
