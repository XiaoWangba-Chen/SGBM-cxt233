# V1.5B 共享workspace性能回归诊断

## 方法与对照

构造四种可独立切换的条件：A为左右独立context/workspace；共享workspace配置为同一OpenCL对象顺序处理左右；context-only仅共享OpenCL context/program、保持独立queue和workspace；另关闭GPU特征复用检查其贡献。另以短批次确认修复后无回归。正式A阶段长测按50次预热、525次统计，hover35、816×608、D128/K5/P1=200/P2=800、左右串行、CPU绑核0–11。

## 发现

共享workspace原始跑分约48ms，独立A约42ms；GPU事件和左右matcher分项没有对应的6ms增量。计时拆分发现，`StereoDepthAdapter` 对 `custom_kernel==6`（GPU features）仍预计算CPU特征平面，但GPU backend随后完全忽略这些CPU平面、重新在GPU生成特征。此项开销落在左右matcher计时区间之外，因而造成pair总耗时与分项之和相差约6ms。V1.5在adapter中仅为消费CPU特征的backend准备该平面，排除了GPU feature backend。

证据：修复前独立A三轮为41.576/42.028/42.124ms，共享B三轮为47.852/47.804/48.021ms；context-only为41.542ms，证明共享context本身不是回归来源。关闭GPU特征复用短测41.774ms，启用后约41.1ms；特征复用主要改变H2D写入与少量GPU时间，不能解释修复前约6ms的主差异。结果文件和原始日志保留在 `results/v15b-valid-*`、`results/v15b-final-*`。

修复后正式B为41.288ms（P95 42.578ms、CPU 44.791ms），恢复到独立路径附近，并比V1.4A历史42.069ms快0.781ms。context-only修复前数据仅用于定位，不与修复后正式批次混作同一对照。

## 实验过程中的无效记录

`v15b-ab1-*`、`v15b-clean-*`因Python进程复用时`run_bench`模块缓存了先前的binary路径，配置切换没有真正切换可执行文件，不用于结论。`v15b-valid-*`由逐组确认binary的独立调用生成。早期修复前共享B长测保留作为故障证据，不作为最终性能值。源码另有`SGBM_CONTEXT_TRACE`用于核对context/queue句柄。

## 结论

问题来自GPU features路径上冗余CPU预处理，不是workspace复用、context共享或左右串行本身。修复只改变V1.5副本；历史V1.4和产品源码未改。
