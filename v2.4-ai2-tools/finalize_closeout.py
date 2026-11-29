#!/usr/bin/env python3
"""Prepare corrected delivery or verify it offline. Never run SGBM/build/GPU/SSH.

Historical result files and the original G acceptance certificate are read-only.
The containing delivery commit is resolved AFTER commit to avoid a self-hash cycle.
"""
import argparse
import csv
import hashlib
import json
import shlex
import subprocess
from pathlib import Path

import ai2_common as cm
import ai2_campaign as camp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "AI2_V24"
RAW = ROOT / "experiment-build/v2.4-ai2-results"
G = "06aa4926455d2cc5c6f16be3e70731bd96e055d3"
F = "a4c558619349c0f5ff14314042953eb2252c2abc"
REPORTS = ["ACCEPTANCE", "ABLATION", "RESOURCE_PROFILE", "FIXED_RATE",
           "OPENCV_COMPARISON", "RK3576_READINESS", "HANDOFF", "CORRECTIONS"]


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def fmt(value):
    return f"{value:.3f}"


def frame_rows(path):
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("frame,processing_ms,"))
    width = len(lines[start].split(","))
    return list(csv.DictReader([lines[start]] + [line for line in lines[start + 1:]
                if line.split(",")[0].isdigit() and len(line.split(",")) == width]))


def assert_production_unchanged():
    assert not git("diff", "--name-only", G, "--", "v1.5/source", "calibration.hpp", "CMakeLists.txt")
    stamp = read(RAW / "GPU_ACCEPTANCE.json")
    return camp.verify_production_identity_matches_stamp(stamp, cm.git_worktree_identity(ROOT), cm.BUILD_V24)


def collect_async():
    path = RAW / "campaigns/c10-async-golden-correctness/async_correctness_summary.json"
    original = read(path)
    assert len(original['runs']) == 8 and original['golden_unchanged_after']
    binary = cm.sha256_file(cm.BUILD_AI2 / 'ai2_fixed_rate_benchmark')
    assert binary == original['producer_exe_sha256']
    records = []
    for item in original['runs']:
        folder = Path(item['run_dir'])
        metadata = read(folder / 'metadata.json')
        summary = read(folder / 'producer/producer_summary.json')
        assert metadata['exit_code'] == 0 and metadata['executable_sha256'] == binary
        assert '--verify-golden-dir' in metadata['command']
        assert summary['config']['verify_golden_enabled'] is True
        assert summary['golden_check_status'] == 'pass' and summary['golden_check_rc'] == 0
        assert summary['drained_cleanly'] and summary['total_conservation_ok'] and summary['measured_conservation_ok']
        outputs = list(csv.DictReader((folder / 'producer/outputs.csv').open()))
        inputs = list(csv.DictReader((folder / 'producer/inputs.csv').open()))
        assert all(row['golden_check_status'] == 'pass' and int(row['golden_check_rc']) == 0 for row in outputs)
        assert len(outputs) == item['verified_outputs_total'] == item['produced']
        overwritten = sum(row['fate'] == 'overwritten_in_pending' for row in inputs)
        assert overwritten == item['overwritten_inputs']
        assert (overwritten > 0) == item['expected_overwrite']
        assert len(inputs) == len(outputs) + overwritten
        assert all(b > a for a, b in zip([int(row['seq']) for row in outputs],
                                        [int(row['seq']) for row in outputs][1:]))
        if not item['expected_overwrite']:
            assert item['verified_unique_pair_indices_all'] == list(range(35))
        rec = {k: item[k] for k in ['name', 'device', 'variant', 'scenario', 'submitted',
                                   'produced', 'overwritten_inputs', 'verified_outputs_total',
                                   'verified_unique_pair_indices_all', 'run_dir']}
        rec.update(golden_check_status='pass', conservation_checked_from_csv=True,
                   overwritten_inputs_are_unverified=True)
        records.append(rec)
    gold = cm.verify_golden_directory(RAW / 'correctness/depth-golden-readonly')
    assert len(gold) == 140
    return {'schema': 'sgbm-v24-ai2-async-correctness-reviewed-v2', 'production_commit_G': G,
            'historical_campaign_path': str(path.relative_to(ROOT)),
            'historical_campaign_sha256': cm.sha256_file(path),
            'producer_binary_sha256': binary, 'producer_source_sha256': cm.sha256_file(ROOT / 'v2.4-ai2-tools/fixed_rate_benchmark.cpp'),
            'all_runs_passed': True, 'runs': records, 'run_count': len(records),
            'verified_outputs_total': sum(r['produced'] for r in records),
            'overwritten_unverified_inputs_total': sum(r['overwritten_inputs'] for r in records),
            'golden_files': len(gold), 'golden_unchanged_after': True,
            'not_a_performance_result': True,
            'scope': 'P0/P3 x RTX/Intel x no-overwrite/forced-overwrite. Only actual outputs verified. No new P1/P2 async claim.'}


def audit_abba():
    count = frames = 0
    maximum_delta = 0.0
    for path in sorted((RAW / 'campaigns').glob('*/abba_summary.json')):
        summary = read(path)
        groups = {'A': [], 'B': []}
        for key, leg in summary['legs'].items():
            rows = frame_rows(path.parent / 'runs' / leg['run_name'] / 'stdout.csv')
            assert len(rows) == summary['frames_per_leg']
            count += 1
            frames += len(rows)
            groups[key[0]] += rows
            for col in ['processing_ms', 'cpu_ms']:
                stats = cm.stat_dict([float(row[col]) for row in rows])
                maximum_delta = max(maximum_delta, *[abs(stats[k] - leg[col][k]) for k in ['mean', 'p50', 'p95', 'p99']])
        for key, rows in groups.items():
            for col in ['processing_ms', 'cpu_ms']:
                stats = cm.stat_dict([float(row[col]) for row in rows])
                maximum_delta = max(maximum_delta, *[abs(stats[k] - summary['pooled_' + key][col][k]) for k in ['mean', 'p50', 'p95', 'p99']])
    assert maximum_delta < 1e-8
    return {'legs': count, 'frames': frames, 'max_delta_ms': maximum_delta,
            'method': 'Original raw stdout CSV, per-leg and pooled conditions; no new workload'}


def generate_reports(recomputed, asynchronous, build, abba_check):
    header = (f"\n\n2026-11-29 修订交付。生产身份 G=`{G}`，AI1冻结 F=`{F}`；"
              "交付提交H指包含本次文件的提交，完整SHA见提交后离线验证记录。旧G证书和原始实验未改写。"
              "本次接续仅做离线复核、工具收尾和文档冻结；此前中断的c10已完成，不重复运行。\n\n")
    fixed = recomputed['fixed_rate_abba']
    abba = []
    for path in sorted((RAW / 'campaigns').glob('*/abba_summary.json')):
        doc = read(path); a, b = doc['pooled_A'], doc['pooled_B']
        abba.append([path.parent.name, a['total_frames'], fmt(a['processing_ms']['mean']),
                     fmt(b['processing_ms']['mean']), fmt(b['processing_ms']['mean']-a['processing_ms']['mean']),
                     fmt(a['processing_ms']['p99']), fmt(b['processing_ms']['p99']),
                     fmt(a['cpu_ms']['mean']), fmt(b['cpu_ms']['mean'])])
    fixed_rows = []
    for name, conditions in fixed.items():
        for key, item in conditions.items():
            fixed_rows.append([name.replace('c08-fixed-abba-', ''), key + ': ' + item['label'],
                               f"{item['supplied']}/{item['overwritten']}/{item['produced']}",
                               fmt(item['fps_nominal_supply_window']), fmt(item['fps_completion_window']),
                               '/'.join(fmt(item['age_ms'][q]) for q in ['p50','p95','p99']),
                               fmt(item['cpu_cores_equiv_cumulative']), fmt(item['cpu_ms_per_produced_cumulative'])])
    fixed_table = table(['区组','条件','供给/覆盖/产出','名义FPS','完成FPS','Age P50/P95/P99 ms','累计等效核数','累计CPU ms/产出'], fixed_rows)
    async_table = table(['运行','供给','产出且已验证','覆盖且无输出','状态'],
                        [[r['name'],r['submitted'],r['produced'],r['overwritten_inputs'],'pass'] for r in asynchronous['runs']])
    mem_table = table(['配置','matcher字段B','Speckle字段B及关系','去重覆盖容量'],
                      [['P0',7210496,'3969024，内部已含','7210496B / 6.876465MiB'],
                       ['P1',5722112,'2480640，内部已含','5722112B / 5.457031MiB'],
                       ['P3',3241472,'2480640，外部另加','5722112B / 5.457031MiB']])
    windows = ("统计按输入所属warmup/measured阶段归属输出。分位数直接合并两腿原始outputs.csv，"
               "不平均分位数；核时/等效核数按累计分子除累计分母。名义FPS分母为Σ(measured_inputs/输入FPS)，"
               "完成FPS分母为Σ(p5-p3)，包含结束drain。完成FPS略高于供给频率不代表超额产能。"
               "CPU窗口可能包含跨界warmup尾帧和drain工作，不能将其解释为每个measured帧精确独立核时。\n\n")
    bodies = {}
    bodies['ACCEPTANCE'] = ("## 结果与范围\n\n"
        "原GPU_ACCEPTANCE.json继续绑定G，full_acceptance/dual_platform_complete为true。常规GPU矩阵42项、"
        "补充配置20项、实际可用配置元组28个；AI2代表性安全重跑14项。AI1旧清单369条，最终51条记录含设备枚举和两个预期exit86，不能称51个成功恢复。\n\n"
        "原V2.3独立构建3035646已完成双设备70帧输出交叉对照。同步P0–P3/Profile0/1黄金与中间量证据保留。"
        "c07/c08的60次性能运行未启用黄金，旧golden_check_rc=0不能标PASS；本次c10专门补异步输出验证：\n\n" + async_table + "\n\n"
        "无覆盖的四组各覆盖全部35对输入；强制覆盖只验证产出序号对应黄金，被覆盖输入没有输出且未验证。"
        "c10不是性能实验，不能将其耗时加入旧性能表。\n\n"
        "## 源码事实\n\n"
        "run_single_frame_pipeline在调用线程顺序执行左右GPU，worker执行左Speckle，wait后才右Speckle。"
        "特征是灰度/梯度的BT六平面，不是Census。adapter-lifecycle通过重建配置，停止后start被拒绝，不是热重启。"
        "CTest名称为custom_reference_equivalence、speckle_equivalence、single_frame_pipeline、ai1_worker_lifetime。"
        "finish失败时_Exit(86)终止整个进程，注入是在真实finish完成后返回合成失败码，不证明设备丢失恢复。"
        "clFinish不返回时仍需外部监督，kill请求不能证明驱动恢复；产品同进程部署未验收。\n\n"
        "## 身份门禁\n\n"
        "同HEAD和工具/文档提交变化均核查完整已记录生产源码/Kernel/CMake身份、所选CMake配置项及全部15个生产目标哈希，"
        "不只凭HEAD或benchmark单个哈希。新producer工具单独绑定当前源码、构建缓存、目标哈希和c10记录，不能冒称仍是原G producer二进制。"
        "详见AI2_V24_DELIVERY_PROVENANCE.json和verify-closeout离线输出。")
    bodies['ABLATION'] = ("## 测试口径\n\n"
        "hover35、816×608、D128、K5、P1=200/P2=800、双侧、Speckle100/2、LR1.5、sample4；"
        "同affinity0-11、OpenCV4线程、J8/T32/R1/WG16作为主消融。P0=(0,0)、P1=(1,0)、P2=(0,1)、P3=(1,1)。"
        "Profile0为生产口径，Profile1诊断分开；全部GPU实验使用全局flock，正式ABBA连续持锁。\n\n"
        "## 从原始帧复核的全部正式区组\n\n" +
        table(['区组','帧/条件','A Mean','B Mean','B-A ms','A P99','B P99','A CPU ms','B CPU ms'],abba) + "\n\n"
        f"离线重算{abba_check['legs']}腿/{abba_check['frames']}帧，均值/分位数最大差异{abba_check['max_delta_ms']:.3g}ms。"
        "RTX P0→P3长测约19.03%改善，P99降低约8.48ms；Intel约1.00%，不宣称普适胜出。"
        "V23与P0的短测差异小且与漂移同量级，只能说未观察到明确回归，不能证明严格零性能差异。\n\n"
        "P1与overlap收益不可相加：左Speckle被隐藏后，其进一步提速不再次完整缩短关键路径。"
        "这是依赖结构与配对结果相容的解释，非经硬件相关时钟测出的实际重叠；actual_gpu_overlap_ms仍为null。\n\n"
        "Intel J5/T16核时取舍有效，但未采集驱动内部或内存控制器证据，不断言具体忙等、睡眠或带宽机理。"
        "短筛c01受顺序/动态状态影响，不能替代交叉长测。中断区组c02-formal70-abba-RTX-V23-vs-P0保留且排除，采用完整c02r1重跑。"
        "35个场景重复回放不等于上千个独立场景；结果不外推到RK3576。")
    bodies['RESOURCE_PROFILE'] = ("## 去重容量账本\n\n" + mem_table + "\n\n"
        "custom_sgbm.cpp:386–395已把speckle_.bytes()计入workspace_bytes_；stereo_depth_adapter.cpp:523–531在overlap下才报告外部post_workspace。"
        "P0→P1/P3净降1488384B=1.419434MiB，20.6419%，不是48.8%；P1和P3当前覆盖容量相同。"
        "容量按vector.capacity计，不等于RSS；resize/assign/reserve可能保留大shape历史容量；defer只跳过准备，不自动释放已有内部空间。\n\n"
        "输入、Q4/LR/Depth/debug、remap、线程栈、allocator、驱动和运行时均不在此工作区总数内。"
        "Host RSS/PSS和Device Buffer分列；共享内存可能重复映射，不能简单求和。\n\n" +
        table(['配置','Device Buffer B / MiB','正常稳态左+右launch'],[
            ['J8/T16/R1','15172556 / 14.470','156+152=308'],
            ['J8/T32/R1','20816844 / 19.852','80+76=156'],
            ['J5/T32/R1','23991756 / 22.880','99+95=194'],
            ['J8/T64/R1','32105420 / 30.618','44+40=84']]) + "\n\n"
        "## 实际驻留与归属限制\n\n"
        "原c04单腿示例：RTX P0 Peak RSS约292.465MiB，P3约291.266MiB；采样最大PSS分别289.557/288.191MiB。"
        "这些来自不同进程，不能据约1MiB差异推出精确模块因果。完整原始值保留在MASTER_METRICS，旧业务容量派生相加结果已作废。\n\n"
        "smaps中RTX驱动/设备映射RSS约147.7MiB、Intel约69.8MiB；预加载35对原始像素约33.12MiB、四张float校正表约7.57MiB。"
        "配置阶段驻留跃升与运行时初始化相伴，但不能把全部差额归驱动。匿名RSS减业务容量只是模型残差，不是精确匿名页归属；"
        "修订模型只加入去重工作区，未计数对象和allocator仍未知。短窗口快照不能证明零增长或无泄漏；PSS是采样最大值，"
        "VmHWM/ru_maxrss按来源保留，不包装为与异步RSS快照严格一致的精密测量。线程栈guard-pair分类是启发式，"
        "约12KiB差异不能当作worker的普适驻留成本。\n\n"
        "旧smaps、遥测、原始容量列不改写；新模型和各运行容量见RECOMPUTE_V2。")
    bodies['FIXED_RATE'] = ("## 方法与历史验证状态\n\n"
        "独立steady_clock供给不等待当前输出，保持真实adapter单pending替换。三项契约自测实际覆盖："
        "确定性覆盖{2,3,4}产出{1,5}；提交/消费拒绝与warmup边界；steady_clock异步循环及排空。"
        "不使用旧报告虚构的40帧/5ms三个场景描述。\n\n"
        "c07共32次探索，c08共28条配对腿，计数守恒证据保留，但这60次没有传--verify-golden-dir；黄金状态not_run。"
        "c10八次专门正确性运行状态pass，见下文，不能倒填历史验证状态。\n\n" + windows +
        "## 配对结果（V2原始输出合并）\n\n" + fixed_table + "\n\n"
        "## Intel长尾边界\n\n" + intel_tail_table(recomputed) + "\n\n"
        "分类以est_proc_start_ns=consume-processing估计开始是否晚于供给结束快照，并非另有GPU相关时钟。"
        "Intel 10FPS P3的最大Age样本常是最后sequence90：无后续输入替换，需等在途帧，再处理最后pending。"
        "例如J8-vs-J5区组J8最后两腿最大Age729.069/811.579ms，对应queue_wait405.556/364.852ms。"
        "不能把结束drain样本解释为持续供给期间多帧队列发散，也不能删掉它们隐藏收尾延迟。"
        "同时列出全窗口和供给期间估计开始的输出；每腿约20个输出，P99样本量有限。\n\n"
        "## 新增异步黄金正确性（独立，不计性能）\n\n" + async_table + "\n\n"
        f"合计{asynchronous['verified_outputs_total']}个实际输出完成Q4左右、LR、7counts和ordered Depth比对；"
        f"{asynchronous['overwritten_unverified_inputs_total']}个被覆盖输入无输出且未验证。黄金140文件身份不变。"
        "无覆盖四组各覆盖35个输入索引，过载场景只声明所产出子集。\n\n"
        "旧main为SGBM_FIXED_FPS环境控制的串行paced诊断，不是--target-fps参数，也不能承担异步验收。"
        "5/10/15/20FPS属于桌面探索档位，未定义板端产品要求。低输入频率下的耗时变化与电源状态可能相关，"
        "不能仅凭耗时差证明具体DVFS原因。")
    bodies['OPENCV_COMPARISON'] = ("## 公共边界与算法差异\n\n"
        "同hover35、校正、816×608、D128/K5/P1=200/P2=800、双侧、Speckle100/2、LR1.5、sample4和affinity0-11。"
        "OpenCV3WAY与自研三路径实现不数学等价；当前自研采用灰度/梯度BT插值平面，不是Census。"
        "OpenCV有效点约7643.5、自研约7249.8仅是覆盖率观察，不能判断真实深度精度。\n\n"
        "OpenCV1/2/4T短筛Mean约130.402/73.213/45.132ms，4T进入配对；不同线程配置各自保留核时/内存权衡。"
        "50+525 ABBA：OpenCV4T Mean42.687ms、P99 59.008ms、CPU146.610ms/帧；"
        "RTX P3/T32为32.973ms、34.192ms、41.707ms/帧。Mean约下降22.8%、CPU核时约下降71.6%。"
        "Intel P3约398ms，在本机延迟与CPU核时均不如OpenCV4T，不能因GPU路线而强行推荐。\n\n"
        "## 20FPS异步配对（合并原始输出）\n\n" + table(
            ['方案','供给/覆盖/产出','Age P99 ms','名义/完成FPS','累计等效核数','CPU ms/产出'],
            [[item['label'], f"{item['supplied']}/{item['overwritten']}/{item['produced']}",
              fmt(item['age_ms']['p99']), f"{fmt(item['fps_nominal_supply_window'])}/{fmt(item['fps_completion_window'])}",
              fmt(item['cpu_cores_equiv_cumulative']), fmt(item['cpu_ms_per_produced_cumulative'])]
             for item in fixed['c08-fixed-abba-RTX-20fps-OpenCV-vs-P3'].values()]) + "\n\n" + windows +
        "该c08性能运行未启用黄金。Age P99约73.757→34.580ms，方向保持；不再使用平均单腿分位数的旧73.449/34.458。"
        "新增c10仅验证自研P0/P3异步输出等价，不把OpenCV与自研互作黄金。\n\n"
        "## 选择边界\n\n"
        "RTX P1提供串行低核时候选，P3/T32提供低延迟均衡候选，T64以额外约10.77MiB Device Buffer换低延迟。"
        "OpenCV有更低Host RSS和无GPU依赖价值。Intel J5/T16保留资源研究意义，不作为本机性能赢家。"
        "不将跨不同实验的指标拼成严格Pareto支配证明；目标板选择须重测。")
    bodies['RK3576_READINESS'] = ("## 阶段判断\n\n"
        "桌面数据与修订交付可作为独立benchmark板测准备输入，但未连接板端、未SSH、未创建V2.5，"
        "未修改产品默认OpenCV或默认开关0/0。不签发板端通过，也不放行VIO/导航同进程部署。\n\n"
        "历史板端OpenCV NEON2T Mean566.769ms、CPU1106.190ms/帧；自研NEON872.995/1708.051ms；"
        "GPU V2.0 preview1931.524/71.147ms。配置/线程/热状态不完全配对，OpenCV2T不是极限，"
        "V2.0源码/二进制映射需重建，不能无依据称旧preview非流式或唯一带宽瓶颈。\n\n"
        "以G生产源码为候选，执行前采用AI1最新离线计划：\n"
        "`/home/cxt/SB/zjl_uav/sgbm-benchmark-v2.4-ai1-safety/AI1_V24_RK3576_OFFLINE_PLAN.md`\n\n"
        "重新构建715c4d0基线、独立V2.3、OpenCV NEON1/2/4T；P0/P1/P3主测、P2按归因需要，"
        "J5/T16/SUB16/无BIDIR按资源或正确性证据补。正确性先于性能，采集CPU/GPU/DMC频率、温度、"
        "可用内存/CMA及实际Buffer。桌面runner的设备选项/路径/遥测不能原样套Mali。\n\n" + mem_table + "\n\n"
        "上述容量不是板端RSS或内存预算保证；RK3576最新版延迟、CPU核时、竞争和深度质量未知，"
        "删除所有未经板测的ARM毫秒预测。实际CL能力按驱动查询，不把preferred_multiple/private_mem作为微架构证明。\n\n"
        "_Exit(86)会终止整个进程，外部watchdog也不能证明设备恢复；同进程VIO/导航风险需另行隔离设计。"
        "真实测距质量需带距离真值场景，内部等价不替代精度验证。")
    commands = '\n\n'.join('```bash\n' + shlex.join(step['command']) + '\n```'
                               for step in build['steps'].values())
    bodies['HANDOFF'] = ("## 冻结关系\n\n"
        "G标识生产算法与旧验收；H为本次工具、修订报告、证据索引的交付提交。H生产源码/Kernel相对G零差异。"
        "完整H在提交后由 `git rev-parse HEAD` / 离线verify结果读取；清单不自嵌所在提交哈希，避免自引用。"
        "AI1收尾提交4bad14ddb50f1abe5c8ff9df4a61bfce4391807e已读取，未改AI1文件。\n\n"
        "## 交付入口\n\n"
        "七份主报告全部修订，另有CORRECTIONS；AI2_V24/下RECOMPUTE_V2、ASYNC_CORRECTNESS、DELIVERY_PROVENANCE、"
        "EVIDENCE_INDEX_V2、ORIGINAL_ABBA_RECHECK及SHA256SUMS。MASTER_METRICS和旧GPU_ACCEPTANCE保持历史原样。"
        "旧文档与旧二进制保存在pre-revision-snapshot-G，接续前半成品在resumed-closeout-input-snapshot；"
        "它们和原始campaign不清理。\n\n"
        "## 原G构建命令（归档复现说明，不要求重新运行）\n\n" + commands + "\n\n"
        "以上直接取自BUILD_MANIFEST，包括共享workspace、scratch复用关闭、horizontal/feature/context选项及sgm_micro目标。"
        "当前producer因黄金状态记录修订已单独重建，缓存与二进制身份见DELIVERY_PROVENANCE；不冒称它与原producer相同。"
        "代码/配置可复现，不保证不同环境下二进制字节一致；新构建产物须重新记录身份并按范围验证。\n\n"
        "## 离线核验（不启动GPU/构建）\n\n"
        "```bash\npython3 v2.4-ai2-tools/finalize_closeout.py verify --require-clean\n```\n\n"
        "离线检查清单、原始证据hash、生产源码/所有目标/缓存、当前producer、黄金/输入身份、c10逐项结果及G→H只改工具文档。"
        "输出包含实际H；如需保存，请写到新的experiment-build或外部交付目录，不改旧证书。\n\n"
        f"接续收尾没有新增正式性能实验。原{abba_check['legs']}腿/{abba_check['frames']}帧复算成立；"
        f"c10已有8组/{asynchronous['verified_outputs_total']}个产出通过。下一步仅准备独立板测，实际执行等用户授权。")
    bodies['CORRECTIONS'] = ("## 修订清单\n\n" + table(['问题','修订'],[
        ['内部Speckle重复计数','6.876→5.457MiB，20.6419%；P1/P3当前容量相同'],
        ['平均单腿分位数冒充合并','合并原始outputs.csv；20FPS Age P99 73.7569924→34.57981491ms'],
        ['运行比率直接平均','累计CPU/累计墙钟、累计CPU/累计产出，名义与完成FPS分列'],
        ['60次性能运行黄金默认rc0','历史状态not_run；新增c10八组专门黄金验证，未倒填旧结果'],
        ['虚构Census/worker GPU/热重启/API','以实际BT平面、left Speckle worker、重建生命周期和源码函数为准'],
        ['24补充项/launch错误','20补充项；T16/T32/J5/T64总launch308/156/194/84'],
        ['旧AI1清单数量与用例范围','369条校验；51条记录含枚举和2个预期86'],
        ['旧板端核时和预测','OpenCV1106.190ms/帧；删除ARM毫秒预测和内存预算保证'],
        ['零回归/零增长/驱动机理过度结论','仅观察范围内结果；短样本与代理指标边界明确'],
        ['未提交工具无法从G复现','H提交实际工具，旧G证书不改，严格生产等价和工具补验分开绑定']]) + "\n\n"
        "## 修订边界\n\n"
        "本次工具允许修订，生产源码不动。未删除旧失败、中断、原始CSV、日志或旧证书。"
        "七份报告是最终重写版本，替代零散文本替换稿；revise_reports_v2.py仅保留为历史迁移脚本，不是最终报告生成入口，勿再次覆盖本版。"
        "新生成入口为finalize_closeout.py prepare，verify模式仅只读检查。\n\n"
        "AI1收尾确认的容量复用、fail-stop全进程影响和watchdog限制已纳入。新producer检查状态区分not_run/pass/fail；"
        "run_async_correctness.py未来汇总还须检查覆盖预期和验证产出数。本次既有八项数据均逐项满足，不需要重跑。\n\n"
        "## 局限仍然存在\n\n"
        "真实设备丢失/驱动挂死恢复、长期泄漏、实际GPU/Host相关时钟、实拍深度真值、多模块同进程故障隔离与RK3576最新版结果均未证明。"
        "这次工具/文档收尾不扩张上述验收范围。")
    for key, body in bodies.items():
        (ROOT / f'AI2_V24_{key}.md').write_text(f'# AI2 V2.4 {key} 修订交付' + header + body + '\n')


def intel_tail_table(recomputed):
    rows = []
    for name, conditions in recomputed['fixed_rate_abba'].items():
        if 'Intel' not in name:
            continue
        for key, item in conditions.items():
            steady, drain = item['age_ms_started_during_supply'], item['age_ms_started_in_end_drain']
            rows.append([name.replace('c08-fixed-abba-', '') + '/' + key,
                         fmt(item['age_ms']['p99']), fmt(steady['p99']), fmt(steady['max']),
                         item['outputs_started_in_end_drain'], fmt(drain['max'])])
    return table(['区组/条件','全输出Age P99','供给期间估计开始P99','该子集最大','drain开始输出数','drain子集最大'],rows)


def prepare():
    assert_production_unchanged()
    asynchronous = collect_async()
    write(OUT / 'AI2_V24_ASYNC_CORRECTNESS.json', asynchronous)
    abba_check = audit_abba()
    write(OUT / 'AI2_V24_ORIGINAL_ABBA_RECHECK.json', abba_check)
    recomputed = read(OUT / 'AI2_V24_RECOMPUTE_V2.json')
    build = read(RAW / 'BUILD_MANIFEST.json')
    generate_reports(recomputed, asynchronous, build, abba_check)

    paths = set()
    old_index = read(OUT / 'AI2_V24_EVIDENCE_INDEX.json')
    for entry in old_index['entries']:
        path = ROOT / entry['relative_to_worktree']
        assert cm.sha256_file(path) == entry['sha256']
        paths.add(path)
    for name, metadata in recomputed['raw_evidence'].items():
        path = ROOT / name
        assert cm.sha256_file(path) == metadata['sha256']
        paths.add(path)
    for summary_path in (RAW / 'campaigns').glob('*/abba_summary.json'):
        for leg in read(summary_path)['legs'].values():
            folder = summary_path.parent / 'runs' / leg['run_name']
            for name in ['stdout.csv','stderr.log','metadata.json','process.time','sample.smaps']:
                if (folder / name).is_file(): paths.add(folder / name)
    c10 = RAW / 'campaigns/c10-async-golden-correctness'
    paths.update(path for path in c10.rglob('*') if path.is_file())
    paths.update(path for path in (RAW / 'pre-revision-snapshot-G').rglob('*') if path.is_file())
    paths.update(path for path in (RAW / 'resumed-closeout-input-snapshot').rglob('*') if path.is_file())
    paths.update(ROOT / f'AI2_V24_{key}.md' for key in REPORTS)
    paths.update(path for path in (ROOT / 'v2.4-ai2-tools').iterdir() if path.is_file())
    paths.update(path for path in OUT.glob('*.json') if path.name not in [
        'AI2_V24_DELIVERY_PROVENANCE.json','AI2_V24_EVIDENCE_INDEX_V2.json'])
    index = {'schema':'sgbm-v24-ai2-evidence-index-v2','production_G':G,
             'entries':[{'path':str(path.relative_to(ROOT)), 'bytes':path.stat().st_size,
                         'sha256':cm.sha256_file(path)} for path in sorted(paths)]}
    write(OUT / 'AI2_V24_EVIDENCE_INDEX_V2.json', index)
    stamp = read(RAW / 'GPU_ACCEPTANCE.json')
    provenance = {'schema':'sgbm-v24-ai2-delivery-provenance-v2','production_commit_G':G,'ai1_F':F,
        'prepared_from_head':git('rev-parse','HEAD'),
        'delivery_commit_H_resolution':'git log -1 --format=%H -- AI2_V24/AI2_V24_DELIVERY_PROVENANCE.json (containing commit; not embedded to avoid self-reference)',
        'original_acceptance_sha256':cm.sha256_file(RAW / 'GPU_ACCEPTANCE.json'),
        'original_acceptance_is_archival_G_not_reissued':True,
        'production_sources_sha256':cm.git_worktree_identity(ROOT)['production_sources_sha256'],
        'production_targets':cm.collect_target_hashes(cm.BUILD_V24),
        'production_selected_cmake_cache':cm.parse_cmake_cache(cm.BUILD_V24),
        'producer_old_G_binary_sha256':stamp['ai2_targets']['ai2_fixed_rate_benchmark']['sha256'],
        'current_ai2_targets':cm.collect_target_hashes(cm.BUILD_AI2),
        'current_ai2_selected_cmake_cache':cm.parse_cmake_cache(cm.BUILD_AI2),
        'full_cmake_cache_sha256':{str((directory/'CMakeCache.txt').relative_to(ROOT)):cm.sha256_file(directory/'CMakeCache.txt')
                                   for directory in [cm.BUILD_V24,cm.BUILD_AI2,cm.BUILD_V23_REF]},
        'new_async_evidence_sha256':cm.sha256_file(OUT / 'AI2_V24_ASYNC_CORRECTNESS.json'),
        'evidence_index_v2_sha256':cm.sha256_file(OUT / 'AI2_V24_EVIDENCE_INDEX_V2.json'),
        'tools_source_sha256':{str(path.relative_to(ROOT)):cm.sha256_file(path)
                               for path in sorted((ROOT/'v2.4-ai2-tools').iterdir()) if path.is_file()},
        'original_producer_preserved_at':'experiment-build/v2.4-ai2-results/pre-revision-snapshot-G/ai2_fixed_rate_benchmark.v1',
        'historical_producer_golden_status':'c07/c08 not_run; new c10 pass',
        'scope':'Tool/doc-only delivery. No new formal performance, board connection, SSH, product change or G certificate relabeling.'}
    write(OUT / 'AI2_V24_DELIVERY_PROVENANCE.json', provenance)
    delivered = [ROOT / f'AI2_V24_{key}.md' for key in REPORTS]
    delivered += sorted(OUT.glob('*.json'))
    delivered += [path for path in sorted((ROOT/'v2.4-ai2-tools').iterdir()) if path.is_file()]
    (OUT / 'SHA256SUMS').write_text(''.join(cm.sha256_file(path)+'  '+str(path.relative_to(ROOT))+'\n'
                                         for path in delivered))
    print(json.dumps({'prepared':True,'async_runs':8,'verified_outputs':asynchronous['verified_outputs_total'],
                      'original_abba_recheck':abba_check,'indexed_files':len(paths)},ensure_ascii=False))


def verify(require_clean):
    if require_clean:
        assert not git('status','--porcelain'), 'Worktree not clean'
    equivalence = assert_production_unchanged()
    provenance = read(OUT/'AI2_V24_DELIVERY_PROVENANCE.json')
    assert cm.sha256_file(RAW/'GPU_ACCEPTANCE.json') == provenance['original_acceptance_sha256']
    assert cm.sha256_file(OUT/'AI2_V24_EVIDENCE_INDEX_V2.json') == provenance['evidence_index_v2_sha256']
    index = read(OUT/'AI2_V24_EVIDENCE_INDEX_V2.json')
    for entry in index['entries']:
        assert cm.sha256_file(ROOT/entry['path']) == entry['sha256'], entry['path']
    for path, digest in provenance['tools_source_sha256'].items():
        assert cm.sha256_file(ROOT/path) == digest, path
    for path, digest in provenance['full_cmake_cache_sha256'].items():
        assert cm.sha256_file(ROOT/path) == digest, path
    assert cm.collect_target_hashes(cm.BUILD_AI2) == provenance['current_ai2_targets']
    assert cm.sha256_file(OUT/'AI2_V24_ASYNC_CORRECTNESS.json') == provenance['new_async_evidence_sha256']
    asynchronous = collect_async()
    assert asynchronous == read(OUT/'AI2_V24_ASYNC_CORRECTNESS.json')
    checked = 0
    for line in (OUT/'SHA256SUMS').read_text().splitlines():
        digest,path = line.split(maxsplit=1)
        assert cm.sha256_file(ROOT/path.strip()) == digest,path
        checked += 1
    cm.verify_dataset_integrity()
    for device in ['RTX','Intel']:
        camp.require_acceptance_gate(RAW,device,cm.config_tuple_key(device,'J8',32,1,16,'P3'))
    changed = git('diff','--name-only',G,'HEAD').splitlines()
    assert all(path.startswith(('v2.4-tools/','v2.4-ai2-tools/','AI2_V24/','AI2_V24_')) for path in changed), changed
    report = {'verified':True,'current_HEAD_H':git('rev-parse','HEAD'), 'production_G':G,
              'production_identity':equivalence,'manifest_entries_checked':checked,
              'indexed_files_checked':len(index['entries']),'async_runs_checked':8,
              'raw_data_and_G_certificate_preserved':True,'worktree_clean':not git('status','--porcelain'),
              'new_workload_executed':False}
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','verify'])
    parser.add_argument('--require-clean',action='store_true')
    args = parser.parse_args()
    prepare() if args.action == 'prepare' else verify(args.require_clean)
