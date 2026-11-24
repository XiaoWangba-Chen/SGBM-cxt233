#!/usr/bin/env python3
from pathlib import Path
import csv,glob,hashlib,json,math,re
R=Path(__file__).resolve().parent
all_entries=[]
for file in sorted(R.glob('results-*/summary.json')):
    for item in json.loads(file.read_text()):
        item['_run']=file.parent.name
        # Keep historical diagnosis as separately labeled evidence.
        all_entries.append(item)
def group(suite):return [e for e in all_entries if e['_run'].startswith('results-'+suite+'-locked-') and not e.get('verify')]
def latest(items):
    d={}
    for e in items:d[(e['label'],e.get('input_provenance_sha256','legacy'))]=e
    return list(d.values())
fair=latest(group('fair'))+latest(group('extra'));chosen=latest(group('chosen'));hover=latest(group('hover497'));candidates=latest(group('candidates'))
diag=latest([e for e in group('diagnose') if 'data-hover35' in ' '.join(e['command'])])
verify=[e for e in all_entries if e.get('verify')]
for checked in verify:
    measured=[e for e in all_entries if not e.get('verify') and e.get('build')==checked['build'] and 'data-hover' in ' '.join(e['command'])]
    if measured and any(e['binary_sha256']!=checked['binary_sha256'] for e in measured):
        raise RuntimeError('Correctness/performance binary mismatch: '+checked['build'])
lines=[]
def put(s=''):lines.append(s)
def table(headers,rows):
    put('| '+' | '.join(headers)+' |');put('| '+' | '.join(['---']*len(headers))+' |')
    for row in rows:put('| '+' | '.join(map(str,row))+' |')
    put()
def mean(e,key):return e[key]['mean']
def shape(e):return f"{round(816*e['scale'])}×{round(608*e['scale'])} D{e['disparities']}"
def metricrow(e):return [e.get('build','base')+'/'+e['backend']+f" T{e['threads_requested']} M{e['parallel_mode']}",shape(e),*[f"{e['processing_ms'][p]:.2f}" for p in ['mean','p50','p95','p99']],f"{mean(e,'cpu_ms'):.2f}",f"{e['peak_rss_mib']:.1f}",f"{e['valid_fraction']:.2%}",f"{e['lr_reject_fraction']:.2%}",e['threads_observed_max'],e['threads_cpu_ticks_observed']]
headers=['组','尺寸','延迟均值 ms','p50','p95','p99','平均 CPU core-ms','峰值 RSS MiB','有效覆盖率','LR拒绝率','最多OS线程','有CPU活动线程']
put('RK3576 自研SGBM下一阶段实验报告（2026-11-23，Asia/Shanghai）')
put()
put('状态：仅记录已完成的板端实测。未证明绝对深度精度、硬同步或近距离障碍物检测可靠性；保持OpenCV默认后端，实验开关默认关闭。')
put('历史基线未修改：816×608 D128 OpenCV T4 558.86 ms、Scalar 988.81 ms、NEON 1022.93 ms；408×304 D64 OpenCV T4 40.43 ms、NEON 153.28 ms。历史未绑核，本轮与历史不构成单变量优化归因。')
put()
put('1. 数据与协议')
put('主要实验使用用户指定的20261111-013220悬停录制：497对，均匀选35对（前5预热、后30统计）；另有497对全回放（前5预热、后492统计）。原始时间戳与PNG SHA256在data-hover35/provenance.json、data-hover497/provenance.json。该录制hardware_sync=false，497对时间差389–602 µs，标定关联未验证，无深度/障碍物真值。')
put('早期非locked结果用于诊断，不能与正式结果混表：历史录制与悬停数据不同，且未锁频批次在连续负载下出现1200–2208MHz变化。正式公平比较、消融和Reference使用hover35及同一固定频率；旧批次保留但不参与排名。')
put('板端原生GCC 11.4、AArch64、OpenCV 4.5.4；各自研候选均Release -O3 -DNDEBUG -g，差异仅为命名实验宏。CPU统一taskset 4-7；监控脚本在0-3，100ms采样频率温度与实际线程。正式组临时固定大核1608MHz、小核1008MHz，保留温控；每组检查采样大核频率全部为1608MHz，否则停止且不排名。测试后恢复原始策略（frequency-original.json及frequency-restore-observed.json）。原始策略与温区记录见evidence/state.json，各组telemetry.json保存频率温度。OpenCV公共库未重编译，其完整构建信息另存；不能声称与自研使用完全相同的库构建参数。')
put('延迟是原适配器计时，包含双图remap、左右匹配、LR、量程过滤和深度点生成；加载、解码、缩放、标定映射初始化不计时。CPU core-ms是CLOCK_PROCESS_CPUTIME_ID累计所有线程的时间，含提交/调度至完成；RSS是进程峰值，包含预加载图像。三者不可互换。阶段计时与无阶段计时的正式延迟测试分开。30帧p99只是样本内插值，不能作为稳定的尾延迟保证。')
put('Scalar表示可移植C++，允许GCC自动向量化；并非禁用NEON指令。NEON为显式内核选择，运行时dispatch日志包含neon/avx2/narrow及实验宏，AArch64无静默回退。OpenCV选择MODE_SGBM_3WAY并记录构建信息；其库内每个热循环的具体SIMD路径未单独插桩，运行时热循环选择证据待测。未引用x86 AVX2性能。')
put()
put('2. Scalar/NEON逐阶段（同版本、同输入、串行、T1，ms/帧）')
stages=['prep','bt','window','convert','aggregate','select','speckle']
rows=[]
for scale,D in [(1,128),(.5,64)]:
    pair={e['backend']:e for e in diag if e['scale']==scale and e['disparities']==D}
    if len(pair)!=2:continue
    for side in ['left','right','左右合计']:
        for stage in stages:
            sums={b:(mean(e,f'left_{stage}_ms')+mean(e,f'right_{stage}_ms') if side=='左右合计' else mean(e,f'{side}_{stage}_ms')) for b,e in pair.items()}
            rows.append([shape(pair['scalar']),side,stage,f"{sums['scalar']:.3f}",f"{sums['neon']:.3f}",f"{sums['scalar']/sums['neon']:.3f}×"])
table(['尺寸','方向','阶段','Scalar ms','NEON ms','Scalar/NEON'],rows)
put('convert单列int32窗口成本转int16状态；聚合耗时不重复包含此转换。preprocess包含特征生成及目标x反序布局。初始化、分配、未归类开销及remap/后处理另计，不能将阶段和直接当作端到端延迟。')
put()
put('左右并行阶段诊断（阶段计时单列，不参与正式延迟排名）')
parallel=latest(group('parallel_profile'))
table(['构建','尺寸','平均 ms','平均 core-ms',*stages],[[e['build'],shape(e),f"{mean(e,'processing_ms'):.2f}",f"{mean(e,'cpu_ms'):.2f}",*[f"{mean(e,'left_'+stage+'_ms')+mean(e,'right_'+stage+'_ms'):.2f}" for stage in stages]] for e in parallel])
put('表内阶段值是左右各自墙钟耗时之和，双向并行时相互重叠，不能求和当作端到端延迟，也不能作为CPU core-ms。它们可用于定位并行后哪段墙钟耗时增加，硬件争用原因仍需可靠PMU。')
put()
put('3. 独立候选消融（每项相对base只改变一个宏，combined为组合候选）')
table(['候选','尺寸','平均 ms','平均 core-ms','BT ms(左右)','聚合 ms(左右)','选择 ms(左右)','RSS MiB'],[[e['build'],shape(e),f"{mean(e,'processing_ms'):.2f}",f"{mean(e,'cpu_ms'):.2f}",f"{mean(e,'left_bt_ms')+mean(e,'right_bt_ms'):.2f}",f"{mean(e,'left_aggregate_ms')+mean(e,'right_aggregate_ms'):.2f}",f"{mean(e,'left_select_ms')+mean(e,'right_select_ms'):.2f}",f"{e['peak_rss_mib']:.1f}"] for e in candidates])
put('base：历史算法开关；bt16：SGM_NEON_BT16=1，BT在16个uint8 lane完成区间距离后只在输出扩展；cache：SGM_OPT_CACHE_MIN=1；fuse：SGM_OPT_FUSE=1；window：SGM_NEON_WINDOW=1，仅窗口显式NEON；combined：bt16+cache+fuse。全部默认OFF。')
put('micro-*.csv使用实际生产函数，区分热缓存BT、窗口、单路径递推、整行聚合、WTA核心、32→16转换及空工作线程往返。微基准不等于整图性能。窗口/状态的大量load/store与窄化流量可由源码核对，但不能直接当作DRAM流量或缓存未命中实测。')
put()
put('4. OpenCV公平比较与固定左右并行')
table(headers,[metricrow(e) for e in fair])
put('M0串行；M1调用线程算左图、一个持久工作线程算右图；M2两个持久线程分别计算，调用线程等待。左右匹配器各自持有特征、ring、路径状态、输出和过滤缓冲。工作线程按帧复用，不创建逐帧std::async/线程。路径公式、扫描依赖、唯一性、子像素和speckle/LR规则未因并行改变。')
put('“单线程”表示匹配计算线程数或cv::setNumThreads(1)，进程仍有SDK调度线程；实际OS线程数与活动线程数在表中。M2是额外调度结构的对照，匹配计算并行度仍为2，未实现4路计算拆分。')
put()
put('固定线程调度观测（从逐帧计时计算，非纯OS调度器CPU成本）')
rows=[]
for e in fair+chosen:
    if e['backend']!='neon' or (e['scale'],e['disparities']) not in [(1,128),(.5,64)]:continue
    raw=list(csv.DictReader((R/e['_run']/(e['label']+'.csv')).open()))
    overhead=[]
    for row in raw:
        l=float(row['left_ms']);r=float(row['right_ms']);total=float(row['pair_ms'])
        overhead.append(total-(l+r if e['parallel_mode']==0 else max(l,r)))
    rows.append([e['build'],shape(e),e['parallel_mode'],f"{sum(overhead)/len(overhead):.4f}",f"{mean(e,'voluntary_cs'):.2f}",f"{mean(e,'involuntary_cs'):.2f}"])
table(['构建','尺寸','模式','pair残差均值 ms','自愿切换/帧','非自愿切换/帧'],rows)
put('M0残差=pair-left-right；M1/M2残差=pair-max(left,right)，包含派发、唤醒、等待、起止不同步与计时开销。左右各自运行时间包含OS抢占，不能通过此残差严格隔离调度器成本。空任务roundtrip另在micro-*.csv。')
put()
put('5. 组合候选：分辨率/视差范围及线程消融')
table(headers,[metricrow(e) for e in chosen])
put('像素尺度：全尺寸K=5、P1=200、P2=800、speckle面积100、range=2、LR=1.5px、采样步长4；半尺寸K=3（2.5取最近合法奇数）、P1=72、P2=288、面积25、range=1、LR=0.75px、步长2。无量纲uniqueness=10、三路径、metric深度0.4–8m不变。内参随尺寸缩放，畸变和外参不变。支持窗口的奇数取整使物理窗口只近似相等。')
geometry_rows=[]
seen_shapes=set()
for e in fair:
    label=shape(e)
    if label in seen_shapes:continue
    logfile=R/e['_run']/(e['label']+'.log')
    match=re.search(r'geometry fx=([0-9.e+-]+) baseline_m=([0-9.e+-]+) search_near_m=([0-9.e+-]+)',logfile.read_text())
    if match:
        seen_shapes.add(label);fx,baseline,near=map(float,match.groups())
        geometry_rows.append([label,f"{fx:.6f}",f"{baseline:.9f}",f"{near:.6f}","8.0"])
table(['尺寸','rectified fx px','基线 m','名义搜索近端 m','配置远端 m'],geometry_rows)
put('D128全尺寸与D64半尺寸为对应物理搜索范围；固定分辨率减少D会丢失近距离搜索能力。D128半尺寸扩展近距范围。必须依据geometry日志中的fB/(D-1)检查各组近端，不能宣称所有五组都有相同的0.4m可达性；公平精度比较只可在共同可搜索的距离与视场内进行。本轮没有真值，未将覆盖率差异解释为精度提升。')
put('有效覆盖率=量程内通过LR并产出深度点数/ROI采样数；LR拒绝率=不一致数/左视差>0且右投影在ROI内的候选数，另存right_outside。各项逐帧分子分母均在CSV。')
put()
put('6. 用户录制497对全回放')
table(headers,[metricrow(e) for e in hover])
put('全回放与35对均匀样本的RSS不同，因为预加载图像数量不同；只能在各自相同输入规模内比较RSS。此处492个统计帧的p95/p99仍限于该段离线录制，无VIO、规划、采集并发负载。')
put()
put('逐组CPU频率与温度观测（100ms采样，策略与温区类型另见evidence/state.json）')
rows=[]
for e in fair+chosen+hover+candidates:
    file=R/e['_run']/(e['label']+'.telemetry.json')
    samples=json.loads(file.read_text())
    freq=[int(v)/1000 for t in samples for k,v in t['sensors'].items() if k.endswith('policy4/scaling_cur_freq')]
    temp=[int(v)/1000 for t in samples for k,v in t['sensors'].items() if k.endswith('thermal_zone1/temp')]
    rows.append([e['_run'].split('-')[1]+'/'+e['label'],f"{min(freq):.0f}–{max(freq):.0f}" if freq else '待测',f"{min(temp):.1f}–{max(temp):.1f}" if temp else '待测'])
table(['组','大核 MHz 范围','thermal_zone1 °C范围'],rows)
put('scaling_cur_freq是sysfs采样值，不能代替逐周期有效频率；采样可能漏掉短暂降频。相同CPU亲和性并不消除所有系统后台干扰，未执行实时调度或离线其他服务。')
put()
put('7. 正确性、汇编与未完成验收')
rows=[]
for build in ['base','bt16','cache','fuse','window','combined']:
    logs=(R/f'tests-{build}.log')
    matched=[e for e in verify if e['build']==build]
    rows.append([build,'通过' if logs.exists() and '100% tests passed' in logs.read_text() else '待测',len(matched),sum(e.get('reference_comparisons',0) or 0 for e in matched),'通过' if matched and all(e['exit_code']==0 for e in matched) else '待测'])
table(['候选','Reference中间量/NEON内核测试','整图组数','左右整图逐像素比较次数','整图结果'],rows)
for build in ['base','combined']:
    file=R/f'tests-asan-{build}.log'
    put(f"ASan/UBSan {build}: "+('通过' if file.exists() and '100% tests passed' in file.read_text() else '待测')+'；管线M0/M1/M2日志单独保留，sanitize二进制不用于性能排名。')
put('未抑制的首次LeakSanitizer检查在系统OpenCV/TBB初始化栈报告792字节/3对象，原始失败见tests-asan-base-unsuppressed.log。随后仅对tbb::interface7::internal::task_arena_base::internal_initialize栈启用LSan抑制（tbb-lsan.supp），地址/UB与其余泄漏检查仍启用。通过结果必须连同此限制阅读，不能声称系统依赖无泄漏。')
put('每个性能条目记录custom_benchmark SHA256；Reference校验使用完全相同的Release可执行文件。逐像素校验覆盖本轮选定35对的全部像素、左右两图，含预热帧。497对全体×五组×全部模式的Reference整图校验：待测。独立候选检查D128全尺寸和D64半尺寸，base/combined额外检查全部五组、Scalar与NEON及M0/M1/M2。正确性阶段最多同时执行两个独立配置进程，其CPU/RSS/延迟不参与性能排名；性能阶段各组串行独占运行。Reference缓存校验输入、标定、独立Reference源码SHA256。')
put('evidence/DIAGNOSIS.txt结合assembly-*.txt、assembly-matcher-*.txt与vectorization.txt解释BT退化，保留原生ARM反汇编和GCC向量化报告。perf-hardware.txt事件有效运行比例仅约0.08%，缩放数字不作可靠硬件实测使用，逐阶段cycles、instructions、cache-miss和DRAM带宽均为待测。perf-software.txt中的零切换/迁移不作为有效证据；逐帧voluntary/involuntary context switch以CSV的getrusage差值为准。禁止用源码字节量代替DRAM计数。')
put('待测：深度绝对误差、近距离障碍物漏检/召回、遮挡/低纹理场景的真值质量、硬同步数据、标定关联验证、长时间热稳态、VIO/规划并发、功率；本轮无法通过“不降低近距离障碍物检测可靠性”这一验收项。OpenCV与自研算法输出本就不同，Reference逐像素一致仅证明自研优化不改变其既定数学结果。')
put()
put('8. 维护建议')
put('保留自研作为显式选择的实验后端，继续维护是否值得以本报告中同输入的延迟、累计CPU时间与质量门槛共同判断。若组合候选在目标分辨率仍落后OpenCV或没有可验收的质量优势，不宜继续投入广泛SIMD改写；优先补齐真值与近距离障碍物测试。固定左右并行降低延迟的同时可能增加占用核数、缓存竞争和累计CPU时间，不能据此声称CPU开销下降。')
put('不将减小D或降低分辨率作为无条件优化；近距搜索范围与有效覆盖的损失必须单独验收。当前OpenCV默认后端保持不变，所有实验只存在于next-20261123/source快照。')
put()
put('复现：板端/home/hzhy/sgbm-benchmark/next-20261123；先build_candidates.sh、run_sanitizers.sh，再设置SGBM_DATA_DIR运行run_experiments.py。run_all.sh保留完整顺序；不可与编译、Reference校验或其他性能组并发。历史源码和板端构建已分别归档；historical-sha256.json供核对。')
(R/'REPORT.txt').write_text('\n'.join(lines)+'\n')
flat=[]
for e in fair+chosen+hover+candidates:
    flat.append({'run':e['_run'],'label':e['label'],'binary_sha256':e['binary_sha256'],'shape':shape(e),'mean_ms':mean(e,'processing_ms'),'p50_ms':e['processing_ms']['p50'],'p95_ms':e['processing_ms']['p95'],'p99_ms':e['processing_ms']['p99'],'cpu_core_ms':mean(e,'cpu_ms'),'rss_mib':e['peak_rss_mib'],'coverage':e['valid_fraction'],'lr_reject':e['lr_reject_fraction']})
if flat:
    with (R/'performance-tables.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=flat[0]);writer.writeheader();writer.writerows(flat)
print('Report:',R/'REPORT.txt','groups',len(flat),'verified groups',len(verify))
