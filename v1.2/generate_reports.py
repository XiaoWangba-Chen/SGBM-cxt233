#!/usr/bin/env python3
from pathlib import Path
import csv,json,statistics,hashlib
R=Path(__file__).resolve().parent;ROOT=R.parent;O=R/'results'
B=['opencv','scalar','avx2','clbt','clblock'];names={'opencv':'OpenCV 3WAY','scalar':'自研 Scalar','avx2':'自研 AVX2','clbt':'GPU BT + CPU AVX2 后续','clblock':'GPU BT+Block(uint16) + CPU AVX2 后续'}
def load(n):return json.loads((O/(n+'.json')).read_text())
def table(headers,rows):return '\n'+'| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)+'\n'
def f(x):return f'{x:.3f}'
def metric(d,k):return d[k]['mean']
def stage(d,k):return d['stages'][k]['mean']
def write(name,text):(ROOT/name).write_text(text)
long={b:load(f'long-{b}-t4') for b in B};single={b:load(f'long-{b}-t1') for b in B[:3]};short={b:{mode:load(f'short-{b}-{mode}') for mode in ['plain','profile']} for b in B};selected=load('selected');q4=load('q4-summary')
sweep=list(csv.DictReader((O/'sweep.csv').open()));trans=list(csv.DictReader((O/'transfer.csv').open()));upload=list(csv.DictReader((O/'upload.csv').open()))
def tr(kind,n,field,mode='reuse'):
 a=[float(r[field]) for r in trans if r['kind']==kind and int(r['bytes'])==n and r['mode']==mode];assert a,(kind,n,field);return statistics.median(a)
def micro(block,tile,layout,wg,download=False):return next(r for r in sweep if r['kind']=='resident' and int(r['block'])==block and int(r['tile'])==tile and int(r['layout'])==layout and int(r['wg'])==wg and int(r['download'])==download)
common='''日期：2026-11-24（Asia/Shanghai）。实验分支 `experiment/opencl-bt-block-v1.2`；源码/工具/原始结果在 `v1.2/`。本机 i7-13650HX + RTX 4060 Laptop，GCC11.4、OpenCV4.5.4，Release `-O3 -DNDEBUG`。OpenCL C 1.2，不用 NVIDIA 扩展。全部阶段时间若未另注明，均为左右两遍匹配合计。

统一配置：hover35，816×608 Gray8，D128、K5、P1=200/P2=800、3路径、cap63、uniqueness10、speckle100/range2，LR1.5px，采样步长4。PNG 在计时前预加载，校正映射预建；`processing_ms` 包含双目 remap、左右匹配、LR及深度点生成；`submit_wait_ms` 再包含 SDK 调度与等待。最终测试统一绑定逻辑 CPU0–11（6个P核及其超线程），OpenCV线程配置1或4；未锁频、未关闭桌面其他进程。长测每组50预热+525统计，525=15×35；50帧预热后从序列第15张继续循环，完整覆盖15轮。增加的是计时样本，独立图像仍35对。

'''
summary=table(['版本(t4)','Mean ms','Median ms','P95 ms','P99 ms','CPU ms/帧','CPU %(100%=一逻辑核)','RSS MiB','观测进程显存峰值MiB'],[[names[b],*[f(long[b]['processing_ms'][k]) for k in ['mean','median','p95','p99']],f(metric(long[b],'cpu_ms')),f(long[b]['cpu_percent_one_core']),f(long[b]['rss_mib']),f(long[b]['gpu_process_peak_mib'])] for b in B])
write('CPU_BASELINE_UPDATE.md','# CPU 基线更新\n\n'+common+'''已开放 `avx2` 参数：适配器把显式选择映射到原 `SgmKernel::Avx2`，未重写任何 AVX2 内核。`v1.2/results/avx2-dispatch.log` 记录左右 `avx2=1`；反汇编证据在 `v1.2/evidence/avx2-assembly.txt`。GPU 后续也显式使用同一 AVX2 路径/选择分派，日志 `gpu-dispatch.log` 中 `cpu_kernel=3`；在无AVX2设备上GPU后续选已有Scalar，GPU本身不会静默回退。默认 `StereoDepthBackend` 仍为 OpenCV，自研默认仍为Scalar。

原实现没有独立的 AVX2 BT intrinsic：Scalar和AVX2模式都调用同一个 `bt_row`，两者 BT 时间差来自缓存、调用上下文及运行波动。AVX2的完整流程收益来自现有窗口/路径/选择内核，不能把BT小幅差异归因于新增AVX2加速。

## 原5预热+30帧结果与本轮短测

保留上一轮全部原始结果于 `experiment/results/`，原报告备份在 `v1.2/previous-stage/`。上一轮 OpenCV42.018ms、Scalar168.231ms，没有固定P核。本轮同样5+30，但绑定P核，不能把新旧小差异当作代码优化收益。
'''+table(['版本','plain Mean ms','profile Mean ms','插桩相对变化%'],[[names[b].replace('(uint16)','(int32短测)'),f(metric(short[b]['plain'],'processing_ms')),f(metric(short[b]['profile'],'processing_ms')),f(100*(metric(short[b]['profile'],'processing_ms')/metric(short[b]['plain'],'processing_ms')-1))] for b in B])+'''短测GPU配置为tile64/layout4/WG128、Block输出int32，便于保留V1.2初版对照；正式长测GPU采用后续固定P核调参选出的配置。profile主要增加CPU行级时钟，GPU event记录在GPU模式始终启用；小幅负变化属于波动。只有一轮AB短测，不估计仪器开销的置信区间。

## 长测与单线程对照
'''+summary+table(['CPU版本','线程参数','Mean ms','Median ms','P95 ms','P99 ms','CPU ms/帧','CPU %'],[[names[b],t,*[f(d['processing_ms'][k]) for k in ['mean','median','p95','p99']],f(metric(d,'cpu_ms')),f(d['cpu_percent_one_core'])] for b in B[:3] for t,d in [(1,single[b]),(4,long[b])]])+'''自研 matcher 本身保持串行左右匹配（PARALLEL_MODE=0），`threads=4`主要影响 remap；OpenCV3WAY使用其现有并行实现。因此线程参数相同不代表占核数相同。CPU时间为进程所有线程累计；RSS包括图像、SDK、OpenCL驱动及workspace，不是算法净增。

实测源码配置和二进制SHA见各JSON及 `v1.2/evidence/provenance-final.json`。正确性证据见 `CORRECTNESS.md`。
''')
# Exact sizes for actual legal centers (right min=-D excludes x=688).
W,H,D=816,608,128;P=W*H;left=(W-D+1)*H*D;right=(W-D)*H*D;both=left+right
size_table=table(['数据','每侧或双侧说明','字节数','MiB'],[['双目Gray8','每帧左右合计',2*P,f(2*P/2**20)],['上传六平面特征','单次匹配左右输入',12*P,f(12*P/2**20)],['上传六平面特征','两次匹配总计',24*P,f(24*P/2**20)],['BT uint8','左侧合法N689',left,f(left/2**20)],['BT uint8','右侧合法N688',right,f(right/2**20)],['BT uint8回读','双侧总计',both,f(both/2**20)],['Block int32回读','双侧总计',4*both,f(4*both/2**20)],['Block uint16回读','双侧总计',2*both,f(2*both/2**20)],['完整Q4视差图','单张int16',2*P,f(2*P/2**20)]])
# CPU-stage/kernel ratios, explicitly state unlike loop-bound details.
bt=long['clbt'];block=long['clblock'];scalar=long['scalar'];avx=long['avx2']
bt_ratios=f'''正式配置GPU BT事件合计 **{f(stage(bt,'bt_gpu'))} ms**；Scalar BT阶段{f(stage(scalar,'bt_ms'))} ms，AVX2模式BT阶段{f(stage(avx,'bt_ms'))} ms，观测阶段比值分别{f(stage(scalar,'bt_ms')/stage(bt,'bt_gpu'))}×与{f(stage(avx,'bt_ms')/stage(bt,'bt_gpu'))}×。这比较真实CPU阶段与完成执行的GPU事件；CPU滑窗初始化会重算边界原始行（612行调用），GPU只算608行，因此工作量存在约0.66%的边界重算差异。AVX2 BT仍是同一CPU函数。\n\n'''
wgtable=table(['单侧整图BT','WG','layout1 event ms','layout4 event ms','layout1 host ms','layout4 host ms'],[['608行',wg,*[f(float(micro(0,608,l,wg)['bt_event_ms'])) for l in [1,4]],*[f(float(micro(0,608,l,wg)['host_ms'])) for l in [1,4]]] for wg in [64,128,256]])
transfer_table=table(['行数/规模','bytes','H2D event中位ms','H2D host中位ms','D2H event中位ms','D2H host中位ms'],[[str(n),689*128*n,*[f(tr(k,689*128*n,field)) for k in ['H2D','D2H'] for field in ['event_ms','host_ms']]] for n in [1,8,16,32,64,608]])
write('OPENCL_BT.md','# V1.1 OpenCL BT 原型\n\n'+common+'''## 公式与接口

保留CPU特征预处理：强度/梯度的center、low、high六个uint8平面；梯度为原3×3差分，截断[-cap,+cap]再加cap；半像素插值使用整数 `(a+b)/2`，先截断取边界像素再插值。GPU上传已经准备的特征，**并非只上传两张灰度图**。目标特征x反向存储，使连续d访问连续内存。

`dist(v,lo,hi)=max(lo,v)-min(hi,v)`；intensity/gradient各取两个方向距离的较小者；`BT=gradient+intensity/4`。全程int计算且向零/正整数截断规则相同；BT范围0..189，存uint8后回CPU还原int32，无损。合法中心：`x0=max(0,minD+D-1), x1=min(W,W+minD)`；左图minD=0/N689，右图minD=-128/N688。未计算列沿用CPU无效Q4标记，不扩大/缩小搜索。

方案A `layout=1`：每work-item一个(y,x,d)；方案B `layout=4`：每work-item同一像素4个连续d，尾部以 `min(D,start+4)` 处理。二者均用disparity连续布局，不调用其他匹配库，也不使用SAD/Census。两种布局都通过整数精确比较。

## 纯kernel与上传/回读

'''+bt_ratios+wgtable+'''纯kernel扫描使用已驻留特征，预热2次、8次完整图kernel，event完成同步后统计，绝非enqueue耗时。`sweep.csv`还含BT+Block和有/无D2H两个模式；CPU BT微基准调用原 `bt_row`，另含将int32结果打包为uint8的参考输出操作，所以该微基准与整流水CPU阶段并非完全同口径。

`upload.csv`每项5预热+30次，记录输入六平面上传、实际kernel和完成同步，但不下载中间体；这个模式只能评估GPU代价生产，CPU SGM不能直接用未读回数据，不能当完整匹配性能。
'''+table(['单侧上传但不下载','tile','host Mean ms','H2D event Mean ms','BT event Mean ms'],[['BT',tile,*[f(statistics.mean(float(r[k]) for r in upload if r['block']=='0' and int(r['tile'])==tile)) for k in ['host_ms','h2d_ms','bt_ms']]] for tile in [1,8,16,32,64,608]])+size_table+'''## 单行、分块、整体传输与同步

原阶段一传输程序的循环上界为5，而size/name数组只有4项，存在越界；因此旧报告把bad_alloc归因于内存不足没有证据。旧报告的部分尺寸算术和标签也有错误。本轮 `v1.2/transfer.cpp` 使用按容器长度迭代的真实尺寸，并逐元素验证回读pattern，修复后全部完成。以下为左侧N689的BT uint8规模，每尺寸/方向/分配策略10预热+100统计：
'''+transfer_table+'''每次传输host时间包含enqueue+event wait；按项reuse与allocate_each原始数据均在 `transfer.csv`。实际生产CPU使用的raw是int32，但GPU用uint8无损传回并在CPU扩展。两侧行大小不同，表是左侧，正式流水计数包括两侧实际字节。

空kernel无参数/无内存操作，50预热+500次：
'''+table(['操作','event Median ms','host Median ms','enqueue Median ms','wait Median ms'],[[kind,*[f(statistics.median(float(r[k]) for r in trans if r['kind']==kind)) for k in ['event_ms','host_ms','enqueue_ms','wait_ms']]] for kind in ['nop','idle_finish']])+'''`idle_finish`是在已等完event的空队列上调用clFinish，反映无待办工作时API成本；nop的wait为实际提交后等待的成本，不能把idle_finish当作带工作负载的同步上界。逐帧实现不逐行clFinish，使用非阻塞read、event和双buffer；单行方案仍须频繁在行边界等event，小批量固定开销显著。

## 完整流水

'''+table(['版本','Mean ms','H2D event ms','BT event ms','D2H event ms','host wait ms','CPU ms/帧'],[[names[b],f(metric(long[b],'processing_ms')),*[f(stage(long[b],k)) for k in ['h2d','bt_gpu','d2h','wait']],f(metric(long[b],'cpu_ms'))] for b in ['avx2','clbt','clblock']])+'''event合计、host wait和CPU阶段可能重叠，不能直接相加还原整帧。CPU BT计时在GPU模式中包括等待及uint8→int32展开，不能把该CPU计时列解读为GPU纯kernel。路径/选择/Speckle/最终Q4规则完全复用CPU。最终配置和质量验证见 RESULTS、CORRECTNESS。
''')
# Block tables include retained pilot for streaming comparisons (mixed CPU path, label explicitly).
final_tune=[load(f'final-tune-clblock-tile{n}') for n in [8,16,32,64]]
write('OPENCL_BLOCK.md','# V1.2 GPU BT + GPU Block 原型\n\n'+common+'''BT正确性通过后接入两个OpenCL kernel：水平box_h对合法中心N按x重复边界求5项和，存uint16（max945）；垂直box_v对上下5行求和，int32累加（max4725）。水平边界在合法中心[x0,x1)内复制，与CPU滑窗/ring一致；垂直边界复制图像首末行。tile带上下radius=2 halo，halo行GPU BT按真实y钳位计算；连续tile会重复计算少量halo，保持输出完全一致。默认全程不需要local memory或跨work-group barrier。

BT原始uchar保留在GPU，直接供box_h使用；水平结果继续供box_v消费，两kernel之间没有D2H/H2D往返。输出仍由CPU SGM消费，因此每帧必须回读Block结果。

## 回读类型与无损打包

第一版输出int32、每帧左右合计428,654,592字节；另测试uint16输出，kernel仍以int32求和，然后精确保存并在CPU展开int32。对所有原支持配置cap≤63、K≤15，上界 `189×15²=42525<65536`，因此无损；没有改变窗口和SGM所用数值。K5时最多4725。uint16方案每帧214,327,296字节，仍约204.4MiB，不能视为已消除中间传输。每块一次read，两侧合计read次数由 `ceil(608/tile)` 各侧求和；不改变Q4类型。

'''+size_table+'''## 纯计算与实际回读

'''+table(['版本','BT event ms','Block(h+v) event ms','D2H event ms','D2H bytes/帧','read次数/帧','Mean ms','CPU ms/帧'],[[names[b],*[f(stage(long[b],k)) for k in ['bt_gpu','block_gpu','d2h','d2h_bytes','reads']],f(metric(long[b],'processing_ms')),f(metric(long[b],'cpu_ms'))] for b in ['clbt','clblock']])+'''正式长测的Block配置：`'''+str(selected['clblock'])+'''`。完整int32/uint16、单行到整图分块初步测试在 `results/pilot-mixed-cpu-tail/`；它们的CPU后续路径聚合仍为Scalar，而WTA已AVX2，只用于保留该接入阶段的原始观察，**不与正式AVX2后续长测做公平速度归因**。正式配置重新扫描8/16/32/64行，全部使用同一AVX2后续：
'''+table(['tile','layout','WG','Mean ms','Median ms','Block event ms','D2H event ms','host wait ms'],[[d['tile'],d['layout'],d['wg'],f(metric(d,'processing_ms')),f(d['processing_ms']['median']),f(stage(d,'block_gpu')),f(stage(d,'d2h')),f(stage(d,'wait'))] for d in final_tune])+'''## 流水实现与限制

同一有序queue中按upload→BT→horizontal→vertical→nonblocking read顺序提交，两个slot复用。先提交前两个tile，CPU消费当前tile时队列计算/回读下一tile；tile边界wait其read event，旧tile消费完成后才复用其slot。因此实现的是GPU生产/回读与CPU后续计算重叠，同一queue内GPU kernel与DMA没有并发保证。未实现独立transfer queue、pinned host缓冲或GPU SGM。

分块降低工作集并让CPU提前开始，但小tile增加launch/read/event次数以及halo重复计算；大tile推迟首块可用，完整体读回还增加host/device容量。WG和layout只改变调度，不改算术。没有做BT/box_h融合：当前分离版提供可独立核对的BT结果，融合会重复或共享邻域feature访问，需要另行测显存流量收益，不能假定必然更快。

当前生产候选保留行块布局；整幅物化用于正确性与kernel/传输分析，不提升为默认方案。缓冲在首次配置时分配并逐帧复用，Program不在逐帧重新编译。两侧matcher各自初始化一套context/queue/program，启动/首次分配由预热排除。
''')
coverage=table(['方向','像素数','自研非无效比例%','OpenCV非无效比例%','共同有效中逐Q4相同%','共同有效中≤1px%'],[[s['side'],s['pixels'],f(100*s['custom_noninvalid']/s['pixels']),f(100*s['opencv_noninvalid']/s['pixels']),f(100*s['joint_valid_exact']/s['joint_valid']),f(100*s['joint_valid_within_1px']/s['joint_valid'])] for s in q4['sides']])
write('CORRECTNESS.md','# 正确性验证\n\n'+common+'''## 对照链与通过结果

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
'''+coverage+'''统计是输出一致性/覆盖率，不是精度：35对数据没有真值。自研四后端的上述比例完全相同；OpenCV差异保留，不调整算法参数去匹配或制造收益。正视差比例、joint-valid细项和PNG SHA见 `v1.2/results/q4-summary.json`。长测下sampled/matched/valid计数也按同一输入循环完全一致（OpenCV除外），报告 RESULTS 的有效深度比例由valid/sample计算。

原AVX2头文件、路径/选择/Speckle数学代码、reference_sgm未被优化改写。源码快照SHA及原工作树状态见 provenance-final.json；实验源码单独保存于v1.2/source，产品工作树保持原状态。
''')
stage_table=table(['左右合计ms','Scalar','AVX2','GPU BT','GPU BT+Block'],[[k,*[f(stage(long[b],k)) for b in B[1:]]] for k in ['prep_ms','bt_ms','window_ms','convert_ms','aggregate_ms','select_ms','speckle_ms','h2d','bt_gpu','block_gpu','d2h','wait','enqueue']])
quality=table(['版本','每帧sampled','每帧matched','每帧valid深度','valid/sample %','GPU util Mean/Max %'],[[names[b],f(metric(long[b],'sampled')),f(metric(long[b],'matched')),f(metric(long[b],'valid')),f(100*metric(long[b],'valid')/metric(long[b],'sampled')),f(long[b]['gpu_util_percent']['mean'])+'/'+f(long[b]['gpu_util_percent']['max'])] for b in B])
vsavx=metric(avx,'processing_ms')/metric(bt,'processing_ms');block_vsbt=metric(bt,'processing_ms')/metric(block,'processing_ms')
write('RESULTS.md','# V1.1/V1.2 实测结果\n\n'+common+summary+'''![本机525帧延迟与BT计算时间](v1.2/results/latency.png)

`submit_wait_ms`与其分位数保存在每组JSON；表显示processing。GPU显存为nvidia-smi每约0.5秒采样的本进程峰值，不是无遗漏的瞬时峰值；CPU RSS为getrusage进程峰值。显存包括驱动context，纯算法显存配置在sweep的device_bytes中。GPU使用率是整卡采样，含系统显示负载；CPU/温度/频率采样保留在telemetry文件。

## GPU正式配置与阶段

'''+table(['后端','tile','layout','WG','prefetch','Block compact'],[[b,*[selected[b][k] for k in ['tile','layout','wg','prefetch','compact']]] for b in ['clbt','clblock']])+stage_table+'''CPU的BT/window列是其阶段时钟；GPU BT模式的CPU BT列含取行、等待、解包及提交开销。GPU Block模式取块/展开/复制在原Block阶段外，完整processing和CPU time包含它，不能把CPU BT/window的0当作整体零成本。`convert_ms`是Block结果int32→SGM int16输入的窄化时间，不是最终Q4转换；Q4生成包含在选择阶段。CPU阶段、event及wait会重叠，禁止将此表简单相加当总延迟。profile=true，CPU原始时钟只在行/阶段边界，GPU events确实同步完成；未在像素内层读时钟。

'''+quality+'''## 对实验问题的回答

1. **BT纯计算**：'''+bt_ratios+f'''2. **传输后收益**：本轮GPU BT完整流程相对自研AVX2的速度比为 **{f(vsavx)}×**（>1才代表更快），相对Scalar为{f(metric(scalar,'processing_ms')/metric(bt,'processing_ms'))}×；结果按实测保留。上传但不下载的GPU BT更快不代表CPU SGM可免读回。完整Q4处理始终包含所有CPU阶段与LR后处理。
3. **BT+Block是否更好**：GPU BT+Block相对仅GPU BT的完整速度比为 **{f(block_vsbt)}×**；见上表。Block消除了CPU窗口运算，却把回读从uchar BT变为ushort（初版int32更大），因此kernel加速不能直接转成总时延收益。
4. **主要开销**：GPU的BT/Block计算只占少量毫秒；CPU路径/选择仍大，D2H实际传输以及host等待/展开不可忽略。`d2h`event与wait之差说明有CPU重叠。数据支持“device→host结果交付与剩余CPU计算受限”；没有硬件counter，不能把传输event全部精确归因于PCIe物理链路，也不能宣称已量出DRAM流量或某种缓存瓶颈。普通vector主机内存可能含驱动staging成本。
5. **WG/分块**：布局1/4及WG64/128/256完整扫描见OPENCL_BT；layout4减少work-item数量，本机实测优于layout1；是否来自feature载入复用需要GPU计数器进一步验证。1行增加提交与同步；608行失去提前消费优势且工作集大；固定P核重新扫描8/16/32/64行后按30帧median选配置，再以525帧报告。短调参只给本机候选，不保证RK3576或所有输入最优。
6. **布局是否适合SGM**：当前(y,x,d)中d连续，合法N688/689和int32/uint16块输出可直接供每像素SGM状态向量读取。行/块消费和halo规则已验证，有利于后续GPU路径state ring；路径扫描、跨块状态依赖仍需单独设计，不能把本阶段布局直接视为完整GPU SGM方案。
7. **下一步优先项**：先改善结果交付（可映射/pinned host缓冲、批量事件/提交、复用双目特征），对BT+Block的ushort传输及CPU消费做进一步AB；随后在目标板实测。若进一步移植GPU SGM，应让Block结果留GPU并只回读最终Q4，以减少中间往返；本阶段没有实现GPU SGM/WTA/Speckle。

## 可复现与限制

`v1.2/README.md`列出构建/运行，raw CSV/JSON/log及telemetry保存在 `v1.2/results/`，正式长测每组525样本，8组共4200帧；短测、合成正确性、真实校正后Q4比较、纯kernel扫描分开运行，没有编译任务与正式benchmark并发。原35帧的数据没有增加新的独立场景，不能视为525段独立场景或真值精度评价。未锁频，桌面背景负载及温度仍会影响结果，未给出置信区间和跨设备加速预测。

早期混合CPU尾部的调参记录保存在pilot-mixed-cpu-tail，正式组已修正分派并重新执行；未用该早期数据宣称公平加速。阶段一错误的传输越界归因已在OPENCL_BT更正。本机结果不代表RK3576，后者OpenCL驱动/统一内存/缓存/调度均需重测。

具体实现和验证见 [CPU_BASELINE_UPDATE.md](CPU_BASELINE_UPDATE.md)、[OPENCL_BT.md](OPENCL_BT.md)、[OPENCL_BLOCK.md](OPENCL_BLOCK.md)、[CORRECTNESS.md](CORRECTNESS.md)。
''')
write('NEXT_STEP.md','# 下一阶段建议\n\n'+common+f'''本阶段已实现并验证BT和Block OpenCL原型；正式长测GPU BT为{f(metric(bt,'processing_ms'))}ms，GPU BT+Block为{f(metric(block,'processing_ms'))}ms，自研AVX2为{f(metric(avx,'processing_ms'))}ms。纯kernel与端到端差别见RESULTS，不能仅以BT事件速度推广整个SGBM收益。

1. 优先优化和测量CPU/GPU交付边界：在相同缓冲/数学规则下比较CL_MEM_ALLOC_HOST_PTR映射、普通vector、单独transfer queue及事件批量回收；读回字节数、host累计CPU时间和最终Q4一致性必须一起记录。普通主机buffer、上下文driver线程及CPU拷贝会使PCIe event不能代表全部传输成本。
2. 复用双目六平面特征的GPU驻留，减少同一图像左右两遍的重复H2D；当前每帧上传{24*P}字节，而两张Gray8仅{2*P}字节。GPU预处理若实现，逐元素验证梯度、BT上下界、边界和取整，不能跳过这部分成本。
3. 对BT+Block先保留无损uint16输出和已验证行块布局。进一步尝试BT与水平Box的局部融合前，应分析邻域feature访问重复、halo和global scratch流量，并用真实kernel/event与完整流程决定，禁止预设融合收益。
4. 完整GPU路径聚合的主要价值将是让Block结果留在设备，后续只回读Q4；当前d连续布局适合每像素disparity向量，但路径序列依赖与跨块前驱state需显式维护。GPU SGM/WTA/Speckle属于下一阶段设计，本轮没有实现。
5. 在RK3576先原样重跑环境、transfer、kernel扫描、CPU baseline与Q4验证。使用平台通用CL1.2，按实际设备local memory/work-group能力调参，不能把本机layout/WG/tile与速度比直接用于目标板。若板端OpenCL功能或性能不合适，保留CPU默认后端及显式失败报告。

继续复用本目录Scalar/AVX2/NEON源码、`reference_sgm`、原正确性测试、hover35录制/标定与Q4基准，参数保持全尺寸/D128/K5/3路径/P1/P2。重复回放有助于稳态时延统计；下一轮精度评价需要独立场景/真值数据，而非把重复帧当新增数据。

本轮实验至此停止，保留未获得收益的版本和原始结果。
''')
print('Generated six requested reports; long groups:',[(b,long[b]['frames']) for b in B])
# Final AB comparisons use the same corrected AVX2 CPU tail and selected tile.
prefetch={b:{n:load(f'final-prefetch-{b}-{n}') for n in [0,1]} for b in ['clbt','clblock']}
pt=table(['同配置5+30帧','prefetch','Mean ms','Median ms','CPU ms/帧','host wait ms','D2H event ms'],[[names[b],n,f(metric(d,'processing_ms')),f(d['processing_ms']['median']),f(metric(d,'cpu_ms')),f(stage(d,'wait')),f(stage(d,'d2h'))] for b in ['clbt','clblock'] for n,d in prefetch[b].items()])
with (ROOT/'OPENCL_BT.md').open('a') as out:out.write('## 最终同配置预取AB\n\n'+pt+'以上均为修正CPU后续AVX2分派后的同tile/layout/WG测试；prefetch=0只在消费到下一块时提交，prefetch=1使用双buffer提前提交。比较实测mean/median和CPU累计时间，不以enqueue时间推断收益。每组仅30帧，差异需结合长测波动理解。\n')
with (ROOT/'OPENCL_BLOCK.md').open('a') as out:
 out.write('## 最终回读类型AB与预取\n\n'+pt)
 wide=load('final-block-int32');compact=prefetch['clblock'][1]
 out.write(table(['同tile同CPU后续','Mean ms','D2H event ms','D2H bytes/帧','CPU ms/帧'],[['int32',f(metric(wide,'processing_ms')),f(stage(wide,'d2h')),f(stage(wide,'d2h_bytes')),f(metric(wide,'cpu_ms'))],['uint16→CPU int32',f(metric(compact,'processing_ms')),f(stage(compact,'d2h')),f(stage(compact,'d2h_bytes')),f(metric(compact,'cpu_ms'))]]))
 out.write('该AB保持Block的int32加法及CPU SGM输入值不变，仅改变回读存储类型和展开。uint16方案字节数恰减半；总时延变化还受host拷贝/驱动同步及CPU重叠影响，不能仅按带宽线性推算。\n')
