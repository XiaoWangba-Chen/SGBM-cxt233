#!/usr/bin/env python3
from pathlib import Path
import json,csv
R=Path(__file__).resolve().parent;O=R/'results'
backends=['opencv','scalar','avx2','clbt','clblock','clsgm','clsgm_wta']
labels=['OpenCV 3WAY','自研 Scalar','自研 AVX2','GPU BT + CPU AVX2','GPU BT+Block + CPU AVX2','GPU BT+Block+SGM + CPU WTA','GPU BT+Block+SGM+WTA']
S={b:json.loads((O/f'long-{b}-t4.json').read_text()) for b in backends}
if 'box_h' not in S['clsgm_wta']['stages']:
 print('Waiting for final per-kernel benchmark generation');raise SystemExit(0)
f=lambda x:f'{x:.3f}'
def mean(b,k):return S[b][k]['mean']
def stage(b,k):return S[b]['stages'][k]['mean']
def table(headers,rows):return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(str(v) for v in row)+' |\n' for row in rows)
def write(name,s): (R/name).write_text(s)
common='''日期：2026-11-24。本机 i7-13650HX + RTX 4060 Laptop（8GB），OpenCL C 1.2。独立分支 `experiment/opencl-sgm-wta-v1.3`，源码/工具/原始结果均在本目录。V1.2及原产品工作树保留。

统一配置 hover35、816×608 Gray8、D128/K5、P1=200/P2=800、3路径、cap63、uniqueness10、speckle100/range2、左右两遍、LR1.5px、采样步长4；Release `-O3 -DNDEBUG`，同一二进制、CPU0–11、threads4、左右串行。每组50预热+525统计，525=15×35，独立场景只有35对。PNG预载，remap映射预建；context/program/kernel首次初始化及buffer首次分配由预热排除。未锁频，未关闭桌面其他进程；温度/频率/整卡使用率原始采样保留。

processing包含remap、两次匹配、Speckle/LR和深度生成；submit_wait另包含SDK调度和等待。CPU time为进程所有线程累计，100% CPU表示一个逻辑核。GPU event为已完成kernel/DMA的START/END；host enqueue/wait另外计时；enqueue是写入、kernel、read各API提交墙钟合计，非异步kernel执行时间。它与event和CPU阶段重叠，禁止简单相加还原端到端时间。正式模式没有任何debug中间体回读。

'''
latency=table(['后端','Mean ms','Median','P95','P99','CPU ms/帧','CPU %','RSS MiB','进程显存采样峰值 MiB'],[[label,*[f(S[b]['processing_ms'][k]) for k in ['mean','median','p95','p99']],f(mean(b,'cpu_ms')),f(S[b]['cpu_percent_one_core']),f(S[b]['rss_mib']),f(S[b]['gpu_process_peak_mib'])] for b,label in zip(backends,labels)])
adapter=table(['后端','remap ms','左匹配 ms','右匹配 ms','pair ms','LR/深度 post ms'],[[label,*[f(mean(b,k)) for k in ['remap_ms','left_ms','right_ms','pair_ms','post_ms']]] for b,label in zip(backends,labels)])
submit=table(['后端','submit_wait Mean','Median','P95','P99'],[[label,*[f(S[b]['submit_wait_ms'][k]) for k in ['mean','median','p95','p99']]] for b,label in zip(backends,labels)])
cpu=table(['左右合计 ms',*backends[1:]],[[k,*[f(stage(b,k)) for b in backends[1:]]] for k in ['prep_ms','bt_ms','window_ms','convert_ms','aggregate_ms','select_ms','speckle_ms']])
gpu=table(['左右合计 ms/字节/次数',*backends[3:]],[[k,*[f(stage(b,k)) for b in backends[3:]]] for k in ['h2d','bt_gpu','block_gpu','box_h','box_v','path0','path1','path2','wta_gpu','d2h','enqueue','wait','h2d_bytes','d2h_bytes','writes','reads','waits','device_bytes','launches']])
g='clsgm_wta';a='avx2';old='clblock';sgm=sum(stage(g,k) for k in ['path0','path1','path2']);d2h0=stage(old,'d2h');d2h1=stage(g,'d2h');bytes0=stage(old,'d2h_bytes');bytes1=stage(g,'d2h_bytes');cpu0=mean(a,'cpu_ms');cpu1=mean(g,'cpu_ms')
answers=f'''## 实验问题的回答

1. GPU三方向SGM事件合计 **{sgm:.3f} ms**，复测CPU AVX2路径阶段 **{stage(a,'aggregate_ms'):.3f} ms**，阶段比值 **{stage(a,'aggregate_ms')/sgm:.3f}×**。前者含路径状态/局部归约/累计S读写，后者含CPU路径和行状态维护，均为左右合计。不能据此宣称整个算法同倍加速。
2. 两种结构均严格传递前驱。短测WG64整线与tile16/64/128比较见OPENCL_SGM，按processing中位数选择整线；分段增加kernel提交和global rolling状态加载/保存。本机数据不证明其他设备同样排序。
3. D2H从复测V1.2的 **{bytes0:,.0f}字节/{d2h0:.3f}ms** 降至 **{bytes1:,.0f}字节/{d2h1:.3f}ms**；字节数减少 **{(1-bytes1/bytes0)*100:.3f}%**（{bytes0/bytes1:.3f}倍），事件时间减少 **{d2h0-d2h1:.3f}ms/{(1-d2h1/d2h0)*100:.3f}%**。调用次数从{stage(old,'reads'):.0f}降为2。没有回读完整BT、Block、S或Lr。
4. 完整GPU processing **{mean(g,'processing_ms'):.3f}ms**，低于历史142.030ms **{142.030-mean(g,'processing_ms'):.3f}ms**；本轮同条件AVX2为 **{mean(a,'processing_ms'):.3f}ms**，实际同轮速度比 **{mean(a,'processing_ms')/mean(g,'processing_ms'):.3f}×**。
5. 相对历史OpenCV41.771ms慢 **{mean(g,'processing_ms')-41.771:.3f}ms**；相对本轮OpenCV **{mean('opencv','processing_ms'):.3f}ms** 慢 **{mean(g,'processing_ms')-mean('opencv','processing_ms'):.3f}ms**。新旧CPU基线有运行波动，公平比较使用本轮结果。
6. 每帧累计CPU time从 **{cpu0:.3f}降至{cpu1:.3f}ms，减少{(1-cpu1/cpu0)*100:.3f}%**。全速回放占核数分别为{S[a]['cpu_percent_one_core']:.3f}%和{S[g]['cpu_percent_one_core']:.3f}%；吞吐提高后的占核百分比仍应独立报告。等待event可能消耗驱动线程CPU，wait墙钟不是空闲CPU时间。
7. 完整流水的主要剩余阶段：CPU预处理{stage(g,'prep_ms'):.3f}ms，CPU Speckle {stage(g,'speckle_ms'):.3f}ms，GPU三路径{sgm:.3f}ms，GPU Block{stage(g,'block_gpu'):.3f}ms，GPU WTA{stage(g,'wta_gpu'):.3f}ms。D2H已是{d2h1:.3f}ms；host wait {stage(g,'wait'):.3f}ms覆盖GPU流水运行，不能把整个wait再视作额外同步损耗。本轮没有GPU硬件counter，不能精确断言SGM受算力、barrier或显存带宽哪一种单项限制。
8. 正式算法buffer双侧共 **{stage(g,'device_bytes'):,.0f}字节（{stage(g,'device_bytes')/2**20:.3f}MiB）**，完整raw/horizontal/Block/S体占主导；未保存完整方向体。后续评估tile/ring真正降低全体容量、共享双目context及特征上传；保持精确跨块状态。当前左右各一个context、单有序queue、每侧最终等一次，无逐kernel clFinish。未开展Pinned Memory、双目并发或大量融合。
9. 下一阶段优先对CPU特征预处理做单独GPU原型，理由是该规则局部且固定、当前耗时{stage(g,'prep_ms'):.3f}ms且可减少6平面上传；同时保留Speckle {stage(g,'speckle_ms'):.3f}ms为下一重点，连通性并行需独立证明。Block/SGM再按本轮事件数据评估。这里只提出顺序，不实现第四阶段，也不预测加速倍数。
10. RK3576风险包括可用内存及单buffer分配上限、local memory/WG能力、跨WI barrier与归约性能、移动GPU长kernel调度、驱动编译器整数语义及event计时、统一内存缓存一致性、CPU NEON与板端热/功耗状态。需要原样运行整数正确性和全尺寸端到端测试，本机RTX结果不能外推。

'''
quality=table(['后端','每帧sampled','matched','valid深度','valid/sample %','GPU util mean/max %'],[[label,f(mean(b,'sampled')),f(mean(b,'matched')),f(mean(b,'valid')),f(100*mean(b,'valid')/mean(b,'sampled')),f(S[b]['gpu_util_percent']['mean'])+'/'+f(S[b]['gpu_util_percent']['max'])] for b,label in zip(backends,labels)])
short=table(['5预热+30帧','Mean ms','Median','P95','P99','CPU ms'],[[label,*[f(json.loads((O/f'short-{b}.json').read_text())['processing_ms'][k]) for k in ['mean','median','p95','p99']],f(json.loads((O/f'short-{b}.json').read_text())['cpu_ms']['mean'])] for b,label in zip(backends,labels)])
write('RESULTS.md','# V1.3 完整实测结果\n\n'+common+'## 50预热 + 525帧：processing\n\n'+latency+'\n## submit_wait latency\n\n'+submit+'\n## 适配器阶段（均包含于processing）\n\n'+adapter+'\n## CPU阶段\n\n'+cpu+'\nCPU GPU后端中未执行的阶段为0；clsgm保留CPU选择。clbt的CPU bt计时包括取行/解包/等待；clblock的取块交付不全部归入window，不能用阶段0推导零成本。GPU转换融合在box_v写输出，无独立转换kernel/event。clsgm的CPU累计体取行复制包含在完整latency。\n\n## GPU event和提交\n\n'+gpu+'\nbox_h/box_v为分别完成的水平/垂直Block kernel事件，block_gpu为两者合计；窄化包含在box_v。\n\n## 原规模短测对照\n\n'+short+'\n## 输出与资源\n\n'+quality+'\n'+answers+'''## 正确性及审计

各自研版本的最终双侧Q4、无效mask、Speckle输出、逐采样LR决策、点数量和每个有序三维点float32位均一致；新SGM路径中间量逐元素一致。OpenCV保留其原输出，未要求与自研逐位一致。没有真实视差真值，这些验证只证明对现有CPU的等价性。见CORRECTNESS.md。

原始CSV/JSON/log、每约0.5秒nvidia-smi及频率/温度采样在results；RSS为getrusage峰值，进程显存为本PID采样峰值，可能漏瞬时峰值；GPU利用率是整卡、整段进程采样（含启动/预热），包含系统显示，不是kernel专属占用，也不是525帧窗口的精确时序平均。算法显存为clCreateBuffer请求容量，单独报告。总3675个正式样本，不以短测代替长测。

初始调参使用较早计数版本，kernel源码SHA不变；随后补齐独立box_h/box_v事件和旧后端分配/提交计数，最终确认、验证、短测及全部正式组统一重跑。第一轮完整长测保存在pilot-before-per-kernel-metrics，未混入最终性能表。一次配置选择脚本误将telemetry JSON当统计JSON，提前进入默认WG128的验证；其记录保留在pilot-default-wg128。之后取消的并发短测/布局确认记录保留在pilot-concurrent-discarded，未用于选择或正式结论。修复选择脚本后，确认、最终验证、短测和正式长测严格顺序执行。源码和原始历史不删除。

`audit_results.py`核对7组×525样本、同一binary/kernel SHA、CPU亲和性/参数、输出计数序列、实际传输字节与调用数、35帧验证退出码及V1.2保留清单。`audit.json`保存源码、视差/LR/点基准SHA。复现见README.md；本阶段到此停止。
''')
# Detailed GPU SGM report, with actual tuning and event data.
tunes=[]
for wg in [32,64,128,256]:
 for tile in [0,16,64,128]:
  q=json.loads((O/f'tune-wg{wg}-tile{tile}.json').read_text());tunes.append([wg,'整线' if tile==0 else tile,f(q['processing_ms']['mean']),f(q['processing_ms']['median']),*[f(q['stages'][k]['mean']) for k in ['path0','path1','path2','enqueue']]])
wta=[]
for layout in [0,1]:
 q=json.loads((O/f'confirm-wta{layout}.json').read_text());wta.append([layout,f(q['processing_ms']['mean']),f(q['processing_ms']['median']),f(q['stages']['wta_gpu']['mean'])])
write('OPENCL_SGM.md','# OpenCL 三方向路径聚合\n\n'+common+'''数学依赖、类型和跨块规则见SGM_DEPENDENCY.md。实现source/sgm.cl，运行时source/opencl_sgm.cpp；保留CPU原始Scalar/AVX2/reference实现。方向0覆盖S、方向1/2按顺序增加；每方向独立扫描线并行。local前驱双缓冲和树状归约在同一kernel中，不存在全局自旋barrier。

## 全尺寸结构/分段/WG短测

每项5预热+30帧，左右完整执行，WTA布局0，所有其他配置一致。表中的SGM事件包含local reduction、状态读写和S累加；没有单独可测的reduction kernel，不能从这些事件中拆出精确归约毫秒数。

'''+table(['WG','scan tile','processing Mean','Median','L→R ms','R→L ms','U→D ms','enqueue ms'],tunes)+'''\n按照processing中位数选择WG64/整线，随后同WG再做WTA AB：

'''+table(['WTA布局','processing Mean','Median','WTA event ms'],wta)+f'''\n选择布局0（按中位数）；短测均值会受尾部影响，不把微小差异当稳定硬件定律。布局/WG/分段都不改变数学结果。WG64每lane通常2个d；WG32通常4个d，WG128通常1个d，WG256有空闲lane。树状归约级数随WG变化；这些组织差异与计时有关，具体瓶颈归因仍需硬件计数器。

## 正式525帧

'''+table(['阶段（左右合计）','GPU clsgm ms','GPU clsgm_wta ms'],[[k,f(stage('clsgm',k)),f(stage(g,k))] for k in ['bt_gpu','block_gpu','box_h','box_v','path0','path1','path2','wta_gpu','h2d','d2h','enqueue','wait']])+f'''\n完整GPU三路径 {sgm:.3f}ms，CPU AVX2路径 {stage(a,'aggregate_ms'):.3f}ms，阶段比值{stage(a,'aggregate_ms')/sgm:.3f}×。clsgm的累计体回读仍有{stage('clsgm','d2h'):.3f}ms，只供混合验证；clsgm_wta不回读累计体。

按源码操作数计算，SGM对每个候选读C三次、写S三次、读S两次，标准short分支的名义C/S流量为16字节/候选，双侧1714618368字节/帧；这是未考虑缓存、合并访问和编译器的操作数模型，不是硬件带宽实测。A还在每条扫描线末尾写一次rolling，B在段间额外读写rolling。归约与local状态读写融合在路径kernel，只报告其完整事件时间。

路径状态相关资源：每WG local3072字节；global rolling双侧352512字节；累计S双侧214327296字节。正式路径不分配三份完整Lr。调试完整三方向Lr另需642981888字节、各位置最小值10046592字节（双侧总计），并保留完整cost/S用于比较；左右调试逐侧执行，避免同时保留两侧调试体。正式完整GPU算法容量{stage(g,'device_bytes')/2**20:.3f}MiB，不含driver/context。

方案B仍保留完整BT/Block/S体，仅分段递推状态；本轮没有宣称tile已减少完整体容量。未来ring/tile必须同时重构生产/消费生命周期，并保留跨段完整前驱，不可把分段起点重新初始化。
''')
# Pipeline sizes, exact allocation formulas for old modes.
volumes=[]
for side,N in [('左',689),('右',688)]:
 count=608*N*128;halo=612*N*128
 volumes.append([side,count,halo,halo*2,count*2,count*2,max(608,N)*128*2,2*816*608])
write('GPU_PIPELINE.md','# GPU 连续计算流程、传输与显存\n\n'+common+'''```
CPU remap → CPU六平面特征 → H2D
  → GPU BT(uchar) → horizontal box(ushort) → vertical box/窄化(short或int)
  → GPU 左→右 → GPU 右→左 → GPU 上→下（累计S）
  → GPU WTA/唯一性/整数亚像素 → D2H整图int16 Q4
  → CPU Speckle → 双侧匹配完成 → CPU LR → 深度点
```

Block和SGM不经过CPU中转；窄化融合在box_v输出，保持CPU判定条件。clsgm_wta正式流程不提交中间体回读命令，debug指针为空；clsgm按设计回读S给CPU WTA，作为阶段对照。两次匹配各有持久context、profiling有序queue和program，buffer按尺寸/类型/调试配置初始化，跨帧复用。显式event串联各kernel/段/末端read；每侧末端等待一次，不逐kernel调用clFinish。析构的clFinish不计入逐帧时间。所有失败显式抛错。

## 实际传输（每帧左右两遍）

'''+table(['后端','H2D bytes','H2D次数','D2H类型/数据','D2H bytes','read次数','D2H ms'],[[b,int(stage(b,'h2d_bytes')),int(stage(b,'writes')),{'clbt':'uchar BT','clblock':'ushort Block','clsgm':'short S','clsgm_wta':'int16 Q4'}[b],int(stage(b,'d2h_bytes')),int(stage(b,'reads')),f(stage(b,'d2h'))] for b in backends[3:]])+f'''\nGPU输入是两输入图各6个uint8特征平面，单次匹配5953536字节，左右两遍11907072字节；没有把它误写成原始双目Gray8的992256字节。clsgm_wta读回两张完整图：2×816×608×2=1984512字节，为clblock的{100*bytes1/bytes0:.3f}%。没有额外mask或深度体回读。

## 新后端持久算法buffer（字节）

'''+table(['方向','cost元素数','BT含halo uchar','horizontal ushort','Block short','累计S short','rolling short','Q4 int16'],volumes)+f'''\n左右features合计11907072字节。加上调试关闭时占位对象8字节/侧，总算法分配 **766504720字节，{766504720/2**20:.3f}MiB**。BT/horizontal采用608+4 halo行，边界复制，不改变Block结果；主完整体仍占主导。Block输出和S使用两个独立buffer，rolling仅保留每条扫描线的最后状态。local memory不计入clCreateBuffer容量。int32分支按cost/S/rolling四字节分配，正确性测试已覆盖。

调试三方向完整Lr：双侧642981888字节；每位置最小值双侧10046592字节；额外argmin图双侧1984512字节，替代正式2字节/侧占位。不计为正式算法显存。实际一次只检查一侧，报告该配置debug分配约711MB/侧，CPU reference/debug额外全体数组也只用于验证。

旧clbt/clblock使用两slot行块buffer：每侧features5953536字节；clbt(tile32)另有2×32×N×D字节raw；clblock(tile8,compact)另有2×[(8+4)×N×D×(1+2)+8×N×D×2]字节。两侧算法buffer总量分别23187456和30237696字节。新完整体生产每侧BT处理612行（含4行halo），旧tile8 Block生产76×12=912行；BT/Block事件降低还包含halo重算和提交次数减少的收益，不能全部归因于SGM本身。所有GPU后端的实际容量字段按分配累计，launches记录实际提交次数。

## 调度及限制

整线方案新后端每侧3个代价kernel+3个路径kernel；clsgm_wta再加1个WTA，所以每帧14次kernel、4次H2D、2次D2H、2次末端等待。clsgm为12次kernel，D2H为完整S；其大体积单次read与旧分块read的driver staging/CPU重叠方式不同，不能按字节数直接线性推断耗时。旧clbt每帧38次BT kernel/read，旧clblock每帧456次kernel、152次read（正式选项）；halo增加BT/Block的重复工作。

本轮未引入多queue传输重叠、双目并发、pinned memory或大量kernel融合；减少中间D2H来自计算留在GPU的架构变化。CPU wait包含GPU整条执行等待；event、CPU时钟与wait存在重叠，只有完成同步后的processing/submit_wait是真实端到端。进程GPU采样峰值、RSS与利用率见RESULTS，GPU采样可能漏瞬时峰值。本机buffer容量对RK3576是部署风险，统一内存也不意味着免费读写。
''')
write('NEXT_STEP.md','# 下一阶段建议与本阶段停止点\n\n'+common+answers+'''## 建议的执行顺序

1. 先在本机评估GPU特征预处理，仍以原整数梯度/截断/BT上下界为逐元素reference；保留源图边界和x反向布局。不能以推测替代独立kernel及端到端测量。
2. 为RK3576评估显存容量并设计真正减少全体工作集的ring/tile生命周期；目前分段路径仅保存rolling前驱，不减少完整C/S体。根据板端分配上限与驱动能力先验证正确性，不照搬RTX的WG64结论。
3. 对Speckle研究完全等价的连通域方案；它有数据依赖和连通性，不能用局部滤波替代。继续保留CPU版本作为reference。
4. 路径/Block的局部融合或调度改进用本轮作为AB基线；只修改存储/调度，不减少三路径、D128、分辨率或左右次数。

V1.3A/B正确性、完整正式测试和报告完成后停止。本轮没有实现GPU特征、GPU Speckle、GPU LR或第四阶段优化。保留未加速/较慢的clbt、clblock、clsgm以及全部历史数据。
''')
p=R/'OPENCL_WTA.md';base=p.read_text().split('\n## 本轮实测性能')[0]
write('OPENCL_WTA.md',base+'\n## 本轮实测性能\n\n'+table(['项目（左右合计）','ms'],[['CPU AVX2 WTA/唯一性/亚像素',f(stage(a,'select_ms'))],['GPU WTA event',f(stage(g,'wta_gpu'))],['clsgm完整processing',f(mean('clsgm','processing_ms'))],['clsgm_wta完整processing',f(mean(g,'processing_ms'))]])+f'\nGPU WTA事件相对CPU选择阶段比值{stage(a,"select_ms")/stage(g,"wta_gpu"):.3f}×。同WG64的布局0/1短测：\n\n'+table(['布局','processing Mean','Median','WTA event'],wta)+'\n布局0为最终选择。完整流程差异还包含累计S回读及CPU取行复制的消失，不能仅按WTA纯计算比值推导端到端收益。正式GPU读取结果后才由CPU处理Speckle/LR，最终Q4与原CPU逐像素完全相同。\n')
