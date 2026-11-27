#!/usr/bin/env python3
import csv,glob,json,math,re,statistics
from pathlib import Path
from resources import Resources
R=Path(__file__).resolve().parent.parent;O=R/'results-v2.0/remote'
reader=Resources(O)
def docs(pattern):
 out=[]
 for p in O.glob(pattern):
  try:d=json.loads(p.read_text())
  except Exception:continue
  if isinstance(d,dict) and d.get('metrics') and d.get('frames_completed'):out.append(d)
 return sorted(out,key=lambda d:d['label'])
def f(x):return '不可用' if x is None else f'{x:.3f}'
def resource(d):
 p=O/(d['label']+'.telemetry.json')
 if not p.exists():return {}
 s=json.loads(p.read_text());rss=[];pss=[];avail=[];ts=[]
 for x in s:
  v=x['values'];status=v.get(next((k for k in v if k.endswith('/status')),'')) or '';smaps=v.get(next((k for k in v if k.endswith('/smaps_rollup')),'')) or '';mem=v.get('/proc/meminfo') or ''
  for key,txt,lst in [('VmRSS',status,rss),('Pss',smaps,pss),('MemAvailable',mem,avail)]:
   m=re.search(r'^'+key+r':\s+(\d+)',txt,re.M)
   if m:lst.append(int(m[1])/1024)
  ts.extend(int(z)/1000 for k,z in v.items() if '/thermal_zone' in k and z and not isinstance(z,dict))
 return {'rss_peak_mib':max(rss,default=None),'pss_peak_mib':max(pss,default=None),'memavailable_first_mib':avail[0] if avail else None,'memavailable_last_mib':avail[-1] if avail else None,'memavailable_delta_mib':avail[-1]-avail[0] if avail else None,'rss_first_mib':rss[0] if rss else None,'rss_last_mib':rss[-1] if rss else None,'temperature_max_c':max(ts,default=None)}
def gpu(d):
 m=d['metrics'];return max(m.get('left_device_bytes',{}).get('mean',0),m.get('right_device_bytes',{}).get('mean',0))/1024**2
allruns=docs('*.json');res={d['label']:resource(d) for d in allruns}
detail={d['label']:reader.get(d) for d in allruns}
(R/'results-v2.0/resource-summary.json').write_text(json.dumps(detail,indent=2))
def driver(d,key):
 x=detail[d['label']].get('global_driver_raw',{}).get(key)
 return f(x['mean']) if x else '不可用'
formal=docs('formal-*.json');screen=[d for d in docs('cpu-screen-*.json') if d['backend']=='opencv']+docs('cpu-valid-*.json');tune=docs('gpu-screen-*.json')
state='完整' if (O/'TAIL_COMPLETE').exists() else '仍在执行，未完成项不得视为通过'
base='全尺寸816×608 Gray8、D128/K5、P1=200/P2=800、cap63、uniqueness10、speckle100/range2、LR1.5px、采样步长4、三路径、左右两遍，hover35循环回放。Processing含remap、左右匹配、CPU Speckle、LR和深度点。正式统计保留实际样本数。'
lines=['# RESULTS','',f'RK3576 V2.0 状态：{state}。', '',base,'','| 后端 | 线程/Tile/WG | Mean ms | P95 ms | P99 ms | CPU time ms/frame | 实际FPS | CPU占用（单核100%） | GPU占用 | 算法Buffer MiB | 系统内存变化 MiB | 样本/预热 |','|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|']
for d in formal:
 m=d['metrics'];r=res[d['label']];cfg=f"T{d['tile']}/WG{d['wg']}" if d['backend']=='gpu_stream' else f"t{d['threads']}/mode{d['mode']}/{d['affinity'] or 'unbound'}"
 lines.append(f"| {d['label']} | {cfg} | {f(m['processing_ms']['mean'])} | {f(m['processing_ms']['p95'])} | {f(m['processing_ms']['p99'])} | {f(m['cpu_ms']['mean'])} | {f(d['completed_fps'])} | {f(100*m['cpu_ms']['mean']/m['submit_wait_ms']['mean'])} | {driver(d,'/sys/devices/platform/27800000.gpu/utilisation')} raw | {f(gpu(d))} | {f(r.get('memavailable_delta_mib'))} | {d['frames_completed']}/{d['warmup']} |")
if not formal:lines.append('| 尚无正式测试结果 | — | — | — | — | — | — | — | — | — | — | — |')
lines+=['','系统内存变化是末次减首次MemAvailable，负值表示可用容量减少；不是独占物理内存归因。RSS/PSS、Buffer请求容量分别保留，不相加。GPU占用使用驱动utilisation原始数值，其单位未独立验证，不标为百分比；包含桌面负载，不声称进程独占GPU利用率。','', '速度与平衡候选若Tile/WG完全相同，复用同一次525帧测量（JSON含reused_identical_measurement_from），不构成两次独立重复。','', '短筛结果（非正式525帧结果）：','','| 后端/配置 | Mean ms | P95 ms | CPU ms/frame | 帧数 |','|---|---:|---:|---:|---:|']
for d in screen+tune+docs('priority-gpu-preview.json'):
 m=d['metrics'];lines.append(f"| {d['label']} | {f(m['processing_ms']['mean'])} | {f(m['processing_ms']['p95'])} | {f(m['cpu_ms']['mean'])} | {d['frames_completed']} |")
lines+=['','RTX4060历史参考：OpenCV 41.388 ms、AVX2 138.979 ms、T64/WG128 47.188 ms、T128/WG128 42.549 ms、T256/WG64 39.694 ms、T608/WG64 39.106 ms。这些不是RK3576结果。','', '## 分阶段时间','', 'GPU构建启用共享GPU工作区；CPU独立构建关闭该宏，NEON最佳另比较既有combined开关。早期共享构建的cpu-screen-neon-m*虽请求模式1/2，实际仍串行，保留原始结果但不进入本表线程排名。CPU墙钟和GPU event可能重叠，不能直接加总为Processing；Host wait通常包含GPU执行时间。H2D/D2H字节数为逻辑API数据量。','','| 配置 | Remap | GPU feature | BT | H Box | V Box | SGM L→R | SGM R→L | SGM U→D | WTA | CPU Speckle | LR/depth | H2D | D2H | enqueue | wait | launches |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for d in formal:
 m=d['metrics'];pair=lambda k:sum(m.get(s+'_'+k,{}).get('mean',0) for s in ['left','right'])
 vals=[m['remap_ms']['mean'],pair('feature_gpu'),pair('bt_gpu'),pair('box_h'),pair('box_v'),pair('path0'),pair('path1'),pair('path2'),pair('wta_gpu'),pair('speckle_ms'),m['post_ms']['mean'],pair('h2d'),pair('d2h'),pair('enqueue'),pair('wait'),pair('launches')];lines.append('| '+d['label']+' | '+' | '.join(f(x) for x in vals)+' |')
lines+=['','OpenCV库内部各阶段未独立插桩；对应字段0仅为工具未采集该内部阶段，不代表内部Speckle或其他操作没有成本。CPU原生分阶段计时与GPU event分别解释。']
lines+=['','## 系统每核资源','', '以下为整机各核/proc/stat忙碌比例，包含其他服务；不是对benchmark的逐核归因。进程CPU累计时间见主表。绑大核的进程累计CPU time可用于同完成FPS的大核CPU预算比较。','', '| 配置 | cpu0 | cpu1 | cpu2 | cpu3 | cpu4 | cpu5 | cpu6 | cpu7 | 大核合计% | 小核合计% |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for d in formal+docs('equal-fps-*.json'):
 r=detail[d['label']];cores=r.get('system_core_busy_percent',{})
 lines.append('| '+d['label']+' | '+' | '.join(f(cores.get('cpu'+str(i))) for i in range(8))+' | '+f(r.get('system_big_sum_percent'))+' | '+f(r.get('system_little_sum_percent'))+' |')
(R/'RESULTS.md').write_text('\n'.join(lines)+'\n')
lines=['# TILE_WG_TUNING','',f'状态：{state}。所有已测WG≤128，低于设备与实编译kernel最大384；preferred multiple=8。', '', '| Tile | WG | Mean ms | P95 ms | CPU ms/frame | Buffer MiB | 样本 |','|---:|---:|---:|---:|---:|---:|---:|']
for d in tune:
 m=d['metrics'];lines.append(f"| {d['tile']} | {d['wg']} | {f(m['processing_ms']['mean'])} | {f(m['processing_ms']['p95'])} | {f(m['cpu_ms']['mean'])} | {f(gpu(d))} | {d['frames_completed']} |")
if (O/'chosen.json').exists():
 c=json.loads((O/'chosen.json').read_text());lines+=['','最终代表候选：']+[f"- {k}：T{d['tile']}/WG{d['wg']}，短测Mean {d['metrics']['processing_ms']['mean']:.3f} ms，CPU {d['metrics']['cpu_ms']['mean']:.3f} ms/frame。" for k,d in c.items()]
lines+=['','扫描同时设置SGBM_CL_WG与SGBM_SGM_WG，特征kernel固定WG256。现有固定数组256与二次幂reduction限制也必须满足，不能只看设备max WG384。','', '每work-item实际处理的disparity步长由WG决定；D128下WG16/32/64/128每lane最多处理8/4/2/1个disparity。每个水平WG处理一条扫描线，Tile决定同时可用的水平扫描线数；垂直路径跨Tile传递前驱状态。local memory由驱动报告Global类型，不能假定硬件local scratch优于global memory。Private memory报告0不足以估算寄存器压力。','', 'Ring只对一个候选作ON/OFF短测；结果见ring-on-short原始CSV/JSON。非同时同温AB实验，无明确收益时保持关闭。未开展专项kernel重构。']
(R/'TILE_WG_TUNING.md').write_text('\n'.join(lines)+'\n')
lines=['# FIXED_FPS','',f'状态：{state}。固定输入由现有超期丢弃循环实现，不建立无限队列。Deadline miss按processing耗时超过目标周期统计；未声称独立到达线程采样或VIO联合运行。','','| 配置 | 目标FPS | 输入 | 完成 | 丢弃 | 实际输出FPS | Deadline miss | P95 ms | P99 ms | CPU ms/frame | 完成帧CPU% |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for d in docs('fixed*.json')+docs('equal-fps-*.json'):
 m=d['metrics'];lines.append(f"| {d['label']} | {f(d['fps'])} | {d['frames_requested']} | {d['frames_completed']} | {d['dropped']} | {f(d['completed_fps'])} | {d['deadline_misses']} | {f(m['processing_ms']['p95'])} | {f(m['processing_ms']['p99'])} | {f(m['cpu_ms']['mean'])} | {f(m['cpu_ms']['mean']*d['completed_fps']/10)} |")
lines+=['', '表中实际FPS按日志从首输入到进程结束的时间计算，包含末帧处理；CPU%为已完成帧CPU time/该时间窗，初始化CPU不计入。完整输入周期窗口的同任务负载核算另行说明。equal-fps额外选择低于共同饱和能力的输入率。GPU省CPU的判断必须基于同等已完成FPS，不能用5FPS输入但只完成0.5FPS宣称同任务负载节省。']
(R/'FIXED_FPS.md').write_text('\n'.join(lines)+'\n')
lines=['# STABILITY','',f'状态：{state}。设备现有热保护保持启用；只读采样thermal_zone、cpufreq和devfreq。测试watchdog在100°C时结束本轮自己的benchmark，并写THERMAL_ABORT.json，低于设备报告的115°C critical trip。','','| 配置 | 墙钟秒 | 完成帧 | Mean ms | P95 ms | P99 ms | RSS首/末 MiB | RSS峰值 MiB | PSS峰值 MiB | 最高温°C |','|---|---:|---:|---:|---:|---:|---|---:|---:|---:|']
for d in docs('stability*.json'):
 m=d['metrics'];r=res[d['label']];lines.append(f"| {d['label']} | {f(d['wall_s'])} | {d['frames_completed']} | {f(m['processing_ms']['mean'])} | {f(m['processing_ms']['p95'])} | {f(m['processing_ms']['p99'])} | {f(r.get('rss_first_mib'))}/{f(r.get('rss_last_mib'))} | {f(r.get('rss_peak_mib'))} | {f(r.get('pss_peak_mib'))} | {f(r.get('temperature_max_c'))} |")
lines+=['','CPU短筛中已经观察到频率上限随温度变化；须结合global-telemetry.jsonl判断持续测试降频，不能仅凭governor=performance认定锁频。尚无可靠功耗传感器测量，空闲功耗/运行瓦数/单帧能耗均不可用。GPU load/DDR load是驱动指标，不是实际DRAM流量。','', '若某测试实际墙钟不足300/1800秒，该测试不能支持5/30分钟稳定性声明。所有OpenCL错误、异常退出及失败原始日志均保留。']
(R/'STABILITY.md').write_text('\n'.join(lines)+'\n')
lines=['# MEMORY_PROFILE','',f'状态：{state}。clCreateBuffer请求容量与RSS/PSS及MemAvailable独立报告，统一内存平台不将它们相加。','','| 配置 | 算法Buffer MiB | 最大单Buffer公式 MiB | RSS峰值 MiB | PSS峰值 MiB | MemAvailable末减首 MiB |','|---|---:|---:|---:|---:|---:|']
for d in formal or tune:
 t=d['tile'];r=res[d['label']];single=max(2*(t+4)*689*128,6*816*608,max(t,689)*128*2)/1024**2 if d['backend']=='gpu_stream' else 0
 lines.append(f"| {d['label']} | {f(gpu(d))} | {f(single)} | {f(r.get('rss_peak_mib'))} | {f(r.get('pss_peak_mib'))} | {f(r.get('memavailable_delta_mib'))} |")
lines+=['','Buffer来自运行时统计；最大单Buffer为与源码一致的分配公式，单独标明推导，非GPU硬件内存计数器。独立memory-t*工具记录Context初始化、首次使用及左右交替的Buffer容量与/proc快照。','', '传输独立测试transfer.stdout采用4096字节对齐Host Pointer；USE_HOST_PTR生命周期延伸到buffer释放；Map/Unmap在CPU访问前后同步，并逐字节验证。普通、ALLOC_HOST_PTR、USE_HOST_PTR各15次，其中前5次可视为预热。上传原图992,256 bytes、回读Q4 1,984,512 bytes，行块与T64代表Buffer另测；这些API对照不能证明物理零拷贝。']
(R/'MEMORY_PROFILE.md').write_text('\n'.join(lines)+'\n')
print('reports updated',len(allruns),'completed runs; state=',state)
