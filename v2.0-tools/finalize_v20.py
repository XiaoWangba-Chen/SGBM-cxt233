"""Build conclusions only from completed board measurements."""
import json,re,statistics
from pathlib import Path
from resources import Resources
R=Path(__file__).resolve().parent.parent;O=R/'results-v2.0/remote'
def load(label):return json.loads((O/(label+'.json')).read_text())
def metric(d,key='processing_ms',stat='mean'):return d['metrics'][key][stat]
if not (O/'TAIL_COMPLETE').exists():raise SystemExit('TAIL_COMPLETE absent; cannot finalize')
import validate_counts
a=load('formal-opencv-best');n=load('formal-neon-best');g=load('formal-gpu-balance');m=load('formal-gpu-memory')
reader=Resources(O)
lines=['# NEXT_STEP','','## RK3576 V2.0实测结论','', '本轮停止于V2.0，不修改产品默认后端，不进入V2.1。原始日志与失败记录均保留。','', '| 问题 | 板端结论 |','|---|---|']
answers=[
('1. 能否正确运行OpenCL SGBM','可以。合成与hover35全中间量整数对照通过；最终候选35对双侧Q4/LR/float32 depth与CPU逐位一致。'),
('2. 驱动兼容性','系统Mali运行库可运行CL1.2源码；修复Host遗漏kernel参数、奇数int16长度fill pattern等兼容问题；未修改kernel整数数学。'),
('3. OpenCV耗时',f"最佳短筛所选配置正式Mean {metric(a):.3f} ms，P95 {metric(a,stat='p95'):.3f} ms；线程{a['threads']}，亲和性{a['affinity'] or 'unbound'}。并非穷举所有热稳态配置后证明全局最优。"),
('4. 自研NEON耗时',f"正式Mean {metric(n):.3f} ms，CPU {metric(n,'cpu_ms'):.3f} ms/frame；独立combined/mode{n['mode']}构建。"),
('5. GPU相对OpenCV速度',f"T{g['tile']}/WG{g['wg']}正式Mean {metric(g):.3f} ms，OpenCV/GPU加速比{metric(a)/metric(g):.3f}×。"),
('6. GPU CPU time',f"GPU {metric(g,'cpu_ms'):.3f} ms/frame，对照OpenCV {metric(a,'cpu_ms'):.3f} ms/frame。满速运行的CPU占用与同FPS结论分开。"),
('7. 同完成FPS大核消耗','见下文同FPS实测判定；仅使用双方均绑CPU4–7且实际输出率相近的对照。'),
('8. Tile/WG差异',f"短筛速度/平衡为T{g['tile']}/WG{g['wg']}；RTX4060历史偏向T256/608 WG64，不外推。"),
('9. 数据传输瓶颈',f"正常流程双侧H2D event合计{sum(metric(g,s+'_h2d') for s in ['left','right']):.3f} ms，D2H {sum(metric(g,s+'_d2h') for s in ['left','right']):.3f} ms，逻辑992256/1984512 bytes。独立API短测见MEMORY_PROFILE。没有中间代价体D2H。"),
('10. SGM路径聚合',f"三路径双侧event合计{sum(metric(g,s+'_'+p) for s in ['left','right'] for p in ['path0','path1','path2']):.3f} ms，分路径见RESULTS。event与CPU墙钟可能重叠，不直接相加。"),
('11. CPU Speckle',f"双侧Speckle墙钟合计{sum(metric(g,s+'_speckle_ms') for s in ['left','right']):.3f} ms。它占Host后处理资源，但不能据此解释全部GPU端到端延迟；保留原CPU Speckle。"),
('12. Block和WTA',f"双侧Block event {sum(metric(g,s+'_block_gpu') for s in ['left','right']):.3f} ms，WTA {sum(metric(g,s+'_wta_gpu') for s in ['left','right']):.3f} ms，均需独立列入瓶颈预算。"),
('13. 小Tile',f"T{g['tile']}工作区{max(metric(g,s+'_device_bytes') for s in ['left','right'])/1024**2:.3f} MiB；内存候选T{m['tile']}为{max(metric(m,s+'_device_bytes') for s in ['left','right'])/1024**2:.3f} MiB。短筛小Tile优于T256/T608；受提交次数和热状态影响，不作单因素因果断言。"),
('14. 共享内存带宽竞争','尚无可归因的实际DRAM带宽计数器或并行竞争对照；DDR load/频率不足以证明竞争。Local memory报告GLOBAL，private memory=0不足以推断寄存器压力。'),
('15. 功耗与热降频','无可靠整板功耗采样，瓦数及单帧能耗不可用。CPU热节流已有频率上限与cooling state证据，长测记录见STABILITY。未修改热保护。一次重启中断原因不明，不归因于GPU或温度。'),
('16. 无人机部署',f"当前GPU独立模块实测{g['completed_fps']:.3f} FPS；5/10/15FPS是否满足以FIXED_FPS实际完成、丢帧和deadline为准。现阶段保持OpenCV默认；GPU可作为低FPS、低CPU预算候选。没有VIO/导航联合运行结果，不宣称具备系统部署余量。")]
lines += ['| '+q+' | '+v+' |' for q,v in answers]
lines += ['','## 同FPS的大核CPU预算','']
equal=load('equal-fps-gpu-balance');cpu=load('equal-fps-opencv-big')
fa,fg=cpu['completed_fps'],equal['completed_fps'];ratio=abs(fa-fg)/max(fa,fg)
same_inputs=(cpu['frames_completed']==equal['frames_completed'] and cpu['frames_requested']==equal['frames_requested'] and cpu['dropped']==equal['dropped']==0 and abs(cpu['fps']-equal['fps'])<1e-12)
period_window=equal['frames_requested']/equal['fps']
within_window=same_inputs and max(cpu.get('feed_wall_s',float('inf')),equal.get('feed_wall_s',float('inf')))<=period_window
if within_window or (same_inputs and ratio<=.02):
 ca,cg=metric(cpu,'cpu_ms'),metric(equal,'cpu_ms')
 lines.append(f"双方均绑CPU4–7，同一输入率{equal['fps']:.6f} FPS，完成帧数均{equal['frames_completed']}，无丢帧。OpenCV/GPU CPU time为{ca:.3f}/{cg:.3f} ms/frame，每帧进程大核累计CPU时间降低{100*(1-cg/ca):.2f}%。")
 if within_window:
  common=equal['frames_completed']/period_window
  lines.append(f"按完整{equal['frames_requested']}个输入周期窗口{period_window:.6f}秒核算，双方所有帧都已在窗口内完成，完成率均{common:.6f} FPS。已完成帧CPU预算为{ca*common/10:.3f}%/{cg*common/10:.3f}%（单核100%）。原始日志从首输入到进程结束的时间为{cpu['feed_wall_s']:.6f}/{equal['feed_wall_s']:.6f}秒，对应FPS {fa:.6f}/{fg:.6f}；差异来自末帧处理及结束时刻，保留原值，不冒充完全相同的计时长度。")
 else:lines.append(f"按原始进程结束时刻完成FPS {fa:.6f}/{fg:.6f}，差异{100*ratio:.2f}%，只作为近似相同FPS对照。")
 lines.append('上述CPU time是该进程的累计执行时间，不包括初始化及其他进程/内核worker；整机每核占用另含其他服务。')
else:lines.append(f"当前实际FPS {fa:.4f}/{fg:.4f}，完成{cpu['frames_completed']}/{equal['frames_completed']}，丢帧{cpu['dropped']}/{equal['dropped']}，未达到同任务负载条件，不能给出同FPS省大核百分比。")
lines += ['','## 后续建议（仅建议，未实施）','','1. 按正式GPU事件时间优先拆解SGM、Block、WTA开销，先定位提交/屏障与实际访存行为，再限定一个可逐位验证的小改动。','2. 评估现有散热条件下的稳定频率与最低可用延迟；当前结果不能当作最高频率恒定性能。','3. 保持全尺寸、D128、三路径与左右两遍约束，5/10/15/20FPS分别需要200/100/66.667/50 ms Processing预算，仅是预算，不是性能预测。','4. 不重新实施已淘汰的GPU Label Propagation Speckle；Ring默认关闭。','5. VIO/导航联合资源与真实相机到达行为留待后续阶段。']
(R/'NEXT_STEP.md').write_text('\n'.join(lines)+'\n')
# Verify every required continuous stability interval before reporting completion.
for seconds in [300,1800]:
 for backend in ['opencv-best','gpu-balance']:
  d=load(f'stability{seconds}-'+backend)
  if d['exit_code'] or d['wall_s']<seconds or metric(d,'submit_wait_ms')*d['frames_completed']/1000<seconds:raise RuntimeError('Insufficient continuous stability interval '+d['label'])
  csvpath=O/(d['label']+'.csv');raw=csvpath.read_text().splitlines();header=next(i for i,x in enumerate(raw) if x.startswith('frame,processing_ms,'));import csv
  rows=list(csv.DictReader([raw[header]]+[x for x in raw[header+1:] if x.split(',')[0].isdigit() and len(x.split(','))==len(raw[header].split(','))]))
  readerstats=reader.get(d);size=max(1,len(rows)//4)
  with (R/'STABILITY.md').open('a') as out:
   out.write(f"\n## {d['label']}\n\n连续{d['wall_s']:.3f}秒，exit={d['exit_code']}。首/末四分之一平均Processing {statistics.mean(float(x['processing_ms']) for x in rows[:size]):.3f}/{statistics.mean(float(x['processing_ms']) for x in rows[-size:]):.3f} ms。\n\n")
   out.write('启动后60–120秒与末60秒RSS/PSS中位数变化分别为 '+str(readerstats.get('rss_mib_steady_median_change'))+' / '+str(readerstats.get('pss_mib_steady_median_change'))+' MiB；短时间有限样本不能证明绝对无泄漏。完整频率/温度/驱动原始值见resource-summary.json与global-telemetry.jsonl。\n')
# Summarize standalone transfer timings after five warmup iterations.
p=O/'transfer.stdout';raw=p.read_text().splitlines();header=next(i for i,x in enumerate(raw) if x.startswith('size,mode,'));import csv
rows=list(csv.DictReader([raw[header]]+[x for x in raw[header+1:] if x.split(',')[0].isdigit()]))
if any(int(x['errors']) for x in rows):raise RuntimeError('transfer verification errors')
with (R/'MEMORY_PROFILE.md').open('a') as out:
 out.write('\n## Host传输API短测\n\n普通/ALLOC_HOST_PTR/USE_HOST_PTR分别对应mode0/1/2。每组统计后10次，单位ms；blocking与map/memcpy/unmap同步的Host墙钟，不能当作物理DRAM带宽。\n\n| Bytes | mode | Write | Read | Map write | Map read |\n|---:|---:|---:|---:|---:|---:|\n')
 for size in sorted({int(x['size']) for x in rows}):
  for mode in range(3):
   group=[x for x in rows if int(x['size'])==size and int(x['mode'])==mode and int(x['iteration'])>=5]
   out.write(f'| {size} | {mode} | '+' | '.join(f"{statistics.mean(float(x[k]) for x in group):.6f}" for k in ['write_host_ms','read_host_ms','map_write_host_ms','map_read_host_ms'])+' |\n')
 out.write('\n## clCreateBuffer实际返回容量\n\nCL_MEM_SIZE是逻辑容量，不代表驱动物理开销。\n\n| Tile | 分配次数 | 最大请求bytes | 最大CL_MEM_SIZE bytes | 错误数 |\n|---:|---:|---:|---:|---:|\n')
 for tile in [32,64,128,256,608]:
  text=(O/f'memory-t{tile}.stderr').read_text();matches=re.findall(r'BUFFER_TRACE requested=(\d+) actual=(\d+) status=(-?\d+) query_status=(-?\d+)',text)
  if not matches:raise RuntimeError('Missing buffer trace')
  errors=sum(int(s)!=0 or int(q)!=0 or requested!=actual for requested,actual,s,q in matches)
  out.write(f'| {tile} | {len(matches)} | {max(int(x[0]) for x in matches)} | {max(int(x[1]) for x in matches)} | {errors} |\n')
  if errors:raise RuntimeError('Buffer trace error')
wta=(O/'wta-correctness.stdout').read_text()
if 'PASS crafted WTA' not in wta:raise RuntimeError('WTA did not pass')
with (R/'CORRECTNESS.md').open('a') as out:out.write('\n补充crafted WTA验证已通过：`'+wta.strip()+'`。\n')
(R/'CORRECTNESS.md').write_text((R/'CORRECTNESS.md').read_text().replace('独立crafted WTA补充验证仍待完成','独立crafted WTA补充验证已完成'))
(R/'results-v2.0/V2_COMPLETE.json').write_text(json.dumps({'status':'complete','formal_labels':[x.stem for x in O.glob('formal-*.json') if x.stem!='formal-summary'],'outputs':'Nine core Markdown reports, raw remote archive, quality figures, resource summaries','stop':'V2.0; no V2.1 implementation'},indent=2))
print('V2.0 reports finalized')
