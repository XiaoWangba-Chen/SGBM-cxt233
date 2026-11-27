"""Publish the important-test checkpoint without claiming V2.0 completion."""
import json
from pathlib import Path
from resources import Resources
R=Path(__file__).resolve().parent.parent;O=R/'results-v2.0/remote'
if not (O/'PRIORITY_COMPLETE').exists():raise SystemExit('Priority checkpoint not complete')
def load(name):return json.loads((O/(name+'.json')).read_text())
def mean(d,k):return d['metrics'][k]['mean']
g=load('priority-gpu-preview');cpu=load('equal-fps-opencv-big');equal=load('equal-fps-gpu-balance');stability=load('stability300-gpu-balance')
window=equal['frames_requested']/equal['fps'];within=(cpu['frames_requested']==equal['frames_requested'] and cpu['frames_completed']==equal['frames_completed'] and cpu['dropped']==equal['dropped']==0 and cpu['fps']==equal['fps'] and max(cpu['feed_wall_s'],equal['feed_wall_s'])<=window)
r=Resources(O).get(stability);active=mean(stability,'submit_wait_ms')*stability['frames_completed']/1000
if active<300 or stability['exit_code']:raise RuntimeError('Continuous GPU run insufficient')
lines=['','## 优先关键验证结果（V2.0尚未全部完成）','','- 完整整数中间量与最终候选35对Q4/LR/float32深度逐位验证通过；crafted WTA 18,180像素补充验证通过。',f"- GPU T{g['tile']}/WG{g['wg']}复核：5帧预热、70帧统计，Mean {mean(g,'processing_ms'):.3f} ms，P95 {g['metrics']['processing_ms']['p95']:.3f} ms，CPU time {mean(g,'cpu_ms'):.3f} ms/frame。此项不是525帧正式结果。",'- 5FPS输入下三种后端均未达标，丢帧、超期与实际FPS见FIXED_FPS。']
if within:
 ca,cg=mean(cpu,'cpu_ms'),mean(equal,'cpu_ms');saving=100*(1-cg/ca)
 lines.append(f"- 同任务输入：双方都绑CPU4–7，输入{equal['fps']:.6f} FPS，完成{equal['frames_completed']}/{equal['frames_requested']}帧，无丢帧。按完整输入周期窗口{window:.6f}秒核算，所有帧均在窗口内完成，完成率相同；进程大核CPU time {ca:.3f}/{cg:.3f} ms/frame，GPU低{saving:.2f}%。对应完成帧CPU预算{ca*equal['fps']/10:.3f}%/{cg*equal['fps']/10:.3f}%（单核100%）。")
 lines.append(f"- 保留末帧结束口径：OpenCV/GPU feed wall {cpu['feed_wall_s']:.6f}/{equal['feed_wall_s']:.6f}秒，原始结束FPS {cpu['completed_fps']:.6f}/{equal['completed_fps']:.6f}。上述相同完成率使用完整输入周期窗口，未改写原始数据。")
else:lines.append('- 同完成FPS条件尚未满足，不能给出同FPS大核节省比例。')
lines.append(f"- GPU连续验证：进程墙钟{stability['wall_s']:.3f}秒，累计submit/wait {active:.3f}秒，{stability['frames_completed']}帧，exit=0；Mean {mean(stability,'processing_ms'):.3f} ms，P95 {stability['metrics']['processing_ms']['p95']:.3f} ms。已完成5分钟运行，不能代替30分钟稳定性结论。")
lines.append(f"- 稳态RSS/PSS中位数变化（60–120秒对末60秒）：{r.get('rss_mib_steady_median_change')} / {r.get('pss_mib_steady_median_change')} MiB。完整内存与热趋势待长测。")
lines += ['','### GPU70帧分阶段观测','','双侧合计，GPU阶段使用Event时间，CPU Speckle使用Host墙钟；Host wait包含GPU执行，不能与Event直接叠加。','','| 阶段 | ms/双目帧 | 计时类型 |','|---|---:|---|']
for title,keys,kind in [('特征',['feature_gpu'],'GPU event'),('BT',['bt_gpu'],'GPU event'),('Block H+V',['block_gpu'],'GPU event'),('SGM三路径',['path0','path1','path2'],'GPU event'),('WTA',['wta_gpu'],'GPU event'),('H2D',['h2d'],'GPU event'),('D2H',['d2h'],'GPU event'),('CPU Speckle',['speckle_ms'],'Host wall')]:
 value=sum(mean(g,side+'_'+key) for side in ['left','right'] for key in keys)
 lines.append(f'| {title} | {value:.3f} | {kind} |')
lines += ['','当前瓶颈观测：SGM、Block和WTA都占用大量GPU时间，正常流程传输event小于1ms；独立Host传输API对照仍待补齐。CPU Speckle是Host阶段的重要开销，但不能用它解释约1.9秒端到端延迟。','', '当前判断：OpenCL移植与整数正确性已验证；GPU有显著降低Host进程CPU预算的价值，但当前完整算法吞吐不足5FPS。保持OpenCV产品默认后端，继续补齐GPU525帧、30分钟持续测试及内存/传输项目。']
with (R/'RESULTS.md').open('a') as out:out.write('\n'.join(lines)+'\n')
(R/'results-v2.0/PRIORITY_VERIFIED.json').write_text(json.dumps({'scope':'Important-test checkpoint only; V2.0 remains incomplete','same_input_period_window_valid':within,'gpu_continuous_active_s':active,'gpu_preview_frames':g['frames_completed'],'cpu_ms_per_frame':{'opencv_big':mean(cpu,'cpu_ms'),'gpu':mean(equal,'cpu_ms')}},indent=2))
print('Important checkpoint report generated')
