#!/usr/bin/env python3
"""Native RK3576 runner. Immutable per-run directories, raw per-frame data and sampled telemetry."""
import csv, glob, hashlib, json, os, re, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sensors():
    out={}
    for pattern in ('/sys/class/thermal/thermal_zone*/temp','/sys/devices/system/cpu/cpufreq/policy*/scaling_cur_freq'):
        for p in glob.glob(pattern):
            try: out[p]=Path(p).read_text().strip()
            except OSError: pass
    return out

def tasks(pid):
    result={}
    for path in glob.glob(f'/proc/{pid}/task/*/stat'):
        try:
            raw=Path(path).read_text(); fields=raw[raw.rindex(')')+2:].split()
            result[Path(path).parent.name]={'cpu_ticks':int(fields[11])+int(fields[12]),'cpu':int(fields[36])}
        except (OSError,ValueError,IndexError): pass
    return result

def pct(a,q):
    a=sorted(a); k=(len(a)-1)*q; lo=int(k);hi=min(lo+1,len(a)-1)
    return a[lo]*(hi-k)+a[hi]*(k-lo) if lo!=hi else a[lo]

def run(out, label, build='base', backend='neon', threads=1, scale=1, D=128, mode=0, profile=False, verify=False, frames=30, warmup=5):
    binary=ROOT/f'build-{build}/custom_benchmark'
    cmd=['taskset','-c','4-7',str(binary),str(Path(os.environ.get('SGBM_DATA_DIR',str(ROOT.parent/'data')))),str(threads),str(scale),str(warmup),str(frames),str(D),backend,'3',str(mode)]
    env={**os.environ,'ACE_UNAV_TRACE':'summary','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':str(threads)}
    if profile: env['SGBM_PROFILE']='1'
    if verify:
        cache=ROOT/('reference-cache-'+Path(cmd[4]).name);cache.mkdir(exist_ok=True)
        signature={'reference_source':sha(ROOT/'source/reference_sgm.cpp'),'calibration':sha(ROOT.parent/'calibration.hpp'),'inputs':sha(Path(cmd[4])/'provenance.json') if (Path(cmd[4])/'provenance.json').exists() else sha(ROOT.parent/'provenance.json')}
        marker=cache/'provenance.json'
        if marker.exists() and json.loads(marker.read_text())!=signature: raise RuntimeError('Reference cache provenance mismatch')
        if not marker.exists(): marker.write_text(json.dumps(signature,indent=2))
        env['SGBM_REFERENCE_DIR']=str(cache)
    before=sensors(); samples=[]
    with (out/(label+'.csv')).open('w') as stdout,(out/(label+'.log')).open('w') as stderr:
        p=subprocess.Popen(cmd,stdout=stdout,stderr=stderr,env=env)
        start=time.monotonic()
        while p.poll() is None:
            samples.append({'seconds':time.monotonic()-start,'sensors':sensors(),'tasks':tasks(p.pid)})
            time.sleep(.1)
    meta=dict(frequency_protocol=os.environ.get('SGBM_FREQUENCY_PROTOCOL','uncontrolled'),label=label,command=cmd,build=build,backend=backend,threads_requested=threads,scale=scale,disparities=D,parallel_mode=mode,profile=profile,verify=verify,frames=frames,warmup=warmup,binary_sha256=sha(binary),input_manifest_sha256=sha(Path(cmd[4])/'pairs.txt'),input_provenance_sha256=sha(Path(cmd[4])/'provenance.json') if (Path(cmd[4])/'provenance.json').exists() else sha(ROOT.parent/'provenance.json'),sensors_before=before,sensors_after=sensors(),wall_s=time.monotonic()-start,exit_code=p.returncode)
    (out/(label+'.telemetry.json')).write_text(json.dumps(samples))
    tids={tid for sample in samples for tid in sample['tasks']}
    active={tid for tid in tids if max((s['tasks'].get(tid,{}).get('cpu_ticks',0) for s in samples),default=0)-min((s['tasks'][tid]['cpu_ticks'] for s in samples if tid in s['tasks']),default=0)>0}
    observed_freq={int(v) for sample in samples for k,v in sample['sensors'].items() if k.endswith('policy4/scaling_cur_freq')}
    meta['big_frequency_observed_khz']=sorted(observed_freq)
    meta['frequency_valid']=not os.environ.get('SGBM_FREQUENCY_PROTOCOL') or observed_freq=={1608000}
    meta.update(threads_observed_max=max((len(s['tasks']) for s in samples),default=0),threads_cpu_ticks_observed=len(active))
    if p.returncode==0:
        rows=list(csv.DictReader((out/(label+'.csv')).open()))
        if len(rows)!=frames: raise RuntimeError((label,len(rows)))
        for key in rows[0]:
            if key=='frame':continue
            values=[float(r[key]) for r in rows]
            meta[key]=dict(mean=sum(values)/len(values),p50=pct(values,.5),p95=pct(values,.95),p99=pct(values,.99),max=max(values))
        log=(out/(label+'.log')).read_text()
        meta['peak_rss_mib']=int(re.search(r'peak_rss_kib=(\d+)',log)[1])/1024
        meta['valid_fraction']=sum(int(r['valid']) for r in rows)/sum(int(r['sampled']) for r in rows)
        meta['lr_reject_fraction']=sum(int(r['lr_rejected']) for r in rows)/max(1,sum(int(r['lr_candidates']) for r in rows))
        meta['reference_comparisons']=len(re.findall('mismatches=0',log)) if verify else None
    if p.returncode==0 and backend!='opencv' and not verify:
        # Untimed attestation from the exact same executable and configuration.
        attcmd=cmd.copy();attcmd[7]='0';attcmd[8]='1'
        attenv={**env,'SGBM_DISPATCH_TRACE':'1'};attenv.pop('SGBM_REFERENCE_DIR',None)
        att=subprocess.run(attcmd,env=attenv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        (out/(label+'.dispatch.log')).write_text(att.stdout)
        meta['dispatch_attestation_exit_code']=att.returncode
        if att.returncode:raise RuntimeError('dispatch attestation failed: '+label)
    (out/(label+'.json')).write_text(json.dumps(meta,indent=2))
    print(label,'exit',p.returncode,'ms',meta.get('processing_ms',{}).get('mean'),'core-ms',meta.get('cpu_ms',{}).get('mean'),flush=True)
    if p.returncode or (not verify and not meta['frequency_valid']): raise RuntimeError(label+' exit/frequency validation failed')
    return meta

def main():
    suite=sys.argv[1];out=ROOT/('results-'+suite+'-'+('locked-' if os.environ.get('SGBM_FREQUENCY_PROTOCOL') else '')+time.strftime('%Y%m%d-%H%M%S'));out.mkdir()
    (ROOT/'reference-cache').mkdir(exist_ok=True)
    entries=[]
    def do(label,**kwargs):
        entries.append(run(out,label,**kwargs));(out/'summary.json').write_text(json.dumps(entries,indent=2))
    if suite=='diagnose':
        for scale,D in [(1,128),(.5,64)]:
            for backend in ['scalar','neon']:
                do(f'{backend}-s{scale}-d{D}-profile',backend=backend,scale=scale,D=D,profile=True)
    elif suite=='fair':
        for scale,D in [(1,128),(1,96),(1,64),(.5,128),(.5,64)]:
            for backend,threads,mode in [('opencv',1,0),('opencv',4,0),('scalar',1,0),('neon',1,0),('neon',1,1)]:
                do(f'{backend}-t{threads}-s{scale}-d{D}-m{mode}',backend=backend,threads=threads,scale=scale,D=D,mode=mode)
        for scale,D in [(1,128),(.5,64)]:
            do(f'neon-t1-s{scale}-d{D}-m2',scale=scale,D=D,mode=2)
    elif suite=='candidates':
        for build in sys.argv[2:]:
            for scale,D in [(1,128),(.5,64)]:
                do(f'{build}-s{scale}-d{D}-profile',build=build,scale=scale,D=D,profile=True)
    elif suite=='verify':
        # Correctness only: run at most two independent processes, never with performance jobs.
        # Populate different configuration caches first; all later phases only read PNG references.
        import concurrent.futures
        data=Path(os.environ.get('SGBM_DATA_DIR',str(ROOT.parent/'data')))
        cache=ROOT/('reference-cache-'+data.name);cache.mkdir(exist_ok=True)
        signature={'reference_source':sha(ROOT/'source/reference_sgm.cpp'),'calibration':sha(ROOT.parent/'calibration.hpp'),'inputs':sha(data/'provenance.json') if (data/'provenance.json').exists() else sha(ROOT.parent/'provenance.json')}
        marker=cache/'provenance.json'
        if marker.exists() and json.loads(marker.read_text())!=signature: raise RuntimeError('Reference cache provenance mismatch')
        if not marker.exists():marker.write_text(json.dumps(signature,indent=2))
        jobs=[]
        for build in sys.argv[2:]:
            for scale,D in ([(1,128),(1,96),(1,64),(.5,128),(.5,64)] if build in ['base','combined'] else [(1,128),(.5,64)]):
                for backend,mode in ([('scalar',0),('neon',0),('neon',1),('neon',2)] if build in ['base','combined'] else [('neon',0)]):
                    jobs.append((f'{build}-{backend}-s{scale}-d{D}-m{mode}',dict(build=build,backend=backend,scale=scale,D=D,mode=mode,verify=True)))
        populate=[job for job in jobs if job[1]['build']=='base' and job[1]['backend']=='scalar']
        remaining=[job for job in jobs if job not in populate]
        for phase in [populate,remaining]:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                futures=[executor.submit(run,out,label,**kwargs) for label,kwargs in phase]
                for future in concurrent.futures.as_completed(futures):
                    entries.append(future.result());(out/'summary.json').write_text(json.dumps(entries,indent=2))
    elif suite=='parallel_profile':
        for build in ['base','combined']:
            for scale,D in [(1,128),(.5,64)]:
                do(f'{build}-s{scale}-d{D}-m1-profile',build=build,scale=scale,D=D,mode=1,profile=True)
    elif suite=='extra':
        for scale,D in [(1,128),(.5,64)]:
            do(f'opencv-t2-s{scale}-d{D}-m0',backend='opencv',threads=2,scale=scale,D=D)
            do(f'combined-scalar-s{scale}-d{D}-m0',build='combined',backend='scalar',scale=scale,D=D)
    elif suite=='hover497':
        for scale,D in [(1,128),(.5,64)]:
            for backend,threads,mode,build in [('opencv',4,0,'base'),('neon',1,1,'combined')]:
                do(f'{backend}-{build}-s{scale}-d{D}-m{mode}',build=build,backend=backend,threads=threads,scale=scale,D=D,mode=mode,frames=492)
    elif suite=='chosen':
        build=sys.argv[2]
        for scale,D in [(1,128),(1,96),(1,64),(.5,128),(.5,64)]:
            for mode in [0,1,2]:
                do(f'{build}-s{scale}-d{D}-m{mode}',build=build,scale=scale,D=D,mode=mode)
    else: raise ValueError(suite)
    (out/'source-sha256.json').write_text(json.dumps({str(p.relative_to(ROOT/'source')):sha(p) for p in (ROOT/'source').rglob('*') if p.is_file() and '.git' not in p.parts},indent=2))
    print(out,flush=True)
if __name__=='__main__':main()
