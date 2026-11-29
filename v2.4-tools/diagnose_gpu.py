#!/usr/bin/env python3
"""Read-only host/sandbox GPU diagnostics. No kernels, benchmarks, sudo or SSH."""
import argparse,ctypes,ctypes.util,fcntl,glob,json,os,platform,subprocess,time
from pathlib import Path

def command(argv):
    try:
        p=subprocess.run(argv,capture_output=True,text=True,timeout=20)
        return {'command':argv,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
    except (OSError,subprocess.TimeoutExpired) as exc:
        return {'command':argv,'error':str(exc)}
def read(path):
    try:return Path(path).read_text()
    except OSError as exc:return {'error':str(exc)}
def enumerate_opencl(library):
    result={'library':library}
    try:
        cl=ctypes.CDLL(library)
        get_platforms=cl.clGetPlatformIDs
        get_platforms.argtypes=[ctypes.c_uint,ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_uint)]
        get_platforms.restype=ctypes.c_int
        count=ctypes.c_uint();rc=get_platforms(0,None,ctypes.byref(count))
        result.update(returncode=rc,platform_count=count.value,platforms=[])
        if rc or not count.value:return result
        platforms=(ctypes.c_void_p*count.value)();rc=get_platforms(count.value,platforms,None)
        if rc:result['enumeration_error']=rc;return result
        info=cl.clGetPlatformInfo;info.argtypes=[ctypes.c_void_p,ctypes.c_uint,ctypes.c_size_t,ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t)];info.restype=ctypes.c_int
        devices=cl.clGetDeviceIDs;devices.argtypes=[ctypes.c_void_p,ctypes.c_ulonglong,ctypes.c_uint,ctypes.POINTER(ctypes.c_void_p),ctypes.POINTER(ctypes.c_uint)];devices.restype=ctypes.c_int
        device_info=cl.clGetDeviceInfo;device_info.argtypes=info.argtypes;device_info.restype=ctypes.c_int
        def string(fn,handle,key):
            size=ctypes.c_size_t();err=fn(handle,key,0,None,ctypes.byref(size))
            if err:return {'error':err}
            buf=ctypes.create_string_buffer(size.value);err=fn(handle,key,size.value,buf,None)
            return {'error':err} if err else buf.value.decode(errors='replace')
        for handle in platforms:
            entry={'name':string(info,handle,0x0902),'gpu_devices':[]};n=ctypes.c_uint()
            err=devices(handle,4,0,None,ctypes.byref(n));entry['gpu_query_rc']=err
            if not err and n.value:
                ids=(ctypes.c_void_p*n.value)();err=devices(handle,4,n.value,ids,None)
                if not err:
                    for d in ids:entry['gpu_devices'].append({key:string(device_info,d,value) for key,value in [('name',0x102B),('driver',0x102D),('device_version',0x102F)]})
            result['platforms'].append(entry)
    except (OSError,AttributeError) as exc:result['load_error']=str(exc)
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    if args.output.exists():raise SystemExit('Refusing to overwrite '+str(args.output))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    data={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'uname':platform.uname()._asdict(),'uid':os.getuid(),'gid':os.getgid(),'groups':os.getgroups(),'device_nodes':glob.glob('/dev/dri/*')+glob.glob('/dev/nvidia*'),'pid1':read('/proc/1/comm'),'uid_map':read('/proc/self/uid_map'),'gid_map':read('/proc/self/gid_map'),'dev_mounts':[l for l in Path('/proc/self/mountinfo').read_text().splitlines() if ' /dev ' in l],'nvidia_kernel':read('/proc/driver/nvidia/version'),'sysfs_render_nodes':{p:read(p+'/dev') for p in glob.glob('/sys/class/drm/renderD*')},'icd_files':{p:read(p) for p in glob.glob('/etc/OpenCL/vendors/*.icd')},'commands':[]}
    commands=[['id'],['nvidia-smi'],['clinfo','-l'],['getent','group','video','render'],['ldd','/usr/bin/clinfo'],['ldd','/usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl.so'],['ldd','/lib/x86_64-linux-gnu/libnvidia-opencl.so.1']]
    with open('/tmp/sgbm-local-benchmark.lock','a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for argv in commands:data['commands'].append(command(argv))
        libraries=[ctypes.util.find_library('OpenCL'),'/lib/x86_64-linux-gnu/libOpenCL.so.1','/usr/local/cuda-11.8/lib64/libOpenCL.so.1']
        data['opencl_loaders']=[enumerate_opencl(p) for p in dict.fromkeys(libraries) if p]
    args.output.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'output':str(args.output),'device_nodes':data['device_nodes'],'pid1':data['pid1'],'opencl':[{k:v for k,v in item.items() if k!='platforms'} for item in data['opencl_loaders']]},indent=2,ensure_ascii=False))
if __name__=='__main__':main()
