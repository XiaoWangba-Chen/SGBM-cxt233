import ctypes as C,json
from pathlib import Path
lib=C.CDLL('/lib/aarch64-linux-gnu/libOpenCL.so.1');P=C.c_void_p;U=C.c_uint;L=C.c_ulonglong;S=C.c_size_t
lib.clGetPlatformIDs.argtypes=[U,C.POINTER(P),C.POINTER(U)];lib.clGetDeviceIDs.argtypes=[P,L,U,C.POINTER(P),C.POINTER(U)];lib.clGetDeviceInfo.argtypes=[P,U,S,P,C.POINTER(S)];lib.clGetPlatformInfo.argtypes=[P,U,S,P,C.POINTER(S)]
def value(fn,handle,key,kind=None):
 n=S();e=fn(handle,key,0,None,C.byref(n))
 if e:return {'error':e}
 b=C.create_string_buffer(n.value);e=fn(handle,key,n.value,b,None)
 if e:return {'error':e}
 if kind=='text':return b.raw.rstrip(b'\0').decode(errors='replace')
 if kind:return int(kind.from_buffer_copy(b.raw).value)
 return list(b.raw)
np=U();e=lib.clGetPlatformIDs(0,None,C.byref(np));out={'platform_count_exit':e,'platforms':[]}
ps=(P*np.value)();lib.clGetPlatformIDs(np,ps,None)
fields={'type':(0x1000,L),'vendor_id':(0x1001,U),'compute_units':(0x1002,U),'max_work_item_dimensions':(0x1003,U),'max_work_group_size':(0x1004,S),'address_bits':(0x100d,U),'max_alloc':(0x1010,L),'global_memory':(0x101f,L),'local_memory_type':(0x1022,U),'local_memory':(0x1023,L),'profiling_timer_resolution_ns':(0x1025,S),'queue_properties':(0x102a,L),'name':(0x102b,'text'),'vendor':(0x102c,'text'),'driver_version':(0x102d,'text'),'device_version':(0x102f,'text'),'extensions':(0x1030,'text'),'host_unified_memory':(0x1035,U),'opencl_c_version':(0x103d,'text')}
for name,key in [('char',0x1006),('short',0x1007),('int',0x1008),('long',0x1009),('float',0x100a),('double',0x100b),('half',0x1034)]:fields['preferred_vector_width_'+name]=(key,U)
for p in ps:
 pp={k:value(lib.clGetPlatformInfo,p,c,'text') for k,c in [('name',0x0902),('version',0x0901),('vendor',0x0903),('profile',0x0900),('extensions',0x0904)]};nd=U();e=lib.clGetDeviceIDs(p,0xffffffff,0,None,C.byref(nd));pp['device_count_exit']=e;pp['devices']=[]
 ds=(P*nd.value)();lib.clGetDeviceIDs(p,0xffffffff,nd,ds,None)
 for d in ds:
  x={k:value(lib.clGetDeviceInfo,d,key,t) for k,(key,t) in fields.items()};dim=x['max_work_item_dimensions'];sizes=(S*dim)();e=lib.clGetDeviceInfo(d,0x1005,C.sizeof(sizes),sizes,None);x['max_work_item_sizes']=list(sizes) if not e else {'error':e};pp['devices'].append(x)
 out['platforms'].append(pp)
Path('/home/hzhy/sgbm-benchmark/rk3576-v2.0/results/environment/opencl-all-fields.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
