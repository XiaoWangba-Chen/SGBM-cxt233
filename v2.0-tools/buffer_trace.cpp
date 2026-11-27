#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <dlfcn.h>
#include <chrono>
#include <cstdio>
extern "C" cl_mem clCreateBuffer(cl_context ctx,cl_mem_flags flags,size_t n,void* host,cl_int* error){
 using Fn=cl_mem(*)(cl_context,cl_mem_flags,size_t,void*,cl_int*);
 using Info=cl_int(*)(cl_mem,cl_mem_info,size_t,void*,size_t*);
 static Fn original=reinterpret_cast<Fn>(dlsym(RTLD_NEXT,"clCreateBuffer"));
 static Info info=reinterpret_cast<Info>(dlsym(RTLD_NEXT,"clGetMemObjectInfo"));
 cl_int own=0;auto t=std::chrono::steady_clock::now();auto b=original(ctx,flags,n,host,error?error:&own);double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();size_t actual=0;cl_int query=b?info(b,CL_MEM_SIZE,sizeof(actual),&actual,nullptr):CL_INVALID_MEM_OBJECT;
 fprintf(stderr,"BUFFER_TRACE requested=%zu actual=%zu status=%d query_status=%d allocate_host_ms=%.6f\n",n,actual,error?*error:own,query,ms);return b;
}
