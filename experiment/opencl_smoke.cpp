#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

static void check(cl_int e, const char *what) {
    if (e != CL_SUCCESS) { std::cerr << what << " failed: " << e << '\n'; std::exit(2); }
}
static std::string info(cl_device_id d, cl_device_info key) {
    size_t n=0; check(clGetDeviceInfo(d,key,0,nullptr,&n),"clGetDeviceInfo(size)");
    std::string s(n,'\0'); check(clGetDeviceInfo(d,key,n,s.data(),nullptr),"clGetDeviceInfo");
    if (!s.empty() && s.back()=='\0') s.pop_back(); return s;
}
int main() {
    cl_uint np=0; check(clGetPlatformIDs(0,nullptr,&np),"clGetPlatformIDs");
    std::vector<cl_platform_id> ps(np); check(clGetPlatformIDs(np,ps.data(),nullptr),"clGetPlatformIDs");
    cl_platform_id p=nullptr; cl_device_id dev=nullptr;
    for(auto q:ps){ cl_uint n=0; if(clGetDeviceIDs(q,CL_DEVICE_TYPE_GPU,0,nullptr,&n)!=CL_SUCCESS||!n)continue;
      std::vector<cl_device_id> ds(n); if(clGetDeviceIDs(q,CL_DEVICE_TYPE_GPU,n,ds.data(),nullptr)!=CL_SUCCESS)continue;
      for(auto x:ds) if(info(x,CL_DEVICE_VENDOR).find("NVIDIA")!=std::string::npos){p=q;dev=x;break;} if(dev)break; }
    if(!dev){std::cerr<<"No NVIDIA GPU OpenCL device found\n";return 3;}
    cl_uint dim=0; cl_ulong local=0,global=0; size_t maxwg=0;
    check(clGetDeviceInfo(dev,CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS,sizeof(dim),&dim,nullptr),"dimensions");
    check(clGetDeviceInfo(dev,CL_DEVICE_MAX_WORK_GROUP_SIZE,sizeof(maxwg),&maxwg,nullptr),"workgroup");
    check(clGetDeviceInfo(dev,CL_DEVICE_LOCAL_MEM_SIZE,sizeof(local),&local,nullptr),"local memory");
    check(clGetDeviceInfo(dev,CL_DEVICE_GLOBAL_MEM_SIZE,sizeof(global),&global,nullptr),"global memory");
    std::cout<<"platform="<<info(dev,CL_DEVICE_PLATFORM)<<"\ndevice="<<info(dev,CL_DEVICE_NAME)
      <<"\nversion="<<info(dev,CL_DEVICE_VERSION)<<"\nopencl_c="<<info(dev,CL_DEVICE_OPENCL_C_VERSION)
      <<"\nmax_work_group="<<maxwg<<"\nlocal_mem_bytes="<<local<<"\nglobal_mem_bytes="<<global<<'\n';
    cl_int err=0; cl_context ctx=clCreateContext(nullptr,1,&dev,nullptr,nullptr,&err);check(err,"clCreateContext");
    cl_command_queue q=clCreateCommandQueue(ctx,dev,CL_QUEUE_PROFILING_ENABLE,&err);check(err,"clCreateCommandQueue");
    const char *src="__kernel void add(__global const uint* a,__global const uint* b,__global uint* c,uint n){size_t i=get_global_id(0);if(i<n)c[i]=a[i]+b[i];}";
    cl_program prog=clCreateProgramWithSource(ctx,1,&src,nullptr,&err);check(err,"clCreateProgramWithSource");
    err=clBuildProgram(prog,1,&dev,"-cl-std=CL1.2",nullptr,nullptr);
    if(err!=CL_SUCCESS){size_t n=0;clGetProgramBuildInfo(prog,dev,CL_PROGRAM_BUILD_LOG,0,nullptr,&n);std::string log(n,'\0');clGetProgramBuildInfo(prog,dev,CL_PROGRAM_BUILD_LOG,n,log.data(),nullptr);std::cerr<<log<<'\n';check(err,"clBuildProgram");}
    cl_kernel k=clCreateKernel(prog,"add",&err);check(err,"clCreateKernel");
    constexpr size_t n=1<<20; std::vector<uint32_t>a(n),b(n),c(n);for(size_t i=0;i<n;i++){a[i]=i;b[i]=3*i+7;}
    cl_mem da=clCreateBuffer(ctx,CL_MEM_READ_ONLY,n*4,nullptr,&err);check(err,"buffer a");
    cl_mem db=clCreateBuffer(ctx,CL_MEM_READ_ONLY,n*4,nullptr,&err);check(err,"buffer b");
    cl_mem dc=clCreateBuffer(ctx,CL_MEM_WRITE_ONLY,n*4,nullptr,&err);check(err,"buffer c");
    cl_event w1,w2,ke,rd;auto t0=std::chrono::steady_clock::now();
    check(clEnqueueWriteBuffer(q,da,CL_FALSE,0,n*4,a.data(),0,nullptr,&w1),"write a");
    check(clEnqueueWriteBuffer(q,db,CL_FALSE,0,n*4,b.data(),0,nullptr,&w2),"write b");
    check(clSetKernelArg(k,0,sizeof(da),&da),"arg0");check(clSetKernelArg(k,1,sizeof(db),&db),"arg1");check(clSetKernelArg(k,2,sizeof(dc),&dc),"arg2");cl_uint nn=n;check(clSetKernelArg(k,3,sizeof(nn),&nn),"arg3");
    size_t g=n,l=256;check(clEnqueueNDRangeKernel(q,k,1,nullptr,&g,&l,0,nullptr,&ke),"kernel");
    check(clEnqueueReadBuffer(q,dc,CL_FALSE,0,n*4,c.data(),0,nullptr,&rd),"read");check(clWaitForEvents(1,&rd),"wait");
    auto t1=std::chrono::steady_clock::now(); size_t bad=0;for(size_t i=0;i<n;i++)bad+=c[i]!=a[i]+b[i];
    cl_ulong s=0,e=0;check(clGetEventProfilingInfo(ke,CL_PROFILING_COMMAND_START,sizeof(s),&s,nullptr),"profile start");check(clGetEventProfilingInfo(ke,CL_PROFILING_COMMAND_END,sizeof(e),&e,nullptr),"profile end");
    std::cout<<"count="<<n<<" bad="<<bad<<" kernel_event_ms="<<(e-s)/1e6<<" host_end_to_end_ms="<<std::chrono::duration<double,std::milli>(t1-t0).count()<<"\n";
    clReleaseEvent(w1);clReleaseEvent(w2);clReleaseEvent(ke);clReleaseEvent(rd);clReleaseMemObject(da);clReleaseMemObject(db);clReleaseMemObject(dc);clReleaseKernel(k);clReleaseProgram(prog);clReleaseCommandQueue(q);clReleaseContext(ctx);return bad?4:0;
}
