#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <vector>
#include <stdexcept>
#include <chrono>
#include <iostream>
#include <string>
#include <algorithm>
static void ck(cl_int e){if(e)throw std::runtime_error("OpenCL "+std::to_string(e));}
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
static double event(cl_event e){cl_ulong a,b;ck(clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_START,sizeof(a),&a,0));ck(clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_END,sizeof(b),&b,0));return (b-a)/1e6;}
int main()try{cl_uint np;ck(clGetPlatformIDs(0,0,&np));std::vector<cl_platform_id>ps(np);ck(clGetPlatformIDs(np,ps.data(),0));cl_device_id d=0;for(auto p:ps){cl_uint n=0;if(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,0,0,&n))continue;std::vector<cl_device_id>ds(n);ck(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,n,ds.data(),0));for(auto x:ds){char name[256];ck(clGetDeviceInfo(x,CL_DEVICE_NAME,256,name,0));if(std::string(name).find("NVIDIA")!=std::string::npos)d=x;}}if(!d)return 2;
 cl_int e;auto c=clCreateContext(0,1,&d,0,0,&e);ck(e);auto q=clCreateCommandQueue(c,d,CL_QUEUE_PROFILING_ENABLE,&e);ck(e);
 const char*src="__kernel void nop(){}";auto p=clCreateProgramWithSource(c,1,&src,0,&e);ck(e);ck(clBuildProgram(p,1,&d,"-cl-std=CL1.2",0,0));auto k=clCreateKernel(p,"nop",&e);ck(e);
 std::cout<<"kind,bytes,mode,iteration,event_ms,host_ms,enqueue_ms,wait_ms,alloc_ms\n";
 for(int i=0;i<550;++i){cl_event ev;size_t g=1;auto t=Clock::now();ck(clEnqueueNDRangeKernel(q,k,1,0,&g,&g,0,0,&ev));double en=ms(t);t=Clock::now();ck(clWaitForEvents(1,&ev));double wait=ms(t);if(i>=50)std::cout<<"nop,0,reuse,"<<i-50<<','<<event(ev)<<','<<en+wait<<','<<en<<','<<wait<<",0\n";clReleaseEvent(ev);
 t=Clock::now();ck(clFinish(q));if(i>=50)std::cout<<"idle_finish,0,reuse,"<<i-50<<",0,"<<ms(t)<<",0,0,0\n";}
 const size_t row=689*128;
 for(auto z:std::vector<size_t>{row,row*8,row*16,row*32,row*64,row*608,row*608*4,816*608*2})for(bool allocate:{false,true}){
 std::vector<unsigned char>host(z,93),out(z);cl_mem buf=0;if(!allocate){buf=clCreateBuffer(c,CL_MEM_READ_WRITE,z,0,&e);ck(e);}
 for(int i=0;i<110;++i){auto t=Clock::now();cl_mem b=buf;if(allocate){b=clCreateBuffer(c,CL_MEM_READ_WRITE,z,0,&e);ck(e);}double alloc=ms(t);
 for(bool read:{false,true}){cl_event ev;t=Clock::now();if(read)ck(clEnqueueReadBuffer(q,b,CL_FALSE,0,z,out.data(),0,0,&ev));else ck(clEnqueueWriteBuffer(q,b,CL_FALSE,0,z,host.data(),0,0,&ev));double en=ms(t);t=Clock::now();ck(clWaitForEvents(1,&ev));double wait=ms(t);if(i>=10)std::cout<<(read?"D2H":"H2D")<<','<<z<<','<<(allocate?"allocate_each":"reuse")<<','<<i-10<<','<<event(ev)<<','<<en+wait<<','<<en<<','<<wait<<','<<alloc<<'\n';clReleaseEvent(ev);}
 if(out!=host)throw std::runtime_error("transfer correctness mismatch");if(allocate)clReleaseMemObject(b);
 }if(buf)clReleaseMemObject(buf);}
 clReleaseKernel(k);clReleaseProgram(p);clReleaseCommandQueue(q);clReleaseContext(c);return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
