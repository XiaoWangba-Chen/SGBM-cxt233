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
using Clock=std::chrono::steady_clock;
static void ck(cl_int e,const char*w){if(e!=CL_SUCCESS){std::cerr<<w<<":"<<e<<"\n";std::exit(2);}}
static std::string di(cl_device_id d,cl_device_info k){size_t n=0;clGetDeviceInfo(d,k,0,nullptr,&n);std::string s(n,'\0');clGetDeviceInfo(d,k,n,s.data(),nullptr);if(!s.empty()&&s.back()=='\0')s.pop_back();return s;}
static double evms(cl_event e){cl_ulong a,b;ck(clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_START,sizeof(a),&a,nullptr),"profile");ck(clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_END,sizeof(b),&b,nullptr),"profile");return (b-a)/1e6;}
static double pct(std::vector<double>v,double p){std::sort(v.begin(),v.end());return v[std::min(v.size()-1,size_t(p*(v.size()-1)))];}
int main(){cl_uint np=0;ck(clGetPlatformIDs(0,nullptr,&np),"platforms");std::vector<cl_platform_id>ps(np);ck(clGetPlatformIDs(np,ps.data(),nullptr),"platform list");cl_device_id d=nullptr;for(auto p:ps){cl_uint n=0;if(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,0,nullptr,&n))continue;std::vector<cl_device_id>x(n);clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,n,x.data(),nullptr);for(auto z:x)if(di(z,CL_DEVICE_VENDOR).find("NVIDIA")!=std::string::npos)d=z;}if(!d)return 3;
 cl_int er;cl_context c=clCreateContext(nullptr,1,&d,nullptr,nullptr,&er);ck(er,"context");cl_command_queue q=clCreateCommandQueue(c,d,CL_QUEUE_PROFILING_ENABLE,&er);ck(er,"queue");
 const char*src="__kernel void nop(__global uint*x){size_t i=get_global_id(0);if(i==0)x[0]=x[0];}";cl_program pr=clCreateProgramWithSource(c,1,&src,nullptr,&er);ck(er,"program");ck(clBuildProgram(pr,1,&d,"-cl-std=CL1.2",nullptr,nullptr),"build");cl_kernel k=clCreateKernel(pr,"nop",&er);ck(er,"kernel");
 std::cout<<"bytes,direction,mode,event_mean_ms,event_median_ms,event_p95_ms,host_mean_ms,host_median_ms,host_p95_ms,alloc_mean_ms\n";
 const size_t sizes[]={816ull*608*2,816ull*608*128,816ull*608*128*2,816ull*608*2};const char*names[]={"stereo_pair_gray8","cost_volume_u8","cost_volume_u16","disparity_i16"};
 for(size_t si=0;si<5;si++)for(const char*dir:{"H2D","D2H"})for(const char*mode:{"reuse","allocate_each"}){size_t n=sizes[si];std::vector<uint8_t>host(n,17),out(n);cl_mem b= mode==std::string("reuse")?clCreateBuffer(c,CL_MEM_READ_WRITE,n,nullptr,&er):nullptr;if(b)ck(er,"alloc");std::vector<double>events,hosts,allocs;
 for(int i=0;i<8;i++){cl_event e;auto t0=Clock::now();cl_mem m=b;if(!m)m=clCreateBuffer(c,CL_MEM_READ_WRITE,n,nullptr,&er);if(!b)ck(er,"alloc each");auto t1=Clock::now();allocs.push_back(std::chrono::duration<double,std::milli>(t1-t0).count());t0=Clock::now();if(std::string(dir)=="H2D")ck(clEnqueueWriteBuffer(q,m,CL_FALSE,0,n,host.data(),0,nullptr,&e),"write");else ck(clEnqueueReadBuffer(q,m,CL_FALSE,0,n,out.data(),0,nullptr,&e),"read");ck(clWaitForEvents(1,&e),"wait");t1=Clock::now();if(i>=2){events.push_back(evms(e));hosts.push_back(std::chrono::duration<double,std::milli>(t1-t0).count());}clReleaseEvent(e);if(!b)clReleaseMemObject(m);}
 std::cout<<names[si]<<","<<dir<<","<<mode<<","<<std::accumulate(events.begin(),events.end(),0.)/events.size()<<","<<pct(events,.5)<<","<<pct(events,.95)<<","<<std::accumulate(hosts.begin(),hosts.end(),0.)/hosts.size()<<","<<pct(hosts,.5)<<","<<pct(hosts,.95)<<","<<std::accumulate(allocs.begin(),allocs.end(),0.)/allocs.size()<<"\n";if(b)clReleaseMemObject(b);}
 cl_mem tmp=clCreateBuffer(c,CL_MEM_READ_WRITE,4,nullptr,&er);ck(er,"tiny buffer");ck(clSetKernelArg(k,0,sizeof(tmp),&tmp),"arg");for(int i=0;i<20;i++){cl_event e;auto t0=Clock::now();size_t g=1,l=1;ck(clEnqueueNDRangeKernel(q,k,1,nullptr,&g,&l,0,nullptr,&e),"empty enqueue");ck(clWaitForEvents(1,&e),"empty wait");auto t1=Clock::now();if(i>=2)std::cout<<"empty_kernel,dispatch,"<<i<<","<<evms(e)<<","<<std::chrono::duration<double,std::milli>(t1-t0).count()<<"\n";clReleaseEvent(e);}clReleaseMemObject(tmp);clReleaseKernel(k);clReleaseProgram(pr);clReleaseCommandQueue(q);clReleaseContext(c);
}
