#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>
using Clock=std::chrono::steady_clock;
static void ck(cl_int e,const char*s){if(e)throw std::runtime_error(std::string(s)+":"+std::to_string(e));}
static double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
int main()try{
 cl_uint np=0;ck(clGetPlatformIDs(0,nullptr,&np),"platforms");std::vector<cl_platform_id>ps(np);ck(clGetPlatformIDs(np,ps.data(),nullptr),"platforms");cl_device_id d=nullptr;for(auto p:ps)if(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,1,&d,nullptr)==0)break;if(!d)throw std::runtime_error("no GPU");cl_int e;auto c=clCreateContext(nullptr,1,&d,nullptr,nullptr,&e);ck(e,"context");auto q=clCreateCommandQueue(c,d,CL_QUEUE_PROFILING_ENABLE,&e);ck(e,"queue");cl_uint alignment;ck(clGetDeviceInfo(d,CL_DEVICE_MEM_BASE_ADDR_ALIGN,sizeof(alignment),&alignment,nullptr),"alignment");printf("# device_base_align_bits=%u; pointers page-aligned, lifetime extends through buffer release; synchronized map/unmap and blocking read/write; no physical zero-copy claim\n",alignment);
 printf("size,mode,iteration,allocate_ms,write_host_ms,read_host_ms,map_write_host_ms,map_read_host_ms,errors\n");
 for(size_t n:{size_t(992256),size_t(1984512),size_t(689*128*2),size_t(64*689*128*2)})for(int mode=0;mode<3;++mode){void*host=nullptr;ck(posix_memalign(&host,4096,n),"host alloc");std::vector<unsigned char>src(n),dst(n);for(size_t i=0;i<n;++i)src[i]=(i*17+13)&255;memcpy(host,src.data(),n);auto t=Clock::now();cl_mem_flags flags=CL_MEM_READ_WRITE|(mode==1?CL_MEM_ALLOC_HOST_PTR:mode==2?CL_MEM_USE_HOST_PTR:0);auto b=clCreateBuffer(c,flags,n,mode==2?host:nullptr,&e);ck(e,"buffer");double alloc=ms(t);
 for(int it=0;it<15;++it){t=Clock::now();ck(clEnqueueWriteBuffer(q,b,CL_TRUE,0,n,src.data(),0,nullptr,nullptr),"write");double w=ms(t);t=Clock::now();ck(clEnqueueReadBuffer(q,b,CL_TRUE,0,n,dst.data(),0,nullptr,nullptr),"read");double r=ms(t);size_t bad=src!=dst;
 t=Clock::now();auto ptr=clEnqueueMapBuffer(q,b,CL_TRUE,CL_MAP_WRITE,0,n,0,nullptr,nullptr,&e);ck(e,"map write");memcpy(ptr,src.data(),n);ck(clEnqueueUnmapMemObject(q,b,ptr,0,nullptr,nullptr),"unmap write");ck(clFinish(q),"finish write");double mw=ms(t);
 t=Clock::now();ptr=clEnqueueMapBuffer(q,b,CL_TRUE,CL_MAP_READ,0,n,0,nullptr,nullptr,&e);ck(e,"map read");bad+=memcmp(ptr,src.data(),n)!=0;memcpy(dst.data(),ptr,n);ck(clEnqueueUnmapMemObject(q,b,ptr,0,nullptr,nullptr),"unmap read");ck(clFinish(q),"finish read");double mr=ms(t);printf("%zu,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%zu\n",n,mode,it,alloc,w,r,mw,mr,bad);if(bad)throw std::runtime_error("transfer mismatch");}
 clReleaseMemObject(b);free(host);}
 clReleaseCommandQueue(q);clReleaseContext(c);return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}
