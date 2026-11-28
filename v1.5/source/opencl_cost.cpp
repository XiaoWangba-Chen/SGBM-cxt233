#include "opencl_cost.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <iostream>
namespace ace_unav::sensor {
namespace {using Clock=std::chrono::steady_clock;
double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
void check(cl_int e,const char*s){if(e)throw std::runtime_error(std::string("OpenCL ")+s+": "+std::to_string(e));}
template<class T> void arg(cl_kernel k,int n,const T&v){check(clSetKernelArg(k,n,sizeof(v),&v),"argument");}
std::string info(cl_device_id d,cl_device_info p){size_t n;check(clGetDeviceInfo(d,p,0,nullptr,&n),"info");std::string s(n,'\0');check(clGetDeviceInfo(d,p,n,s.data(),nullptr),"info");if(n)s.pop_back();return s;}
}
OpenClCost::OpenClCost(){
 cl_uint n;check(clGetPlatformIDs(0,nullptr,&n),"platform count");std::vector<cl_platform_id>ps(n);check(clGetPlatformIDs(n,ps.data(),nullptr),"platforms");
 const char*want=std::getenv("SGBM_CL_DEVICE");
 for(auto p:ps){cl_uint m=0;if(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,0,nullptr,&m))continue;std::vector<cl_device_id>ds(m);check(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,m,ds.data(),nullptr),"devices");for(auto d:ds){auto name=info(d,CL_DEVICE_NAME);if((want&&name.find(want)!=std::string::npos)||(!want&&!device_)){device_=d;device_name=name;}}}
 if(!device_)throw std::runtime_error("OpenCL GPU selection failed");cl_int e;
 context_=clCreateContext(nullptr,1,&device_,nullptr,nullptr,&e);check(e,"context");
 queue_=clCreateCommandQueue(context_,device_,CL_QUEUE_PROFILING_ENABLE,&e);check(e,"queue");
 std::ifstream f(SGBM_CL_SOURCE);std::string src((std::istreambuf_iterator<char>(f)),{});if(src.empty())throw std::runtime_error("OpenCL kernel source missing");const char*s=src.c_str();
 program_=clCreateProgramWithSource(context_,1,&s,nullptr,&e);check(e,"program");e=clBuildProgram(program_,1,&device_,"-cl-std=CL1.2",nullptr,nullptr);
 if(e){size_t z;clGetProgramBuildInfo(program_,device_,CL_PROGRAM_BUILD_LOG,0,nullptr,&z);std::string log(z,'\0');clGetProgramBuildInfo(program_,device_,CL_PROGRAM_BUILD_LOG,z,log.data(),nullptr);throw std::runtime_error("OpenCL build: "+log);}
 bt_=clCreateKernel(program_,"bt",&e);check(e,"bt kernel");btVec4_=clCreateKernel(program_,"bt_vec4",&e);check(e,"bt_vec4 kernel");horizontal_=clCreateKernel(program_,"box_h",&e);check(e,"horizontal kernel");horizontalVec4_=clCreateKernel(program_,"box_h_vec4",&e);check(e,"box_h_vec4 kernel");vertical_=clCreateKernel(program_,"box_v",&e);check(e,"vertical kernel");
 std::cerr<<"OpenCL selected="<<device_name<<" CL1.2 explicit backend\n";
}
void OpenClCost::clear_buffers(){for(auto&s:slots_){if(s.ready){clReleaseEvent(s.ready);s.ready=nullptr;}for(auto*p:{&s.raw,&s.horizontal,&s.output})if(*p){clReleaseMemObject(*p);*p=nullptr;}}for(auto*p:{&source_,&target_})if(*p){clReleaseMemObject(*p);*p=nullptr;}device_bytes_=0;}
OpenClCost::~OpenClCost(){if(queue_)clFinish(queue_);for(auto e:events_)clReleaseEvent(e.handle);clear_buffers();if(bt_)clReleaseKernel(bt_);if(btVec4_)clReleaseKernel(btVec4_);if(horizontal_)clReleaseKernel(horizontal_);if(horizontalVec4_)clReleaseKernel(horizontalVec4_);if(vertical_)clReleaseKernel(vertical_);if(program_)clReleaseProgram(program_);if(queue_)clReleaseCommandQueue(queue_);if(context_)clReleaseContext(context_);}
void OpenClCost::allocate(int w,int h,int mind,int d,int k,bool block,int tile,bool compact){
 if(w_==w&&h_==h&&min_==mind&&d_==d&&k_==k&&block_==block&&tile_==tile&&compact_==compact)return;
 clear_buffers();w_=w;h_=h;d_=d;k_=k;min_=mind;block_=block;compact_=compact;tile_=tile;x0_=std::max(0,mind+d-1);n_=std::min(w,w+mind)-x0_;if(n_<=0)throw std::runtime_error("OpenCL invalid valid interval");
 auto alloc=[&](cl_mem&m,size_t z){cl_int e;m=clCreateBuffer(context_,CL_MEM_READ_WRITE,z,nullptr,&e);check(e,"buffer");device_bytes_+=z;};
 alloc(source_,6ull*w*h);alloc(target_,6ull*w*h);
 for(auto&s:slots_){size_t count=size_t(tile)*n_*d_,halo=size_t(tile+(block?2*(k/2):0))*n_*d_;alloc(s.raw,halo);if(block){alloc(s.horizontal,halo*2);alloc(s.output,count*(compact?2:4));s.block.resize(count);if(compact)s.compact.resize(count);}else s.bt.resize(count);}
}
void OpenClCost::launch(cl_kernel kernel,size_t count,int kind){size_t l=wg_,g=(count+l-1)/l*l;cl_event ev;auto t=Clock::now();check(clEnqueueNDRangeKernel(queue_,kernel,1,nullptr,&g,&l,0,nullptr,&ev),"launch");metrics_.enqueue_ms+=ms(t);events_.push_back({ev,kind});++metrics_.launches;}
void OpenClCost::enqueue(int index,int y,bool read){
 auto&s=slots_[index];if(s.ready){clReleaseEvent(s.ready);s.ready=nullptr;}s.y=y;s.rows=std::min(tile_,h_-y);int radius=block_?k_/2:0,rawrows=s.rows+2*radius;
 const bool ai1bt=std::getenv("AI1_BT_VEC4")&&d_%4==0;
 if(ai1bt){arg(btVec4_,0,source_);arg(btVec4_,1,target_);arg(btVec4_,2,s.raw);arg(btVec4_,3,w_);arg(btVec4_,4,h_);arg(btVec4_,5,n_);arg(btVec4_,6,d_);arg(btVec4_,7,x0_);arg(btVec4_,8,min_);arg(btVec4_,9,y);arg(btVec4_,10,rawrows);arg(btVec4_,11,radius);arg(btVec4_,12,0);launch(btVec4_,size_t(rawrows)*n_*(d_/4),1);}
 else {arg(bt_,0,source_);arg(bt_,1,target_);arg(bt_,2,s.raw);arg(bt_,3,w_);arg(bt_,4,h_);arg(bt_,5,n_);arg(bt_,6,d_);arg(bt_,7,x0_);arg(bt_,8,min_);arg(bt_,9,y);arg(bt_,10,rawrows);arg(bt_,11,radius);arg(bt_,12,layout_);
 const int reverse=0;arg(bt_,13,reverse);launch(bt_,size_t(rawrows)*n_*((d_+layout_-1)/layout_),1);}
 if(block_){const bool ai1block=std::getenv("AI1_BLOCK_VEC4")&&d_%4==0;
 if(ai1block){arg(horizontalVec4_,0,s.raw);arg(horizontalVec4_,1,s.horizontal);arg(horizontalVec4_,2,n_);arg(horizontalVec4_,3,d_);arg(horizontalVec4_,4,rawrows);arg(horizontalVec4_,5,radius);launch(horizontalVec4_,size_t(rawrows)*n_*(d_/4),10);}
 else {arg(horizontal_,0,s.raw);arg(horizontal_,1,s.horizontal);arg(horizontal_,2,n_);arg(horizontal_,3,d_);arg(horizontal_,4,rawrows);arg(horizontal_,5,radius);launch(horizontal_,size_t(rawrows)*n_*d_,10);}
 arg(vertical_,0,s.horizontal);arg(vertical_,1,s.output);arg(vertical_,2,n_);arg(vertical_,3,d_);arg(vertical_,4,s.rows);arg(vertical_,5,radius);arg(vertical_,6,int(compact_));launch(vertical_,size_t(s.rows)*n_*d_,11);}
 if(read){cl_event ev;size_t z=size_t(s.rows)*n_*d_*(block_?(compact_?2:4):1);auto t=Clock::now();check(clEnqueueReadBuffer(queue_,block_?s.output:s.raw,CL_FALSE,0,z,block_?(compact_?static_cast<void*>(s.compact.data()):static_cast<void*>(s.block.data())):static_cast<void*>(s.bt.data()),0,nullptr,&ev),"read");metrics_.enqueue_ms+=ms(t);events_.push_back({ev,3});s.ready=ev;clRetainEvent(ev);metrics_.d2h_bytes+=z;++metrics_.reads;}
}
void OpenClCost::begin(const uint8_t*a,const uint8_t*b,int w,int h,int mind,int d,int k,bool block,int tile,int layout,int wg,bool prefetch,bool readout,bool compact){
 if(!events_.empty())finish();if(tile<1||layout<1||wg<1)throw std::runtime_error("invalid OpenCL launch config");allocate(w,h,mind,d,k,block,std::min(tile,h),compact);layout_=layout;wg_=wg;prefetch_=prefetch;metrics_={};metrics_.device_bytes=device_bytes_;
 for(auto&s:slots_)s.y=-1;
 for(auto pair:{std::make_pair(source_,a),std::make_pair(target_,b)}){cl_event ev;size_t z=6ull*w*h;auto t=Clock::now();check(clEnqueueWriteBuffer(queue_,pair.first,CL_FALSE,0,z,pair.second,0,nullptr,&ev),"write features");metrics_.enqueue_ms+=ms(t);events_.push_back({ev,0});metrics_.h2d_bytes+=z;++metrics_.writes;}
 if(!readout){for(int y=0;y<h_;y+=tile_)enqueue((y/tile_)%2,y,false);next_=h_;}
 else {enqueue(0,0);next_=tile_;if(prefetch_&&next_<h_){enqueue(1,next_);next_+=tile_;}}check(clFlush(queue_),"flush");
}
OpenClCost::Slot& OpenClCost::row_slot(int y){int index=(y/tile_)%2;auto&s=slots_[index];int begin=y/tile_*tile_;if(s.y!=begin){enqueue(index,begin);next_=std::max(next_,begin+tile_);check(clFlush(queue_),"flush tile");}
 if(y==begin || y==0){auto t=Clock::now();check(clWaitForEvents(1,&s.ready),"wait tile");metrics_.wait_ms+=ms(t);++metrics_.waits;
 // Prefetch into the other slot only after its preceding CPU tile is fully consumed.
 if(prefetch_&&begin>0&&next_<h_){enqueue(1-index,next_);next_+=tile_;check(clFlush(queue_),"prefetch");}}
 return s;
}
const uint8_t* OpenClCost::bt_row(int y){auto&s=row_slot(y);return s.bt.data()+size_t(y-s.y)*n_*d_;}
const int32_t* OpenClCost::block_row(int y){auto&s=row_slot(y);size_t offset=size_t(y-s.y)*n_*d_;if(compact_)std::copy(s.compact.data()+offset,s.compact.data()+offset+size_t(n_)*d_,s.block.data()+offset);return s.block.data()+offset;}
ClMetrics OpenClCost::finish(){if(!events_.empty()){check(clWaitForEvents(1,&events_.back().handle),"finish events");for(auto ev:events_){cl_ulong a,b;check(clGetEventProfilingInfo(ev.handle,CL_PROFILING_COMMAND_START,sizeof(a),&a,nullptr),"event start");check(clGetEventProfilingInfo(ev.handle,CL_PROFILING_COMMAND_END,sizeof(b),&b,nullptr),"event end");double t=(b-a)/1e6;if(ev.kind==0)metrics_.h2d_ms+=t;else if(ev.kind==1)metrics_.bt_ms+=t;else if(ev.kind==2)metrics_.block_ms+=t;else if(ev.kind==10){metrics_.block_ms+=t;metrics_.box_h_ms+=t;}else if(ev.kind==11){metrics_.block_ms+=t;metrics_.box_v_ms+=t;}else metrics_.d2h_ms+=t;clReleaseEvent(ev.handle);}events_.clear();}return metrics_;}
ClMetrics OpenClCost::resident_trial(int repeats,bool download){finish();metrics_={};for(int i=0;i<repeats;++i)for(int y=0;y<h_;y+=tile_)enqueue((y/tile_)%2,y,download);return finish();}
}
