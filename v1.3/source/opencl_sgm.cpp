#include "opencl_sgm.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
namespace ace_unav::sensor {
namespace {
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
void check(cl_int e,const char*name){if(e)throw std::runtime_error(std::string("OpenCL SGM ")+name+": "+std::to_string(e));}
template<class T>void arg(cl_kernel k,int n,T v){check(clSetKernelArg(k,n,sizeof(v),&v),"arg");}
std::string name(cl_device_id d){size_t n;check(clGetDeviceInfo(d,CL_DEVICE_NAME,0,nullptr,&n),"name");std::string s(n,'\0');check(clGetDeviceInfo(d,CL_DEVICE_NAME,n,s.data(),nullptr),"name");return s;}
}
OpenClSgm::OpenClSgm(){
 cl_uint n;check(clGetPlatformIDs(0,nullptr,&n),"platform count");std::vector<cl_platform_id> ps(n);check(clGetPlatformIDs(n,ps.data(),nullptr),"platforms");const char* want=getenv("SGBM_CL_DEVICE");
 for(auto p:ps){cl_uint m=0;if(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,0,nullptr,&m))continue;std::vector<cl_device_id>ds(m);check(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,m,ds.data(),nullptr),"devices");for(auto d:ds)if((!want&&!device_)||(want&&name(d).find(want)!=std::string::npos))device_=d;}
 if(!device_)throw std::runtime_error("OpenCL GPU selection failed (SGM; no fallback)");cl_int e;ctx_=clCreateContext(nullptr,1,&device_,nullptr,nullptr,&e);check(e,"context");queue_=clCreateCommandQueue(ctx_,device_,CL_QUEUE_PROFILING_ENABLE,&e);check(e,"queue");
 std::string src;for(auto file:{SGBM_CL_SOURCE,SGBM_SGM_SOURCE}){std::ifstream f(file);if(!f)throw std::runtime_error("OpenCL source missing");src+=std::string(std::istreambuf_iterator<char>(f),{});src+='\n';}const char*s=src.c_str();program_=clCreateProgramWithSource(ctx_,1,&s,nullptr,&e);check(e,"program");e=clBuildProgram(program_,1,&device_,"-cl-std=CL1.2",nullptr,nullptr);
 if(e){size_t z;clGetProgramBuildInfo(program_,device_,CL_PROGRAM_BUILD_LOG,0,nullptr,&z);std::string log(z,'\0');clGetProgramBuildInfo(program_,device_,CL_PROGRAM_BUILD_LOG,z,log.data(),nullptr);throw std::runtime_error("OpenCL SGM build: "+log);}
 for(auto pair:{std::make_pair(&bt_,"bt"),{&bh_,"box_h"},{&bv_,"box_v"},{&path16_,"path16"},{&path32_,"path32"},{&wta16_,"wta16"},{&wta32_,"wta32"}}){*pair.first=clCreateKernel(program_,pair.second,&e);check(e,"kernel");}
 std::cerr<<"OpenCL SGM selected="<<name(device_)<<" OpenCL C1.2, explicit no fallback\n";
}
void OpenClSgm::clear(){for(auto p:{&a_,&b_,&raw_,&horizontal_,&cost_,&sum_,&rolling_,&out_,&dbgL_,&dbgMin_,&dbgWta_})if(*p){clReleaseMemObject(*p);*p=nullptr;}bytes_=0;}
OpenClSgm::~OpenClSgm(){if(queue_)clFinish(queue_);for(auto e:events_)clReleaseEvent(e.first);clear();for(auto k:{bt_,bh_,bv_,path16_,path32_,wta16_,wta32_})if(k)clReleaseKernel(k);if(program_)clReleaseProgram(program_);if(queue_)clReleaseCommandQueue(queue_);if(ctx_)clReleaseContext(ctx_);}
void OpenClSgm::buffer(cl_mem& b,size_t n){cl_int e;b=clCreateBuffer(ctx_,CL_MEM_READ_WRITE,n,nullptr,&e);check(e,"buffer allocation");bytes_+=n;}
void OpenClSgm::launch(cl_kernel k,size_t count,size_t wg,int kind){size_t global=(count+wg-1)/wg*wg;cl_event event;auto t=Clock::now();cl_event pred=events_.empty()?nullptr:events_.back().first;check(clEnqueueNDRangeKernel(queue_,k,1,nullptr,&global,&wg,pred?1:0,pred?&pred:nullptr,&event),"launch");metrics_.enqueue_ms+=elapsed(t);events_.push_back({event,kind});++metrics_.launches;}
void OpenClSgm::read(cl_mem b,void* dst,size_t n,bool measured){cl_event ev;auto t=Clock::now();cl_event pred=events_.empty()?nullptr:events_.back().first;check(clEnqueueReadBuffer(queue_,b,CL_FALSE,0,n,dst,pred?1:0,pred?&pred:nullptr,&ev),"read");metrics_.enqueue_ms+=elapsed(t);events_.push_back({ev,measured?3:9});if(measured){metrics_.d2h_bytes+=n;++metrics_.reads;}}
void OpenClSgm::wait(){auto t=Clock::now();if(!events_.empty())check(clWaitForEvents(1,&events_.back().first),"wait");metrics_.wait_ms+=elapsed(t);++metrics_.waits;}
void OpenClSgm::profile(){for(auto ev:events_){cl_ulong a,b;check(clGetEventProfilingInfo(ev.first,CL_PROFILING_COMMAND_START,sizeof(a),&a,nullptr),"profile start");check(clGetEventProfilingInfo(ev.first,CL_PROFILING_COMMAND_END,sizeof(b),&b,nullptr),"profile end");double t=(b-a)*1e-6;switch(ev.second){case 0:metrics_.h2d_ms+=t;break;case 1:metrics_.bt_ms+=t;break;case 2:metrics_.block_ms+=t;break;case 10:metrics_.box_h_ms+=t;metrics_.block_ms+=t;break;case 11:metrics_.box_v_ms+=t;metrics_.block_ms+=t;break;case 3:metrics_.d2h_ms+=t;break;case 4:metrics_.path0_ms+=t;break;case 5:metrics_.path1_ms+=t;break;case 6:metrics_.path2_ms+=t;break;case 7:metrics_.wta_ms+=t;break;}clReleaseEvent(ev.first);}events_.clear();}
ClMetrics OpenClSgm::run(const uint8_t*a,const uint8_t*b,int W,int H,const CustomSgbmConfig& c,bool narrow,cv::Mat&disp,SgmDebug*debug,SgmDiagnostics*diag){
 const int D=c.disparities,K=c.block_size,r=K/2,x0=std::max(0,c.minimum_disparity+D-1),N=std::min(W,W+c.minimum_disparity)-x0,rows=H+2*r;
 const size_t count=size_t(H)*N*D,halo=size_t(rows)*N*D,pixels=size_t(W)*H,sz=narrow?2:4;
 bool full=c.kernel==SgmKernel::OpenClSgmWta,debugging=debug||diag;
 int wg=c.cl_sgm_wg,tile=c.cl_sgm_tile;
 if(wg<1||wg>256||(wg&(wg-1))||tile<0||c.cl_work_group<1||c.cl_layout<1||c.cl_wta_layout<0||c.cl_wta_layout>1)throw std::invalid_argument("invalid OpenCL SGM WG/tile/layout");
 std::string key=std::to_string(W)+","+std::to_string(H)+","+std::to_string(N)+","+std::to_string(D)+","+std::to_string(K)+","+std::to_string(sz)+","+std::to_string(debugging)+","+std::to_string(debug!=nullptr);
 if(key_!=key){clear();buffer(a_,6*pixels);buffer(b_,6*pixels);buffer(raw_,halo);buffer(horizontal_,2*halo);buffer(cost_,count*sz);buffer(sum_,count*sz);buffer(rolling_,size_t(std::max(H,N))*D*sz);buffer(out_,2*pixels);buffer(dbgWta_,debugging?2*pixels:2);buffer(dbgL_,debug?3*count*sz:sz);buffer(dbgMin_,debug?3*size_t(H)*N*4:4);key_=key;std::cerr<<"SGM allocation bytes="<<bytes_<<" narrow="<<narrow<<" debug="<<debugging<<"\n";}
 metrics_={};metrics_.device_bytes=bytes_;
 for(auto p:{std::make_pair(a_,a),std::make_pair(b_,b)}){cl_event ev;auto t=Clock::now();check(clEnqueueWriteBuffer(queue_,p.first,CL_FALSE,0,6*pixels,p.second,0,nullptr,&ev),"features upload");metrics_.enqueue_ms+=elapsed(t);metrics_.h2d_bytes+=6*pixels;++metrics_.writes;events_.push_back({ev,0});}
 arg(bt_,0,a_);arg(bt_,1,b_);arg(bt_,2,raw_);arg(bt_,3,W);arg(bt_,4,H);arg(bt_,5,N);arg(bt_,6,D);arg(bt_,7,x0);arg(bt_,8,c.minimum_disparity);arg(bt_,9,0);arg(bt_,10,rows);arg(bt_,11,r);arg(bt_,12,c.cl_layout);
 launch(bt_,size_t(rows)*N*((D+c.cl_layout-1)/c.cl_layout),c.cl_work_group,1);
 arg(bh_,0,raw_);arg(bh_,1,horizontal_);arg(bh_,2,N);arg(bh_,3,D);arg(bh_,4,rows);arg(bh_,5,r);launch(bh_,halo,c.cl_work_group,10);
 arg(bv_,0,horizontal_);arg(bv_,1,cost_);arg(bv_,2,N);arg(bv_,3,D);arg(bv_,4,H);arg(bv_,5,r);arg(bv_,6,int(narrow));launch(bv_,count,c.cl_work_group,11);
 // Narrow case box_v writes ushort bits, proven <=32767 by original CPU guard.
 // These bits are read as signed short by path16: exact CPU int32->int16 conversion.
 cl_kernel path=narrow?path16_:path32_;
 arg(path,0,cost_);arg(path,1,sum_);arg(path,2,rolling_);arg(path,3,dbgL_);arg(path,4,dbgMin_);arg(path,5,N);arg(path,6,H);arg(path,7,D);arg(path,11,c.p1);arg(path,12,c.p2);arg(path,13,int(debug!=nullptr));
 for(int dir=0;dir<3;++dir){int length=dir==2?H:N,lines=dir==2?N:H,step=tile?tile:length;arg(path,8,dir);for(int start=0;start<length;start+=step){arg(path,9,start);arg(path,10,std::min(length,start+step));launch(path,size_t(lines)*wg,wg,4+dir);}}
 if(full){cl_kernel wta=narrow?wta16_:wta32_;arg(wta,0,sum_);arg(wta,1,out_);arg(wta,2,dbgWta_);arg(wta,3,W);arg(wta,4,H);arg(wta,5,N);arg(wta,6,D);arg(wta,7,x0);arg(wta,8,c.minimum_disparity);arg(wta,9,c.uniqueness);arg(wta,10,c.cl_wta_layout);arg(wta,11,int(diag!=nullptr));launch(wta,pixels*(c.cl_wta_layout?wg:1),c.cl_wta_layout?wg:c.cl_work_group,7);read(out_,disp.data,2*pixels);}
 else {if(narrow){host16_.resize(count);read(sum_,host16_.data(),count*2);}else{host32_.resize(count);read(sum_,host32_.data(),count*4);}}
 wait();profile();
 // Debug-only downloads, never called in benchmark's formal performance path.
 if(debug){auto decode=[&](cl_mem b,std::vector<int32_t>&dst,size_t n){dst.resize(n);if(narrow){std::vector<int16_t>tmp(n);read(b,tmp.data(),n*2,false);wait();std::copy(tmp.begin(),tmp.end(),dst.begin());}else{read(b,dst.data(),n*4,false);wait();}};decode(cost_,debug->cost,count);decode(sum_,debug->sum,count);std::vector<int32_t>paths;decode(dbgL_,paths,3*count);debug->directions.resize(3);for(int dir=0;dir<3;++dir)debug->directions[dir].assign(paths.begin()+dir*count,paths.begin()+(dir+1)*count);debug->minima.resize(3*size_t(H)*N);read(dbgMin_,debug->minima.data(),debug->minima.size()*4,false);wait();profile();}
 if(diag&&full){diag->wta.create(H,W,CV_16S);read(dbgWta_,diag->wta.data,2*pixels,false);wait();profile();}
 return metrics_;
}
cv::Mat OpenClSgm::debug_wta(const std::vector<int32_t>& scores,int D,int mind,int uniqueness,bool narrow,int layout,cv::Mat& best){
 clear();key_.clear();metrics_={};size_t pixels=scores.size()/D;
 buffer(sum_,scores.size()*(narrow?2:4));buffer(out_,pixels*2);buffer(dbgWta_,pixels*2);
 if(narrow){std::vector<int16_t> v(scores.begin(),scores.end());check(clEnqueueWriteBuffer(queue_,sum_,CL_TRUE,0,v.size()*2,v.data(),0,nullptr,nullptr),"test upload");}
 else check(clEnqueueWriteBuffer(queue_,sum_,CL_TRUE,0,scores.size()*4,scores.data(),0,nullptr,nullptr),"test upload");
 auto k=narrow?wta16_:wta32_;arg(k,0,sum_);arg(k,1,out_);arg(k,2,dbgWta_);arg(k,3,int(pixels));arg(k,4,1);arg(k,5,int(pixels));arg(k,6,D);arg(k,7,0);arg(k,8,mind);arg(k,9,uniqueness);arg(k,10,layout);arg(k,11,1);
 launch(k,pixels*(layout?64:1),64,7);cv::Mat out(1,pixels,CV_16S);best.create(1,pixels,CV_16S);read(out_,out.data,pixels*2,false);read(dbgWta_,best.data,pixels*2,false);wait();profile();return out;
}

}
