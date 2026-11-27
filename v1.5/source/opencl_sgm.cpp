#include "opencl_sgm.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#ifndef SGBM_V14_REUSE_BT_SCRATCH
#define SGBM_V14_REUSE_BT_SCRATCH 0
#endif
#ifndef SGM_V15_REUSE_HORIZONTAL_S
#define SGM_V15_REUSE_HORIZONTAL_S 0
#endif
#ifndef SGM_V15_REUSE_GPU_FEATURES
#define SGM_V15_REUSE_GPU_FEATURES 1
#endif
#ifndef SGM_V15_SHARE_CONTEXT
#define SGM_V15_SHARE_CONTEXT 0
#endif
#ifndef SGM_CL_DEFAULT_MODE
#define SGM_CL_DEFAULT_MODE 0
#endif
#ifndef SGM_CL_DEFAULT_SUB_WG
#define SGM_CL_DEFAULT_SUB_WG 0
#endif
#ifndef SGM_CL_DEFAULT_ROLLING_MIN
#define SGM_CL_DEFAULT_ROLLING_MIN 0
#endif
#ifndef SGM_CL_DEFAULT_BIDIR_H
#define SGM_CL_DEFAULT_BIDIR_H 0
#endif
namespace ace_unav::sensor {
class OpenClRuntime {
public:
 cl_device_id device{};cl_context context{};cl_program program{};
 ~OpenClRuntime(){if(program)clReleaseProgram(program);if(context)clReleaseContext(context);}
};
namespace {
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
void check(cl_int e,const char*name){if(e)throw std::runtime_error(std::string("OpenCL SGM ")+name+": "+std::to_string(e));}
template<class T>void arg(cl_kernel k,int n,T v){check(clSetKernelArg(k,n,sizeof(v),&v),"arg");}
std::string name(cl_device_id d){size_t n;check(clGetDeviceInfo(d,CL_DEVICE_NAME,0,nullptr,&n),"name");std::string s(n,'\0');check(clGetDeviceInfo(d,CL_DEVICE_NAME,n,s.data(),nullptr),"name");if(!s.empty())s.pop_back();return s;}
template<class T>T device_value(cl_device_id d,cl_device_info key,const char*label){T value{};check(clGetDeviceInfo(d,key,sizeof(value),&value,nullptr),label);return value;}
std::string device_string(cl_device_id d,cl_device_info key,const char*label){size_t n=0;check(clGetDeviceInfo(d,key,0,nullptr,&n),label);std::string value(n,'\0');check(clGetDeviceInfo(d,key,n,value.data(),nullptr),label);if(!value.empty())value.pop_back();return value;}
void report_device(cl_device_id d){
 cl_uint dims=device_value<cl_uint>(d,CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS,"work item dimensions");std::vector<size_t>items(dims);check(clGetDeviceInfo(d,CL_DEVICE_MAX_WORK_ITEM_SIZES,items.size()*sizeof(size_t),items.data(),nullptr),"work item sizes");
 cl_bool unified=CL_FALSE;cl_int unifiedStatus=clGetDeviceInfo(d,CL_DEVICE_HOST_UNIFIED_MEMORY,sizeof(unified),&unified,nullptr);
 std::cerr<<"OpenCL device version="<<device_string(d,CL_DEVICE_VERSION,"device version")<<" driver="<<device_string(d,CL_DRIVER_VERSION,"driver version")<<" C="<<device_string(d,CL_DEVICE_OPENCL_C_VERSION,"OpenCL C version")<<"\n";
 std::cerr<<"OpenCL limits compute_units="<<device_value<cl_uint>(d,CL_DEVICE_MAX_COMPUTE_UNITS,"compute units")<<" max_wg="<<device_value<size_t>(d,CL_DEVICE_MAX_WORK_GROUP_SIZE,"max work group")<<" global_mem="<<device_value<cl_ulong>(d,CL_DEVICE_GLOBAL_MEM_SIZE,"global memory")<<" max_alloc="<<device_value<cl_ulong>(d,CL_DEVICE_MAX_MEM_ALLOC_SIZE,"max allocation")<<" local_mem="<<device_value<cl_ulong>(d,CL_DEVICE_LOCAL_MEM_SIZE,"local memory")<<" local_type="<<device_value<cl_device_local_mem_type>(d,CL_DEVICE_LOCAL_MEM_TYPE,"local memory type")<<" unified="<<(unifiedStatus==CL_SUCCESS?(unified?"yes":"no"):"unavailable")<<" max_items=";
 for(size_t i=0;i<items.size();++i)std::cerr<<(i?",":"")<<items[i];std::cerr<<"\n";
}
int env_int(const char* name,int fallback){if(const char* v=std::getenv(name))return std::stoi(v);return fallback;}
void validate_pow2_wg(int wg,const char* label){if(wg<1||wg>256||(wg&(wg-1)))throw std::invalid_argument(std::string("invalid ")+label+": "+std::to_string(wg));}
void report_kernel(cl_device_id d,cl_kernel k,const char*label){size_t wg=0;cl_ulong local=0,privateBytes=0;check(clGetKernelWorkGroupInfo(k,d,CL_KERNEL_WORK_GROUP_SIZE,sizeof(wg),&wg,nullptr),"kernel work group");check(clGetKernelWorkGroupInfo(k,d,CL_KERNEL_LOCAL_MEM_SIZE,sizeof(local),&local,nullptr),"kernel local memory");check(clGetKernelWorkGroupInfo(k,d,CL_KERNEL_PRIVATE_MEM_SIZE,sizeof(privateBytes),&privateBytes,nullptr),"kernel private memory");size_t preferred=0;cl_int e=clGetKernelWorkGroupInfo(k,d,CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE,sizeof(preferred),&preferred,nullptr);std::cerr<<"OpenCL kernel="<<label<<" max_wg="<<wg<<" local_mem="<<local<<" private_mem="<<privateBytes<<" preferred_multiple="<<(e==CL_SUCCESS?std::to_string(preferred):"unavailable")<<"\n";}
std::shared_ptr<OpenClRuntime> make_runtime(cl_device_id device){
#if SGM_V15_SHARE_CONTEXT
 static std::mutex mutex;static std::weak_ptr<OpenClRuntime> weak;std::lock_guard<std::mutex> lock(mutex);if(auto p=weak.lock())if(p->device==device)return p;
#endif
 auto p=std::make_shared<OpenClRuntime>();p->device=device;cl_int e;p->context=clCreateContext(nullptr,1,&device,nullptr,nullptr,&e);check(e,"context");std::string src;for(auto file:{SGBM_CL_SOURCE,SGBM_SGM_SOURCE}){std::ifstream f(file);if(!f)throw std::runtime_error("OpenCL source missing");src+=std::string(std::istreambuf_iterator<char>(f),{});src+='\n';}const char*s=src.c_str();p->program=clCreateProgramWithSource(p->context,1,&s,nullptr,&e);check(e,"program");e=clBuildProgram(p->program,1,&device,"-cl-std=CL1.2",nullptr,nullptr);if(e){size_t z;clGetProgramBuildInfo(p->program,device,CL_PROGRAM_BUILD_LOG,0,nullptr,&z);std::string log(z,'\0');clGetProgramBuildInfo(p->program,device,CL_PROGRAM_BUILD_LOG,z,log.data(),nullptr);throw std::runtime_error("OpenCL SGM build: "+log);}
#if SGM_V15_SHARE_CONTEXT
 weak=p;
#endif
 return p;
}
}
OpenClSgm::OpenClSgm(){
 cl_uint n;check(clGetPlatformIDs(0,nullptr,&n),"platform count");std::vector<cl_platform_id> ps(n);check(clGetPlatformIDs(n,ps.data(),nullptr),"platforms");const char* want=getenv("SGBM_CL_DEVICE");
 for(auto p:ps){cl_uint m=0;if(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,0,nullptr,&m))continue;std::vector<cl_device_id>ds(m);check(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,m,ds.data(),nullptr),"devices");for(auto d:ds)if((!want&&!device_)||(want&&name(d).find(want)!=std::string::npos)){device_=d;if(!want)break;}if(device_)break;}
 if(!device_)throw std::runtime_error("OpenCL GPU selection failed (SGM; no fallback)");runtime_=make_runtime(device_);ctx_=runtime_->context;program_=runtime_->program;cl_int e;queue_=clCreateCommandQueue(ctx_,device_,CL_QUEUE_PROFILING_ENABLE,&e);check(e,"queue");
 for(auto pair:{std::make_pair(&bt_,"bt"),{&bh_,"box_h"},{&bv_,"box_v"},{&path16_,"path16"},{&path32_,"path32"},{&pathRed16_,"path_red16"},{&pathRed32_,"path_red32"},{&pathWiScalar16_,"path_wi_scalar16"},{&pathWiScalar32_,"path_wi_scalar32"},{&pathWiVec16_,"path_wi_vec16"},{&pathWiVec32_,"path_wi_vec32"},{&pathSub4_16_,"path_sub4_16"},{&pathSub8_16_,"path_sub8_16"},{&pathSub16_16_,"path_sub16_16"},{&pathSub32_16_,"path_sub32_16"},{&pathSub4_32_,"path_sub4_32"},{&pathSub8_32_,"path_sub8_32"},{&pathSub16_32_,"path_sub16_32"},{&pathSub32_32_,"path_sub32_32"},{&pathBidirH16_,"path_bidir_h16"},{&pathBidirH32_,"path_bidir_h32"},{&wta16_,"wta16"},{&wta32_,"wta32"},{&wtaTile16_,"wta_tile16"},{&wtaTile32_,"wta_tile32"},{&bhStream_,"box_h_stream"},{&feature_center_,"feature_center"},{&feature_bounds_,"feature_bounds"}}){*pair.first=clCreateKernel(program_,pair.second,&e);check(e,"kernel");}
 std::cerr<<"OpenCL SGM selected="<<name(device_)<<" OpenCL C1.2, explicit no fallback\n";report_device(device_);for(auto pair:{std::pair<cl_kernel,const char*>{bt_,"bt"},{bh_,"box_h"},{bv_,"box_v"},{path16_,"path16"},{path32_,"path32"},{pathRed16_,"path_red16"},{pathRed32_,"path_red32"},{pathWiScalar16_,"path_wi_scalar16"},{pathWiScalar32_,"path_wi_scalar32"},{pathWiVec16_,"path_wi_vec16"},{pathWiVec32_,"path_wi_vec32"},{pathSub4_16_,"path_sub4_16"},{pathSub8_16_,"path_sub8_16"},{pathSub16_16_,"path_sub16_16"},{pathSub32_16_,"path_sub32_16"},{pathSub4_32_,"path_sub4_32"},{pathSub8_32_,"path_sub8_32"},{pathSub16_32_,"path_sub16_32"},{pathSub32_32_,"path_sub32_32"},{pathBidirH16_,"path_bidir_h16"},{pathBidirH32_,"path_bidir_h32"},{wta16_,"wta16"},{wta32_,"wta32"},{wtaTile16_,"wta_tile16"},{wtaTile32_,"wta_tile32"},{bhStream_,"box_h_stream"},{feature_center_,"feature_center"},{feature_bounds_,"feature_bounds"}})report_kernel(device_,pair.first,pair.second);if(std::getenv("SGBM_CONTEXT_TRACE"))std::cerr<<"OpenCL context="<<static_cast<const void*>(ctx_)<<" queue="<<static_cast<const void*>(queue_)<<"\n";
}
void OpenClSgm::clear(){for(auto p:{&a_,&b_,&feature_a_,&feature_b_,&bt_scratch_,&raw_,&horizontal_,&cost_,&sum_,&rolling_,&rolling_min_,&haloRing_,&out_,&dbgL_,&dbgMin_,&dbgWta_})if(*p){clReleaseMemObject(*p);*p=nullptr;}bytes_=0;}
OpenClSgm::~OpenClSgm(){if(queue_)clFinish(queue_);for(auto e:events_)clReleaseEvent(e.first);clear();for(auto k:{bt_,bh_,bv_,path16_,path32_,pathRed16_,pathRed32_,pathWiScalar16_,pathWiScalar32_,pathWiVec16_,pathWiVec32_,pathSub4_16_,pathSub8_16_,pathSub16_16_,pathSub32_16_,pathSub4_32_,pathSub8_32_,pathSub16_32_,pathSub32_32_,pathBidirH16_,pathBidirH32_,wta16_,wta32_,wtaTile16_,wtaTile32_,bhStream_,feature_center_,feature_bounds_})if(k)clReleaseKernel(k);if(queue_)clReleaseCommandQueue(queue_);runtime_.reset();ctx_=nullptr;program_=nullptr;}
void OpenClSgm::buffer(cl_mem& b,size_t n){cl_int e;b=clCreateBuffer(ctx_,CL_MEM_READ_WRITE,n,nullptr,&e);check(e,"buffer allocation");bytes_+=n;}
void OpenClSgm::launch(cl_kernel k,size_t count,size_t wg,int kind){size_t global=(count+wg-1)/wg*wg;cl_event event;auto t=Clock::now();cl_event pred=events_.empty()?nullptr:events_.back().first;check(clEnqueueNDRangeKernel(queue_,k,1,nullptr,&global,&wg,pred?1:0,pred?&pred:nullptr,&event),"launch");metrics_.enqueue_ms+=elapsed(t);events_.push_back({event,kind});++metrics_.launches;}
void OpenClSgm::dispatch_sgm_direction(bool narrow,cl_mem cost_buf,cl_mem sum_buf,cl_mem rolling_buf,int N,int rows_h,int D,int dir,int start,int stop,int p1,int p2,bool debug,bool carry,bool save_rolling,int default_wg){
 const int bidir_h=env_int("SGBM_SGM_BIDIR_H",SGM_CL_DEFAULT_BIDIR_H);
 if(bidir_h&&D==128&&start==0&&stop==N&&(dir==0||dir==1)){
  if(dir==1)return;
  const int wg=env_int("SGBM_SGM_WG_H0",env_int("SGBM_SGM_WG",std::max(16,default_wg)));
  if(wg<16||wg>64||(wg&(wg-1)))throw std::invalid_argument("SGBM_SGM_BIDIR_H requires WG in {16,32,64}");
  cl_kernel k=narrow?pathBidirH16_:pathBidirH32_;
  arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,dbgL_);arg(k,3,dbgMin_);
  arg(k,4,N);arg(k,5,rows_h);arg(k,6,p1);arg(k,7,p2);arg(k,8,int(debug));arg(k,9,rows_h);
  launch(k,size_t(rows_h)*16,wg,4);
  return;
 }
 const char* dir_mode_env=(dir==0)?"SGBM_SGM_MODE_H0":(dir==1)?"SGBM_SGM_MODE_H1":"SGBM_SGM_MODE_V";
 const char* dir_wg_env=(dir==0)?"SGBM_SGM_WG_H0":(dir==1)?"SGBM_SGM_WG_H1":"SGBM_SGM_WG_V";
 const char* dir_sub_env=(dir==0)?"SGBM_SGM_SUB_WG_H0":(dir==1)?"SGBM_SGM_SUB_WG_H1":"SGBM_SGM_SUB_WG_V";
 const int base_mode=env_int("SGBM_SGM_MODE",SGM_CL_DEFAULT_MODE);
 const int mode=env_int(dir_mode_env,base_mode);
 const int base_wg=env_int("SGBM_SGM_WG",default_wg);
 const int wg=env_int(dir_wg_env,base_wg);
 validate_pow2_wg(wg,"SGM WG");
 const int lines=(dir==2)?N:rows_h;
 if(mode==0){
  cl_kernel k=narrow?path16_:path32_;
  arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,rolling_buf);arg(k,3,dbgL_);arg(k,4,dbgMin_);
  arg(k,5,N);arg(k,6,rows_h);arg(k,7,D);arg(k,8,dir);arg(k,9,start);arg(k,10,stop);
  arg(k,11,p1);arg(k,12,p2);arg(k,13,int(debug));arg(k,14,int(carry));
  launch(k,size_t(lines)*wg,wg,4+dir);
 }else if(mode==1){
  cl_kernel k=narrow?pathRed16_:pathRed32_;
  arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,rolling_buf);arg(k,3,dbgL_);arg(k,4,dbgMin_);
  arg(k,5,N);arg(k,6,rows_h);arg(k,7,D);arg(k,8,dir);arg(k,9,start);arg(k,10,stop);
  arg(k,11,p1);arg(k,12,p2);arg(k,13,int(debug));arg(k,14,int(carry));arg(k,15,int(save_rolling));
  launch(k,size_t(lines)*wg,wg,4+dir);
 }else if(mode==2||mode==3){
  const bool use_vec=(mode==3&&D==128);
  cl_kernel k=use_vec?(narrow?pathWiVec16_:pathWiVec32_):(narrow?pathWiScalar16_:pathWiScalar32_);
  arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,rolling_buf);arg(k,3,dbgL_);arg(k,4,dbgMin_);
  arg(k,5,N);arg(k,6,rows_h);arg(k,7,D);arg(k,8,dir);arg(k,9,start);arg(k,10,stop);
  arg(k,11,p1);arg(k,12,p2);arg(k,13,int(debug));arg(k,14,int(carry));arg(k,15,int(save_rolling));arg(k,16,lines);
  launch(k,size_t(lines),wg,4+dir);
 }else if(mode==4){
  const int def_sub=SGM_CL_DEFAULT_SUB_WG?SGM_CL_DEFAULT_SUB_WG:std::min(wg,16);
  const int base_sub=env_int("SGBM_SGM_SUB_WG",def_sub);
  const int sub_wg=env_int(dir_sub_env,base_sub);
  if(sub_wg!=4&&sub_wg!=8&&sub_wg!=16&&sub_wg!=32)throw std::invalid_argument("invalid SGBM_SGM_SUB_WG: "+std::to_string(sub_wg));
  if(wg<sub_wg||wg>128||(wg%sub_wg)!=0)throw std::invalid_argument("SGBM_SGM_WG must be in [sub_wg,128] and divisible by sub_wg");
  if(D!=128){
   cl_kernel k=narrow?pathRed16_:pathRed32_;
   arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,rolling_buf);arg(k,3,dbgL_);arg(k,4,dbgMin_);
   arg(k,5,N);arg(k,6,rows_h);arg(k,7,D);arg(k,8,dir);arg(k,9,start);arg(k,10,stop);
   arg(k,11,p1);arg(k,12,p2);arg(k,13,int(debug));arg(k,14,int(carry));arg(k,15,int(save_rolling));
   launch(k,size_t(lines)*sub_wg,sub_wg,4+dir);
   return;
  }
  const int use_rmin=(dir==2&&rolling_min_!=nullptr)?env_int("SGBM_SGM_ROLLING_MIN",SGM_CL_DEFAULT_ROLLING_MIN):0;
  cl_mem rmin_buf=rolling_min_?rolling_min_:rolling_buf;
  cl_kernel k=nullptr;
  if(narrow)k=(sub_wg==4)?pathSub4_16_:(sub_wg==8)?pathSub8_16_:(sub_wg==16)?pathSub16_16_:pathSub32_16_;
  else      k=(sub_wg==4)?pathSub4_32_:(sub_wg==8)?pathSub8_32_:(sub_wg==16)?pathSub16_32_:pathSub32_32_;
  arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,rolling_buf);arg(k,3,rmin_buf);arg(k,4,dbgL_);arg(k,5,dbgMin_);
  arg(k,6,N);arg(k,7,rows_h);arg(k,8,dir);arg(k,9,start);arg(k,10,stop);
  arg(k,11,p1);arg(k,12,p2);arg(k,13,int(debug));arg(k,14,int(carry));arg(k,15,int(save_rolling));arg(k,16,lines);arg(k,17,use_rmin);
  launch(k,size_t(lines)*sub_wg,wg,4+dir);
 }else{
  throw std::invalid_argument("unsupported SGBM_SGM_MODE: "+std::to_string(mode));
 }
}
void OpenClSgm::read(cl_mem b,void* dst,size_t n,bool measured){cl_event ev;auto t=Clock::now();cl_event pred=events_.empty()?nullptr:events_.back().first;check(clEnqueueReadBuffer(queue_,b,CL_FALSE,0,n,dst,pred?1:0,pred?&pred:nullptr,&ev),"read");metrics_.enqueue_ms+=elapsed(t);events_.push_back({ev,measured?3:9});if(measured){metrics_.d2h_bytes+=n;++metrics_.reads;}}
void OpenClSgm::wait(){auto t=Clock::now();if(!events_.empty())check(clWaitForEvents(1,&events_.back().first),"wait");metrics_.wait_ms+=elapsed(t);++metrics_.waits;}
ClMetrics OpenClSgm::run_feature_generation(const uint8_t *left,const uint8_t *right,int W,int H,int cap,
                                              std::vector<uint8_t>& natural,std::vector<uint8_t>& reversed){
 const size_t pixels=size_t(W)*H,bytes=6*pixels;
 if(W<=0||H<=0||cap<1||cap>63)throw std::invalid_argument("invalid feature dimensions/cap");
 if(!events_.empty())profile();
 metrics_={};
 if(key_!="features,"+std::to_string(W)+","+std::to_string(H)){
  clear();buffer(a_,pixels);buffer(b_,pixels);buffer(feature_a_,bytes);buffer(feature_b_,bytes);key_="features,"+std::to_string(W)+","+std::to_string(H);
 }
 auto upload=[&](cl_mem b,const uint8_t*p){cl_event e;check(clEnqueueWriteBuffer(queue_,b,CL_FALSE,0,pixels,p,0,nullptr,&e),"feature source upload");events_.push_back({e,0});metrics_.h2d_bytes+=pixels;++metrics_.writes;};
 upload(a_,left);upload(b_,right);
 auto launch_features=[&](cl_mem src,cl_mem dst){arg(feature_center_,0,src);arg(feature_center_,1,dst);arg(feature_center_,2,W);arg(feature_center_,3,H);arg(feature_center_,4,cap);launch(feature_center_,pixels,256,12);arg(feature_bounds_,0,dst);arg(feature_bounds_,1,W);arg(feature_bounds_,2,H);launch(feature_bounds_,pixels,256,13);};
 launch_features(a_,feature_a_);launch_features(b_,feature_b_);
 natural.resize(bytes);reversed.resize(bytes);
 // Readback is intentionally confined to this diagnostic path. Production variant runs
 // the same generation kernel resident and passes the output directly to BT.
 auto read_diag=[&](cl_mem b,void*p){cl_event e;check(clEnqueueReadBuffer(queue_,b,CL_FALSE,0,bytes,p,0,nullptr,&e),"feature debug read");events_.push_back({e,9});};
 read_diag(feature_a_,natural.data());read_diag(feature_b_,reversed.data());wait();profile();return metrics_;
}
ClMetrics OpenClSgm::prepare_device_features(const uint8_t*left,const uint8_t*right,int W,int H,int cap){
 const size_t pixels=size_t(W)*H,bytes=6*pixels;if(!events_.empty())profile();metrics_={};
 if(key_!="feature_resident,"+std::to_string(W)+","+std::to_string(H)){
  clear();buffer(a_,pixels);buffer(b_,pixels);buffer(feature_a_,bytes);buffer(feature_b_,bytes);key_="feature_resident,"+std::to_string(W)+","+std::to_string(H);
 }
 auto upload=[&](cl_mem b,const uint8_t*p){cl_event e;check(clEnqueueWriteBuffer(queue_,b,CL_FALSE,0,pixels,p,0,nullptr,&e),"raw image upload");events_.push_back({e,0});metrics_.h2d_bytes+=pixels;++metrics_.writes;};upload(a_,left);upload(b_,right);
 for(auto srcdst:{std::pair<cl_mem,cl_mem>{a_,feature_a_},{b_,feature_b_}}){arg(feature_center_,0,srcdst.first);arg(feature_center_,1,srcdst.second);arg(feature_center_,2,W);arg(feature_center_,3,H);arg(feature_center_,4,cap);launch(feature_center_,pixels,256,12);arg(feature_bounds_,0,srcdst.second);arg(feature_bounds_,1,W);arg(feature_bounds_,2,H);launch(feature_bounds_,pixels,256,13);}
 wait();profile();resident_features_=true;return metrics_;
}
ClMetrics OpenClSgm::run_with_gpu_features(const uint8_t*left,const uint8_t*right,int W,int H,
 const CustomSgbmConfig&c,bool narrow,cv::Mat&disp,SgmDebug*debug,SgmDiagnostics*diag){
 const int D=c.disparities,K=c.block_size,r=K/2,x0=std::max(0,c.minimum_disparity+D-1),N=std::min(W,W+c.minimum_disparity)-x0,rows=H+2*r;
 const int requestedTile=c.streaming_tile;
 const int streamTile=std::min(H,requestedTile);const bool streaming=streamTile>0;
 const bool streamRing=c.streaming_ring;
 const size_t count=size_t(H)*N*D,halo=size_t(rows)*N*D,pixels=size_t(W)*H,sz=narrow?2:4;bool full=c.kernel==SgmKernel::OpenClSgmWtaGpuFeatures||c.kernel==SgmKernel::OpenClSgmStreaming;
 // Preserve resident natural feature buffers across left/right invocations. Reallocate
 // only when shape or SGM workspace key changes.
 const int capN=W-D+1;const size_t capCount=size_t(H)*capN*D,capHalo=size_t(rows)*capN*D;
 const int want_rmin=env_int("SGBM_SGM_ROLLING_MIN",SGM_CL_DEFAULT_ROLLING_MIN);
 std::string key="gpu_features,"+std::to_string(W)+","+std::to_string(H)+","+std::to_string(D)+","+std::to_string(K)+","+std::to_string(sz)+","+std::to_string(debug!=nullptr)+",tile="+std::to_string(streamTile)+",ring="+std::to_string(streamRing)+",rmin="+std::to_string(want_rmin!=0);
 if(key_!=key){clear();buffer(a_,pixels);buffer(b_,pixels);buffer(feature_a_,6*pixels);buffer(feature_b_,6*pixels);
 if(streaming){const size_t tileRows=std::min(H,streamTile),tileHaloRows=tileRows+2*r;buffer(bt_scratch_,tileHaloRows*size_t(capN)*D);buffer(horizontal_,2*tileHaloRows*size_t(capN)*D);buffer(cost_,tileRows*size_t(N)*D*sz);
#if !SGM_V15_REUSE_HORIZONTAL_S
 buffer(sum_,tileRows*size_t(N)*D*sz);
#else
 if(!narrow)buffer(sum_,tileRows*size_t(N)*D*sz);
#endif
 buffer(rolling_,size_t(std::max<int>(tileRows,N))*D*sz);
 if(want_rmin)buffer(rolling_min_,size_t(std::max<int>(tileRows,std::max(N,capN)))*sizeof(cl_int));
 if(streamRing)buffer(haloRing_,size_t(2*r)*N*D*sizeof(cl_ushort));
 }else{buffer(bt_scratch_,capHalo);buffer(horizontal_,2*capHalo);buffer(cost_,capCount*sz);
#if !SGM_V15_REUSE_HORIZONTAL_S
 buffer(sum_,capCount*sz);
#else
 if(!narrow)buffer(sum_,capCount*sz);
#endif
#if !SGBM_V14_REUSE_BT_SCRATCH
 buffer(rolling_,size_t(std::max(H,capN))*D*sz);
#endif
 }
 buffer(out_,2*pixels);buffer(dbgWta_,(debug||diag)?2*pixels:2);buffer(dbgL_,debug?(streaming?3*size_t(std::min(H,streamTile))*N*D*sz:3*capCount*sz):sz);buffer(dbgMin_,debug?(streaming?3*size_t(std::min(H,streamTile))*N*4:3*size_t(H)*capN*4):4);key_=key;resident_features_=false;}
 metrics_={};metrics_.device_bytes=bytes_;
 const bool swapped=(left==host_right_&&right==host_left_);
 const bool reuse=SGM_V15_REUSE_GPU_FEATURES&&c.gpu_feature_frame_token!=0&&resident_features_&&swapped&&c.gpu_feature_frame_token==last_feature_frame_token_&&c.minimum_disparity!=last_feature_min_d_;
 if(std::getenv("SGBM_FEATURE_TRACE"))std::cerr<<"feature-cache token="<<c.gpu_feature_frame_token<<" last="<<last_feature_frame_token_<<" resident="<<resident_features_<<" swapped="<<swapped<<" min="<<c.minimum_disparity<<" last_min="<<last_feature_min_d_<<" reuse="<<reuse<<"\n";
 if(!reuse){auto upload=[&](cl_mem b,const uint8_t*p){cl_event e;check(clEnqueueWriteBuffer(queue_,b,CL_FALSE,0,pixels,p,0,nullptr,&e),"image upload");events_.push_back({e,0});metrics_.h2d_bytes+=pixels;++metrics_.writes;};upload(a_,left);upload(b_,right);host_left_=left;host_right_=right;last_feature_frame_token_=c.gpu_feature_frame_token;for(auto pair:{std::pair<cl_mem,cl_mem>{a_,feature_a_},{b_,feature_b_}}){arg(feature_center_,0,pair.first);arg(feature_center_,1,pair.second);arg(feature_center_,2,W);arg(feature_center_,3,H);arg(feature_center_,4,c.prefilter_cap);launch(feature_center_,pixels,256,12);arg(feature_bounds_,0,pair.second);arg(feature_bounds_,1,W);arg(feature_bounds_,2,H);launch(feature_bounds_,pixels,256,13);}resident_features_=true;}
 const bool reverse_order=reuse;cl_mem source_features=reverse_order?feature_b_:feature_a_,target_features=reverse_order?feature_a_:feature_b_;last_feature_min_d_=c.minimum_disparity;
 metrics_.device_bytes=bytes_;int wg=c.cl_work_group,layout=c.cl_layout;
#if SGM_V15_REUSE_HORIZONTAL_S
 cl_mem sum_buffer=(narrow?horizontal_:sum_);
#else
 cl_mem sum_buffer=sum_;
#endif
 if(streaming){
  const size_t rollingBytes=size_t(std::max(streamTile,N))*D*sz;const uint8_t zero=0;cl_event init{};cl_event pred=events_.empty()?nullptr:events_.back().first;auto enq=Clock::now();check(clEnqueueFillBuffer(queue_,rolling_,&zero,sizeof(zero),0,rollingBytes,pred?1:0,pred?&pred:nullptr,&init),"stream rolling init");metrics_.enqueue_ms+=elapsed(enq);events_.push_back({init,8});
  cl_kernel wta=narrow?wtaTile16_:wtaTile32_;
  auto copy_device=[&](cl_mem src,size_t srcOffset,cl_mem dst,size_t dstOffset,size_t n){cl_event ev;cl_event p=events_.empty()?nullptr:events_.back().first;auto tic=Clock::now();check(clEnqueueCopyBuffer(queue_,src,dst,srcOffset,dstOffset,n,p?1:0,p?&p:nullptr,&ev),"stream device copy");metrics_.enqueue_ms+=elapsed(tic);events_.push_back({ev,8});metrics_.device_copy_bytes+=n;++metrics_.device_copies;};
  const size_t rowBytes=size_t(N)*D*sizeof(cl_ushort);int tileIndex=0;
  if(debug){debug->cost.resize(count);debug->sum.resize(count);debug->directions.assign(3,std::vector<int32_t>(count));debug->minima.resize(3*size_t(H)*N);}
  for(int rowBase=0;rowBase<H;rowBase+=streamTile,++tileIndex){const int tileRows=std::min(streamTile,H-rowBase);const bool carryHalo=streamRing&&tileIndex>0;const int btRows=tileRows+((!streamRing||tileIndex==0)?2*r:0);const int hRows=btRows;const size_t tileCount=size_t(tileRows)*N*D,tileHalo=size_t(hRows)*N*D;
   if(carryHalo)copy_device(haloRing_,0,horizontal_,0,size_t(2*r)*rowBytes);
   arg(bt_,0,source_features);arg(bt_,1,target_features);arg(bt_,2,bt_scratch_);arg(bt_,3,W);arg(bt_,4,H);arg(bt_,5,N);arg(bt_,6,D);arg(bt_,7,x0);arg(bt_,8,c.minimum_disparity);arg(bt_,9,carryHalo?rowBase+2*r:rowBase);arg(bt_,10,btRows);arg(bt_,11,r);arg(bt_,12,layout);arg(bt_,13,1);
   launch(bt_,size_t(btRows)*N*((D+layout-1)/layout),wg,1);metrics_.bt_rows+=btRows;
   if(streamRing){arg(bhStream_,0,bt_scratch_);arg(bhStream_,1,horizontal_);arg(bhStream_,2,N);arg(bhStream_,3,D);arg(bhStream_,4,btRows);arg(bhStream_,5,r);arg(bhStream_,6,carryHalo?2*r:0);launch(bhStream_,size_t(btRows)*N*D,wg,10);}
   else{arg(bh_,0,bt_scratch_);arg(bh_,1,horizontal_);arg(bh_,2,N);arg(bh_,3,D);arg(bh_,4,hRows);arg(bh_,5,r);launch(bh_,tileHalo,wg,10);}
   metrics_.horizontal_rows+=btRows;if(!streamRing&&tileIndex>0)metrics_.halo_repeat_rows+=2*r;
   arg(bv_,0,horizontal_);arg(bv_,1,cost_);arg(bv_,2,N);arg(bv_,3,D);arg(bv_,4,tileRows);arg(bv_,5,r);arg(bv_,6,int(narrow));launch(bv_,tileCount,wg,11);
   if(streamRing)copy_device(horizontal_,size_t(tileRows)*rowBytes,haloRing_,0,size_t(2*r)*rowBytes);
   for(int dir=0;dir<3;++dir){int length=dir==2?tileRows:N;bool save_roll=(dir==2&&(rowBase+tileRows<H));dispatch_sgm_direction(narrow,cost_,sum_buffer,dir==2?rolling_:bt_scratch_,N,tileRows,D,dir,0,length,c.p1,c.p2,debug!=nullptr,dir==2&&rowBase>0,save_roll,c.cl_sgm_wg);}
   arg(wta,0,sum_buffer);arg(wta,1,out_);arg(wta,2,dbgWta_);arg(wta,3,W);arg(wta,4,N);arg(wta,5,D);arg(wta,6,x0);arg(wta,7,c.minimum_disparity);arg(wta,8,c.uniqueness);arg(wta,9,tileRows);arg(wta,10,rowBase);arg(wta,11,int(diag!=nullptr));launch(wta,size_t(tileRows)*W,c.cl_work_group,7);
   if(debug){const size_t tilePixels=size_t(tileRows)*N,localCount=tilePixels*D;std::vector<int16_t>c16,s16,l16;std::vector<int32_t>c32,s32,l32,mins(3*tilePixels);
    auto rd=[&](cl_mem b,size_t n,std::vector<int16_t>&v16,std::vector<int32_t>&v32){if(narrow){v16.resize(n);read(b,v16.data(),n*sizeof(int16_t),false);}else{v32.resize(n);read(b,v32.data(),n*sizeof(int32_t),false);}};
    rd(cost_,localCount,c16,c32);rd(sum_buffer,localCount,s16,s32);rd(dbgL_,3*localCount,l16,l32);read(dbgMin_,mins.data(),mins.size()*sizeof(int32_t),false);wait();profile();
    auto copyRows=[&](const std::vector<int16_t>&v16,const std::vector<int32_t>&v32,std::vector<int32_t>&dst,int direction){for(int y=0;y<tileRows;++y){size_t src=size_t(y)*N*D,dest=(size_t(rowBase+y)*N*D)+(direction?size_t(direction)*count:0);if(narrow)std::copy_n(v16.begin()+src,N*D,dst.begin()+dest);else std::copy_n(v32.begin()+src,N*D,dst.begin()+dest);}};
    copyRows(c16,c32,debug->cost,0);copyRows(s16,s32,debug->sum,0);for(int dir=0;dir<3;++dir){if(narrow){std::copy_n(l16.begin()+size_t(dir)*localCount,localCount,debug->directions[dir].begin()+size_t(rowBase)*N*D);}else{std::copy_n(l32.begin()+size_t(dir)*localCount,localCount,debug->directions[dir].begin()+size_t(rowBase)*N*D);}std::copy_n(mins.begin()+size_t(dir)*tilePixels,tilePixels,debug->minima.begin()+size_t(dir)*H*N+size_t(rowBase)*N);}
   }
  }
  metrics_.device_bytes=bytes_;read(out_,disp.data,2*pixels);if(diag){diag->wta.create(H,W,CV_16S);read(dbgWta_,diag->wta.data,2*pixels,false);}wait();profile();
  if(diag)diag->unique=disp.clone();
  return metrics_;
 }
 arg(bt_,0,source_features);arg(bt_,1,target_features);arg(bt_,2,bt_scratch_);arg(bt_,3,W);arg(bt_,4,H);arg(bt_,5,N);arg(bt_,6,D);arg(bt_,7,x0);arg(bt_,8,c.minimum_disparity);arg(bt_,9,0);arg(bt_,10,rows);arg(bt_,11,r);arg(bt_,12,layout);arg(bt_,13,1);
 launch(bt_,size_t(rows)*N*((D+layout-1)/layout),wg,1);
 arg(bh_,0,bt_scratch_);arg(bh_,1,horizontal_);arg(bh_,2,N);arg(bh_,3,D);arg(bh_,4,rows);arg(bh_,5,r);launch(bh_,halo,wg,10);
 arg(bv_,0,horizontal_);arg(bv_,1,cost_);arg(bv_,2,N);arg(bv_,3,D);arg(bv_,4,H);arg(bv_,5,r);arg(bv_,6,int(narrow));launch(bv_,count,wg,11);
 cl_mem nonstream_rolling=
#if SGBM_V14_REUSE_BT_SCRATCH
  bt_scratch_;
#else
  rolling_;
#endif
 for(int dir=0;dir<3;++dir){int length=dir==2?H:N,step=c.cl_sgm_tile?c.cl_sgm_tile:length;for(int start=0;start<length;start+=step){int stop=std::min(length,start+step);dispatch_sgm_direction(narrow,cost_,sum_buffer,nonstream_rolling,N,H,D,dir,start,stop,c.p1,c.p2,debug!=nullptr,false,stop<length,c.cl_sgm_wg);}}
 cl_kernel wta=narrow?wta16_:wta32_;arg(wta,0,sum_buffer);arg(wta,1,out_);arg(wta,2,dbgWta_);arg(wta,3,W);arg(wta,4,H);arg(wta,5,N);arg(wta,6,D);arg(wta,7,x0);arg(wta,8,c.minimum_disparity);arg(wta,9,c.uniqueness);arg(wta,10,c.cl_wta_layout);arg(wta,11,int(diag!=nullptr));launch(wta,pixels*(c.cl_wta_layout?c.cl_sgm_wg:1),c.cl_wta_layout?c.cl_sgm_wg:c.cl_work_group,7);read(out_,disp.data,2*pixels);wait();profile();
 if(debug){auto decode=[&](cl_mem b,std::vector<int32_t>&dst,size_t n){dst.resize(n);if(narrow){std::vector<int16_t>tmp(n);read(b,tmp.data(),n*2,false);wait();profile();std::copy(tmp.begin(),tmp.end(),dst.begin());}else{read(b,dst.data(),n*4,false);wait();profile();}};decode(cost_,debug->cost,count);decode(sum_buffer,debug->sum,count);std::vector<int32_t>paths;decode(dbgL_,paths,3*count);debug->directions.resize(3);for(int dir=0;dir<3;++dir)debug->directions[dir].assign(paths.begin()+dir*count,paths.begin()+(dir+1)*count);debug->minima.resize(3*size_t(H)*N);read(dbgMin_,debug->minima.data(),debug->minima.size()*4,false);wait();profile();}
 if(diag){diag->wta.create(H,W,CV_16S);read(dbgWta_,diag->wta.data,2*pixels,false);wait();profile();}
 return metrics_;
}
void OpenClSgm::debug_read_features(std::vector<uint8_t>&a,std::vector<uint8_t>&b,int W,int H,const uint8_t*left,const uint8_t*right){
 if(!resident_features_)throw std::runtime_error("GPU features are not resident");size_t bytes=6ull*W*H;a.resize(bytes);b.resize(bytes);
 bool swapped=left&&right&&left==host_right_&&right==host_left_;auto first=swapped?feature_b_:feature_a_,second=swapped?feature_a_:feature_b_;
 for(auto pair:{std::pair<cl_mem,void*>{first,a.data()},{second,b.data()}}){cl_event e;check(clEnqueueReadBuffer(queue_,pair.first,CL_FALSE,0,bytes,pair.second,0,nullptr,&e),"debug feature read");events_.push_back({e,9});}wait();profile();
}
void OpenClSgm::profile(){for(auto ev:events_){cl_ulong a,b;check(clGetEventProfilingInfo(ev.first,CL_PROFILING_COMMAND_START,sizeof(a),&a,nullptr),"profile start");check(clGetEventProfilingInfo(ev.first,CL_PROFILING_COMMAND_END,sizeof(b),&b,nullptr),"profile end");double t=(b-a)*1e-6;switch(ev.second){case 0:metrics_.h2d_ms+=t;break;case 12:case 13:metrics_.feature_ms+=t;break;case 1:metrics_.bt_ms+=t;break;case 2:metrics_.block_ms+=t;break;case 10:metrics_.box_h_ms+=t;metrics_.block_ms+=t;break;case 11:metrics_.box_v_ms+=t;metrics_.block_ms+=t;break;case 3:metrics_.d2h_ms+=t;break;case 4:metrics_.path0_ms+=t;break;case 5:metrics_.path1_ms+=t;break;case 6:metrics_.path2_ms+=t;break;case 7:metrics_.wta_ms+=t;break;}clReleaseEvent(ev.first);}events_.clear();}
ClMetrics OpenClSgm::run(const uint8_t*a,const uint8_t*b,int W,int H,const CustomSgbmConfig& c,bool narrow,cv::Mat&disp,SgmDebug*debug,SgmDiagnostics*diag){
 const int D=c.disparities,K=c.block_size,r=K/2,x0=std::max(0,c.minimum_disparity+D-1),N=std::min(W,W+c.minimum_disparity)-x0,rows=H+2*r;
 const int capN=W-D+1;const size_t count=size_t(H)*N*D,halo=size_t(rows)*N*D,capCount=size_t(H)*capN*D,capHalo=size_t(rows)*capN*D,pixels=size_t(W)*H,sz=narrow?2:4;
 bool full=c.kernel==SgmKernel::OpenClSgmWta,debugging=debug||diag;
 int wg=c.cl_sgm_wg,tile=c.cl_sgm_tile;
 if(wg<1||wg>256||(wg&(wg-1))||tile<0||c.cl_work_group<1||c.cl_layout<1||c.cl_wta_layout<0||c.cl_wta_layout>1)throw std::invalid_argument("invalid OpenCL SGM WG/tile/layout");
 std::string key=std::to_string(W)+","+std::to_string(H)+","+std::to_string(D)+","+std::to_string(K)+","+std::to_string(sz)+","+std::to_string(debugging)+","+std::to_string(debug!=nullptr);
 if(key_!=key){clear();buffer(a_,6*pixels);buffer(b_,6*pixels);buffer(raw_,capHalo);buffer(horizontal_,2*capHalo);buffer(cost_,capCount*sz);
#if !SGM_V15_REUSE_HORIZONTAL_S
 buffer(sum_,capCount*sz);
#else
 if(!narrow)buffer(sum_,capCount*sz);
#endif
#if !SGBM_V14_REUSE_BT_SCRATCH
 buffer(rolling_,size_t(std::max(H,capN))*D*sz);
#endif
 buffer(out_,2*pixels);buffer(dbgWta_,debugging?2*pixels:2);buffer(dbgL_,debug?3*capCount*sz:sz);buffer(dbgMin_,debug?3*size_t(H)*capN*4:4);key_=key;std::cerr<<"SGM allocation bytes="<<bytes_<<" narrow="<<narrow<<" debug="<<debugging<<"\n";}
 metrics_={};metrics_.device_bytes=bytes_;
#if SGM_V15_REUSE_HORIZONTAL_S
 cl_mem sum_buffer=(narrow?horizontal_:sum_);
#else
 cl_mem sum_buffer=sum_;
#endif
 for(auto p:{std::make_pair(a_,a),std::make_pair(b_,b)}){cl_event ev;auto t=Clock::now();check(clEnqueueWriteBuffer(queue_,p.first,CL_FALSE,0,6*pixels,p.second,0,nullptr,&ev),"features upload");metrics_.enqueue_ms+=elapsed(t);metrics_.h2d_bytes+=6*pixels;++metrics_.writes;events_.push_back({ev,0});}
 arg(bt_,0,a_);arg(bt_,1,b_);arg(bt_,2,raw_);arg(bt_,3,W);arg(bt_,4,H);arg(bt_,5,N);arg(bt_,6,D);arg(bt_,7,x0);arg(bt_,8,c.minimum_disparity);arg(bt_,9,0);arg(bt_,10,rows);arg(bt_,11,r);arg(bt_,12,c.cl_layout);arg(bt_,13,0);
 launch(bt_,size_t(rows)*N*((D+c.cl_layout-1)/c.cl_layout),c.cl_work_group,1);
 arg(bh_,0,raw_);arg(bh_,1,horizontal_);arg(bh_,2,N);arg(bh_,3,D);arg(bh_,4,rows);arg(bh_,5,r);launch(bh_,halo,c.cl_work_group,10);
 arg(bv_,0,horizontal_);arg(bv_,1,cost_);arg(bv_,2,N);arg(bv_,3,D);arg(bv_,4,H);arg(bv_,5,r);arg(bv_,6,int(narrow));launch(bv_,count,c.cl_work_group,11);
 // Narrow case box_v writes ushort bits, proven <=32767 by original CPU guard.
 // These bits are read as signed short by path16: exact CPU int32->int16 conversion.
 cl_mem run_rolling=
#if SGBM_V14_REUSE_BT_SCRATCH
  raw_;
#else
  rolling_;
#endif
 for(int dir=0;dir<3;++dir){int length=dir==2?H:N,step=tile?tile:length;for(int start=0;start<length;start+=step){int stop=std::min(length,start+step);dispatch_sgm_direction(narrow,cost_,sum_buffer,run_rolling,N,H,D,dir,start,stop,c.p1,c.p2,debug!=nullptr,false,stop<length,wg);}}
 if(full){cl_kernel wta=narrow?wta16_:wta32_;arg(wta,0,sum_buffer);arg(wta,1,out_);arg(wta,2,dbgWta_);arg(wta,3,W);arg(wta,4,H);arg(wta,5,N);arg(wta,6,D);arg(wta,7,x0);arg(wta,8,c.minimum_disparity);arg(wta,9,c.uniqueness);arg(wta,10,c.cl_wta_layout);arg(wta,11,int(diag!=nullptr));launch(wta,pixels*(c.cl_wta_layout?wg:1),c.cl_wta_layout?wg:c.cl_work_group,7);read(out_,disp.data,2*pixels);}
 else {if(narrow){host16_.resize(count);read(sum_buffer,host16_.data(),count*2);}else{host32_.resize(count);read(sum_buffer,host32_.data(),count*4);}}
 wait();profile();
 // Debug-only downloads, never called in benchmark's formal performance path.
 if(debug){auto decode=[&](cl_mem b,std::vector<int32_t>&dst,size_t n){dst.resize(n);if(narrow){std::vector<int16_t>tmp(n);read(b,tmp.data(),n*2,false);wait();std::copy(tmp.begin(),tmp.end(),dst.begin());}else{read(b,dst.data(),n*4,false);wait();}};decode(cost_,debug->cost,count);decode(sum_buffer,debug->sum,count);std::vector<int32_t>paths;decode(dbgL_,paths,3*count);debug->directions.resize(3);for(int dir=0;dir<3;++dir)debug->directions[dir].assign(paths.begin()+dir*count,paths.begin()+(dir+1)*count);debug->minima.resize(3*size_t(H)*N);read(dbgMin_,debug->minima.data(),debug->minima.size()*4,false);wait();profile();}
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
