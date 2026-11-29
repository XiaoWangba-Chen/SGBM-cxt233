#include "opencl_sgm.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <mutex>
#include <sstream>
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
#ifndef SGM_CL_DEFAULT_COALESCED_SUB8
#define SGM_CL_DEFAULT_COALESCED_SUB8 0
#endif
#ifndef SGM_CL_DEFAULT_FUSE_WTA
#define SGM_CL_DEFAULT_FUSE_WTA 0
#endif
#ifndef SGM_CL_DEFAULT_HOST_OPT
#define SGM_CL_DEFAULT_HOST_OPT 0
#endif
#ifndef SGM_CL_DEFAULT_OMIT_BT_SCRATCH
#define SGM_CL_DEFAULT_OMIT_BT_SCRATCH 0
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
void check(cl_int e,const char*name){if(e){std::fprintf(stderr,"OpenCL SGM original error %s: %d\n",name,e);throw std::runtime_error(std::string("OpenCL SGM ")+name+": "+std::to_string(e));}}
void require_mem(cl_mem m,const char*label){if(!m)throw std::logic_error(std::string("OpenClSgm null buffer required by ")+label);}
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
bool env_profile_enabled(){const char* v=std::getenv("SGBM_PROFILE");return v!=nullptr&&std::strcmp(v,"0")!=0&&v[0]!='\0';}
void validate_pow2_wg(int wg,const char* label){if(wg<1||wg>256||(wg&(wg-1)))throw std::invalid_argument(std::string("invalid ")+label+": "+std::to_string(wg));}
OpenClSgm::KernelResInfo query_kernel_res(cl_device_id d,cl_kernel k){
 OpenClSgm::KernelResInfo r{};
 check(clGetKernelWorkGroupInfo(k,d,CL_KERNEL_WORK_GROUP_SIZE,sizeof(r.max_wg),&r.max_wg,nullptr),"kernel work group");
 check(clGetKernelWorkGroupInfo(k,d,CL_KERNEL_LOCAL_MEM_SIZE,sizeof(r.local_mem),&r.local_mem,nullptr),"kernel local memory");
 check(clGetKernelWorkGroupInfo(k,d,CL_KERNEL_PRIVATE_MEM_SIZE,sizeof(r.private_mem),&r.private_mem,nullptr),"kernel private memory");
 size_t pref=8;if(clGetKernelWorkGroupInfo(k,d,CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE,sizeof(pref),&pref,nullptr)==CL_SUCCESS&&pref>0)r.pref_multiple=pref;
 return r;
}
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
 if(!device_)throw std::runtime_error("OpenCL GPU selection failed (SGM; no fallback)");runtime_=make_runtime(device_);ctx_=runtime_->context;program_=runtime_->program;cl_int e;queue_=clCreateCommandQueue(ctx_,device_,CL_QUEUE_PROFILING_ENABLE,&e);check(e,"queue");queue_fast_=clCreateCommandQueue(ctx_,device_,0,&e);check(e,"fast queue");active_q_=queue_;
 dev_local_mem_=device_value<cl_ulong>(device_,CL_DEVICE_LOCAL_MEM_SIZE,"local memory");
 dev_cu_=device_value<cl_uint>(device_,CL_DEVICE_MAX_COMPUTE_UNITS,"compute units");
 const std::pair<cl_kernel*,const char*> kdefs[]={
  {&bt_,"bt"},{&btVec4_,"bt_vec4"},{&btHfused_,"bt_box_h_fused"},{&btHlocal_,"bt_box_h_local8"},{&btHregister_,"bt_box_h_register"},
  {&bh_,"box_h"},{&bhVec4_,"box_h_vec4"},{&bhStream_,"box_h_stream"},{&bhStreamVec4_,"box_h_stream_vec4"},{&bhStreamSlide_,"box_h_stream_slide"},
  {&bv_,"box_v"},{&bvStreamSlide_,"box_v_stream_slide"},
  {&path16_,"path16"},{&path32_,"path32"},{&pathRed16_,"path_red16"},{&pathRed32_,"path_red32"},
  {&pathWiScalar16_,"path_wi_scalar16"},{&pathWiScalar32_,"path_wi_scalar32"},{&pathWiVec16_,"path_wi_vec16"},{&pathWiVec32_,"path_wi_vec32"},
  {&pathSub4_16_,"path_sub4_16"},{&pathSub8_16_,"path_sub8_16"},{&pathSub16_16_,"path_sub16_16"},{&pathSub32_16_,"path_sub32_16"},
  {&pathSub4_32_,"path_sub4_32"},{&pathSub8_32_,"path_sub8_32"},{&pathSub16_32_,"path_sub16_32"},{&pathSub32_32_,"path_sub32_32"},
  {&pathBidirH16_,"path_bidir_h16"},{&pathBidirH32_,"path_bidir_h32"},
  {&transposeCost16_,"transpose_cost16"},{&transposeCost32_,"transpose_cost32"},
  {&pathSub8Coal16_,"path_sub8_coal16"},{&pathSub8Coal32_,"path_sub8_coal32"},
  {&pathBidirCoalH16_,"path_bidir_coal_h16"},{&pathBidirCoalH32_,"path_bidir_coal_h32"},
  {&pathUdWta8_16_,"path_ud_wta8_16"},{&pathUdWta16_16_,"path_ud_wta16_16"},{&pathUdWta8_32_,"path_ud_wta8_32"},
  {&pathUdGrp8_16_,"path_ud_grp8_16"},{&pathUdGrp16_16_,"path_ud_grp16_16"},{&pathUdGrp8_32_,"path_ud_grp8_32"},
  {&wtaSlim16_,"wta_slim16"},{&wtaSlim32_,"wta_slim32"},
  {&wta16_,"wta16"},{&wta32_,"wta32"},{&wtaTop4_16_,"wta_top4_16"},{&wtaTop4_32_,"wta_top4_32"},
  {&wtaTile16_,"wta_tile16"},{&wtaTile32_,"wta_tile32"},{&wtaTileTop4_16_,"wta_tile_top4_16"},{&wtaTileTop4_32_,"wta_tile_top4_32"},
  {&wtaTileCoop16_,"wta_tile_coop16"},{&wtaTileCoop32_,"wta_tile_coop32"},
  {&feature_center_,"feature_center"},{&feature_bounds_,"feature_bounds"}
 };
 for(const auto& pair:kdefs){*pair.first=clCreateKernel(program_,pair.second,&e);check(e,pair.second);}
 kinfo_wta8_16_=query_kernel_res(device_,pathUdWta8_16_);
 kinfo_wta16_16_=query_kernel_res(device_,pathUdWta16_16_);
 kinfo_wta8_32_=query_kernel_res(device_,pathUdWta8_32_);
 kinfo_grp8_16_=query_kernel_res(device_,pathUdGrp8_16_);
 kinfo_grp16_16_=query_kernel_res(device_,pathUdGrp16_16_);
 kinfo_grp8_32_=query_kernel_res(device_,pathUdGrp8_32_);
 std::cerr<<"OpenCL SGM selected="<<name(device_)<<" OpenCL C1.2, explicit no fallback\n";report_device(device_);
 for(const auto& pair:kdefs)report_kernel(device_,*pair.first,pair.second);
 if(std::getenv("SGBM_CONTEXT_TRACE"))std::cerr<<"OpenCL context="<<static_cast<const void*>(ctx_)<<" queue="<<static_cast<const void*>(queue_)<<"\n";
}
void OpenClSgm::drain_after_error() noexcept {
 // Must execute before any borrowed Host target is destroyed. Never unwind
 // past an unproven barrier: another exception cannot protect those pointers.
 const cl_int profiled=queue_?clFinish(queue_):CL_SUCCESS;
 const cl_int fast=queue_fast_?clFinish(queue_fast_):CL_SUCCESS;
 if(profiled!=CL_SUCCESS || fast!=CL_SUCCESS){
  std::fprintf(stderr,"OpenCL SGM FATAL drain failed: profiled=%d fast=%d; original error logged above; refusing reuse, exit=86\n",profiled,fast);
  std::fflush(stderr);
  std::_Exit(86);
 }
 for(auto& event:events_)if(event.first)clReleaseEvent(event.first);
 events_.clear();
 if(last_sync_event_){clReleaseEvent(last_sync_event_);last_sync_event_=nullptr;}
 resident_features_=false;host_left_=host_right_=nullptr;
 last_feature_frame_token_=0;last_feature_min_d_=std::numeric_limits<int>::min();
 key_.clear(); // Also makes a partially allocated workspace retry safely.
 reset_arg_caches();
}
void OpenClSgm::reset_arg_caches(){bidir_cache_={};sub_cache_={};udwta_cache_={};udgrp_cache_={};wtaslim_cache_={};}
void OpenClSgm::clear(){resident_features_=false;host_left_=host_right_=nullptr;last_feature_frame_token_=0;last_feature_min_d_=std::numeric_limits<int>::min();reset_arg_caches();for(auto p:{&a_,&b_,&feature_a_,&feature_b_,&bt_scratch_,&raw_,&horizontal_,&cost_,&cost_t_,&sum_,&rolling_,&rolling_min_,&haloRing_,&out_,&dbgL_,&dbgMin_,&dbgWta_})if(*p){clReleaseMemObject(*p);*p=nullptr;}bytes_=0;}
OpenClSgm::~OpenClSgm(){
 drain_after_error();
 if(last_sync_event_)clReleaseEvent(last_sync_event_);
 for(auto e:events_)clReleaseEvent(e.first);
 clear();
 for(auto k:{bt_,btVec4_,btHfused_,btHlocal_,btHregister_,bh_,bhVec4_,bhStream_,bhStreamVec4_,bhStreamSlide_,bv_,bvStreamSlide_,path16_,path32_,pathRed16_,pathRed32_,pathWiScalar16_,pathWiScalar32_,pathWiVec16_,pathWiVec32_,pathSub4_16_,pathSub8_16_,pathSub16_16_,pathSub32_16_,pathSub4_32_,pathSub8_32_,pathSub16_32_,pathSub32_32_,pathBidirH16_,pathBidirH32_,transposeCost16_,transposeCost32_,pathSub8Coal16_,pathSub8Coal32_,pathBidirCoalH16_,pathBidirCoalH32_,pathUdWta8_16_,pathUdWta16_16_,pathUdWta8_32_,pathUdGrp8_16_,pathUdGrp16_16_,pathUdGrp8_32_,wtaSlim16_,wtaSlim32_,wta16_,wta32_,wtaTop4_16_,wtaTop4_32_,wtaTile16_,wtaTile32_,wtaTileTop4_16_,wtaTileTop4_32_,wtaTileCoop16_,wtaTileCoop32_,feature_center_,feature_bounds_})if(k)clReleaseKernel(k);
 if(queue_fast_)clReleaseCommandQueue(queue_fast_);
 if(queue_)clReleaseCommandQueue(queue_);
 runtime_.reset();ctx_=nullptr;program_=nullptr;
}
void OpenClSgm::buffer(cl_mem& b,size_t n){cl_int e;b=clCreateBuffer(ctx_,CL_MEM_READ_WRITE,n,nullptr,&e);check(e,"buffer allocation");bytes_+=n;}
void OpenClSgm::launch(cl_kernel k,size_t count,size_t wg,int kind){
 size_t global=(count+wg-1)/wg*wg;auto t=Clock::now();
 cl_event pred=(!omit_inorder_wait_&&!events_.empty())?events_.back().first:nullptr;
 if(track_events_){cl_event event{};check(clEnqueueNDRangeKernel(active_q_,k,1,nullptr,&global,&wg,pred?1:0,pred?&pred:nullptr,&event),"launch");events_.push_back({event,kind});}
 else{check(clEnqueueNDRangeKernel(active_q_,k,1,nullptr,&global,&wg,0,nullptr,nullptr),"launch");}
 metrics_.enqueue_ms+=elapsed(t);++metrics_.launches;
}
OpenClSgm::SgmEnvPlan OpenClSgm::make_sgm_plan(int default_wg)const{
 SgmEnvPlan p;
 p.host_opt=env_int("SGBM_SGM_HOST_OPT",SGM_CL_DEFAULT_HOST_OPT);
 p.light_events=env_int("SGBM_CL_LIGHT_EVENTS",0);
 p.profile=env_profile_enabled()?1:0;
 p.omit_bt_scratch=env_int("SGBM_OMIT_BT_SCRATCH",SGM_CL_DEFAULT_OMIT_BT_SCRATCH);
 p.bidir_h=env_int("SGBM_SGM_BIDIR_H",SGM_CL_DEFAULT_BIDIR_H);
 p.coal_cfg=env_int("SGBM_SGM_COALESCED_SUB8",SGM_CL_DEFAULT_COALESCED_SUB8);
 p.prefetch_c=env_int("SGBM_SGM_PREFETCH_C",0);
 p.exp_trans_c=env_int("SGBM_SGM_EXP_TRANSPOSE_C",0);
 p.fuse_wta=env_int("SGBM_SGM_FUSE_WTA",SGM_CL_DEFAULT_FUSE_WTA);
 p.want_rmin=env_int("SGBM_SGM_ROLLING_MIN",SGM_CL_DEFAULT_ROLLING_MIN);
 p.min_wgs_per_cu=env_int("SGBM_FUSE_MIN_WGS_PER_CU",6);
 p.sub_v_explicit=(std::getenv("SGBM_SGM_SUB_WG")!=nullptr)||(std::getenv("SGBM_SGM_SUB_WG_V")!=nullptr);
 const int base_mode=env_int("SGBM_SGM_MODE",SGM_CL_DEFAULT_MODE);
 const int base_wg=env_int("SGBM_SGM_WG",default_wg);
 p.wg_bidir=env_int("SGBM_SGM_WG_H0",env_int("SGBM_SGM_WG",std::max(16,default_wg)));
 static constexpr const char* m_env[3]={"SGBM_SGM_MODE_H0","SGBM_SGM_MODE_H1","SGBM_SGM_MODE_V"};
 static constexpr const char* w_env[3]={"SGBM_SGM_WG_H0","SGBM_SGM_WG_H1","SGBM_SGM_WG_V"};
 static constexpr const char* s_env[3]={"SGBM_SGM_SUB_WG_H0","SGBM_SGM_SUB_WG_H1","SGBM_SGM_SUB_WG_V"};
 for(int d=0;d<3;++d){
  p.mode_d[d]=env_int(m_env[d],base_mode);
  p.wg_d[d]=env_int(w_env[d],base_wg);
  const int def_sub=SGM_CL_DEFAULT_SUB_WG?SGM_CL_DEFAULT_SUB_WG:std::min(p.wg_d[d],16);
  const int base_sub=env_int("SGBM_SGM_SUB_WG",def_sub);
  p.sub_d[d]=env_int(s_env[d],base_sub);
 }
 p.ai1_bt_vec4=env_int("AI1_BT_VEC4",0);
 p.ai1_block_vec4=env_int("AI1_BLOCK_VEC4",0);
 p.ai1_wta_top4=env_int("AI1_WTA_TOP4",0);
 p.ai1_bt_h_fused=env_int("AI1_BT_H_FUSED",0);
 p.ai1_bt_local8=env_int("AI1_BT_BLOCK_LOCAL8",0);
 p.ai1_bt_reg_x=env_int("AI1_BT_BLOCK_REGISTER_X",1);
 p.ai1_slide_x=env_int("AI1_BLOCK_SLIDE_X",1);
 p.ai1_slide_y=env_int("AI1_BLOCK_SLIDE_Y",1);
 p.ai1_wta_coop=env_int("AI1_WTA_COOP_LANES",0);
 return p;
}
int OpenClSgm::resolve_fusion_strategy(const SgmEnvPlan& plan,bool full,bool narrow,int D,int K,int p2,int paths,bool can_grp,int& out_sub_wg)const{
 out_sub_wg=(plan.sub_d[2]==16)?16:8;
 if(plan.fuse_wta<=0||!full||D!=128||paths!=3)return 0;
 const bool safe_key=(3LL*(63LL*K*K+p2)<(1LL<<24));
 if(!safe_key)return 0;
 if(plan.fuse_wta==1)return 1;
 if(plan.fuse_wta==2)return can_grp?2:0;
 // A3 (plan.fuse_wta == 3): Resource-aware hybrid between A1 (full local fusion), A2 (1-barrier group reduction + slim WTA), and A0 (standalone WTA).
 if(!narrow){
  out_sub_wg=8;
  if(can_grp&&kinfo_grp8_32_.private_mem==0&&dev_local_mem_>=size_t(std::max(1,plan.min_wgs_per_cu))*kinfo_grp8_32_.local_mem)return 2;
  if(kinfo_wta8_32_.private_mem==0&&dev_local_mem_>=size_t(std::max(1,plan.min_wgs_per_cu))*kinfo_wta8_32_.local_mem)return 1;
  return 0;
 }
 const bool prefer_sub16=(plan.sub_d[2]==16)||(!plan.sub_v_explicit&&kinfo_wta16_16_.pref_multiple>=16&&plan.wg_d[2]>=16);
 const auto& cand=prefer_sub16?kinfo_wta16_16_:kinfo_wta8_16_;
 const auto& alt=prefer_sub16?kinfo_wta8_16_:kinfo_wta16_16_;
 const size_t min_wgs=size_t(std::max(1,plan.min_wgs_per_cu));
 if(cand.private_mem==0&&dev_local_mem_>=min_wgs*cand.local_mem){
  out_sub_wg=prefer_sub16?16:8;
  return 1;
 }
 if(alt.private_mem==0&&dev_local_mem_>=min_wgs*alt.local_mem){
  out_sub_wg=prefer_sub16?8:16;
  return 1;
 }
 if(can_grp){
  out_sub_wg=(plan.sub_d[2]==16)?16:8;
  const auto& gk=(out_sub_wg==16)?kinfo_grp16_16_:kinfo_grp8_16_;
  if(gk.private_mem==0)return 2;
 }
 return 0;
}
void OpenClSgm::dispatch_sgm_direction(const SgmEnvPlan& plan,bool narrow,cl_mem cost_buf,cl_mem sum_buf,cl_mem rolling_buf,int N,int rows_h,int D,int dir,int start,int stop,int p1,int p2,bool debug,bool carry,bool save_rolling){
 const int coal_sub8=(plan.coal_cfg==1)||(plan.coal_cfg==2&&(dir==2||plan.bidir_h!=0));
 const int c_flags=(plan.prefetch_c==1?2:(plan.prefetch_c==2?4:0))|((dir==2&&plan.exp_trans_c&&cost_t_!=nullptr)?1:0);
 if(plan.bidir_h&&D==128&&start==0&&stop==N&&(dir==0||dir==1)){
  if(dir==1)return;
  const int wg=plan.wg_bidir;
  if(wg<16||wg>64||(wg&(wg-1)))throw std::invalid_argument("SGBM_SGM_BIDIR_H requires WG in {16,32,64}");
  const bool use_coal=(coal_sub8||c_flags);
  cl_kernel k=use_coal?(narrow?pathBidirCoalH16_:pathBidirCoalH32_):(narrow?pathBidirH16_:pathBidirH32_);
  const int fl=c_flags&~1;
  if(plan.host_opt){
   auto& bc=bidir_cache_;
   const bool rebind=(bc.k!=k||bc.cost!=cost_buf||bc.sum!=sum_buf||bc.dbgL!=dbgL_||bc.dbgMin!=dbgMin_||bc.N!=N||bc.p1!=p1||bc.p2!=p2||bc.debug!=int(debug)||(use_coal&&bc.flags!=fl));
   if(rebind){
    arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,dbgL_);arg(k,3,dbgMin_);
    arg(k,4,N);arg(k,6,p1);arg(k,7,p2);arg(k,8,int(debug));if(use_coal)arg(k,10,fl);
    bc.k=k;bc.cost=cost_buf;bc.sum=sum_buf;bc.dbgL=dbgL_;bc.dbgMin=dbgMin_;bc.N=N;bc.p1=p1;bc.p2=p2;bc.debug=int(debug);bc.flags=fl;bc.rows_h=-1;
   }
   if(bc.rows_h!=rows_h){arg(k,5,rows_h);arg(k,9,rows_h);bc.rows_h=rows_h;}
  }else{
   arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,dbgL_);arg(k,3,dbgMin_);
   arg(k,4,N);arg(k,5,rows_h);arg(k,6,p1);arg(k,7,p2);arg(k,8,int(debug));arg(k,9,rows_h);
   if(use_coal)arg(k,10,fl);
  }
  launch(k,size_t(rows_h)*16,wg,4);
  return;
 }
 const int mode=plan.mode_d[dir];
 const int wg=plan.wg_d[dir];
 validate_pow2_wg(wg,"SGM WG");
 const int lines=(dir==2)?N:rows_h;
 if(mode==0){
  require_mem(rolling_buf,"path16/path32 rolling");
  cl_kernel k=narrow?path16_:path32_;
  arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,rolling_buf);arg(k,3,dbgL_);arg(k,4,dbgMin_);
  arg(k,5,N);arg(k,6,rows_h);arg(k,7,D);arg(k,8,dir);arg(k,9,start);arg(k,10,stop);
  arg(k,11,p1);arg(k,12,p2);arg(k,13,int(debug));arg(k,14,int(carry));
  launch(k,size_t(lines)*wg,wg,4+dir);
 }else if(mode==1){
  if(carry||save_rolling)require_mem(rolling_buf,"path_red rolling");
  cl_mem eff_roll=rolling_buf?rolling_buf:rolling_;
  require_mem(eff_roll,"path_red placeholder rolling");
  cl_kernel k=narrow?pathRed16_:pathRed32_;
  arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,eff_roll);arg(k,3,dbgL_);arg(k,4,dbgMin_);
  arg(k,5,N);arg(k,6,rows_h);arg(k,7,D);arg(k,8,dir);arg(k,9,start);arg(k,10,stop);
  arg(k,11,p1);arg(k,12,p2);arg(k,13,int(debug));arg(k,14,int(carry));arg(k,15,int(save_rolling));
  launch(k,size_t(lines)*wg,wg,4+dir);
 }else if(mode==2||mode==3){
  if(carry||save_rolling)require_mem(rolling_buf,"path_wi rolling");
  cl_mem eff_roll=rolling_buf?rolling_buf:rolling_;
  require_mem(eff_roll,"path_wi placeholder rolling");
  const bool use_vec=(mode==3&&D==128);
  cl_kernel k=use_vec?(narrow?pathWiVec16_:pathWiVec32_):(narrow?pathWiScalar16_:pathWiScalar32_);
  arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,eff_roll);arg(k,3,dbgL_);arg(k,4,dbgMin_);
  arg(k,5,N);arg(k,6,rows_h);arg(k,7,D);arg(k,8,dir);arg(k,9,start);arg(k,10,stop);
  arg(k,11,p1);arg(k,12,p2);arg(k,13,int(debug));arg(k,14,int(carry));arg(k,15,int(save_rolling));arg(k,16,lines);
  launch(k,size_t(lines),wg,4+dir);
 }else if(mode==4){
  const int sub_wg=plan.sub_d[dir];
  if(sub_wg!=4&&sub_wg!=8&&sub_wg!=16&&sub_wg!=32)throw std::invalid_argument("invalid SGBM_SGM_SUB_WG: "+std::to_string(sub_wg));
  if(wg<sub_wg||wg>128||(wg%sub_wg)!=0)throw std::invalid_argument("SGBM_SGM_WG must be in [sub_wg,128] and divisible by sub_wg");
  if(carry||save_rolling)require_mem(rolling_buf,"path_sub rolling");
  cl_mem eff_roll=rolling_buf?rolling_buf:rolling_;
  require_mem(eff_roll,"path_sub placeholder rolling");
  if(D!=128){
   cl_kernel k=narrow?pathRed16_:pathRed32_;
   arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,eff_roll);arg(k,3,dbgL_);arg(k,4,dbgMin_);
   arg(k,5,N);arg(k,6,rows_h);arg(k,7,D);arg(k,8,dir);arg(k,9,start);arg(k,10,stop);
   arg(k,11,p1);arg(k,12,p2);arg(k,13,int(debug));arg(k,14,int(carry));arg(k,15,int(save_rolling));
   launch(k,size_t(lines)*sub_wg,sub_wg,4+dir);
   return;
  }
  const int use_rmin=(dir==2&&rolling_min_!=nullptr)?plan.want_rmin:0;
  cl_mem rmin_buf=rolling_min_?rolling_min_:eff_roll;
  const bool use_coal=(sub_wg==8&&(coal_sub8||c_flags));
  if(use_coal&&dir==2&&(c_flags&1)&&start==0){
   cl_kernel tk=narrow?transposeCost16_:transposeCost32_;
   arg(tk,0,cost_buf);arg(tk,1,cost_t_);arg(tk,2,N);arg(tk,3,rows_h);arg(tk,4,D);
   launch(tk,size_t(rows_h)*N*8,64,15);
   metrics_.device_copy_bytes+=size_t(rows_h)*N*D*(narrow?2:4);
   ++metrics_.device_copies;
  }
  cl_mem eff_cost=(use_coal&&dir==2&&(c_flags&1))?cost_t_:cost_buf;
  cl_kernel k=nullptr;
  if(use_coal)k=narrow?pathSub8Coal16_:pathSub8Coal32_;
  else if(narrow)k=(sub_wg==4)?pathSub4_16_:(sub_wg==8)?pathSub8_16_:(sub_wg==16)?pathSub16_16_:pathSub32_16_;
  else           k=(sub_wg==4)?pathSub4_32_:(sub_wg==8)?pathSub8_32_:(sub_wg==16)?pathSub16_32_:pathSub32_32_;
  if(plan.host_opt){
   auto& sc=sub_cache_;
   const bool rebind=(sc.k!=k||sc.cost!=eff_cost||sc.sum!=sum_buf||sc.rmin!=rmin_buf||sc.dbgL!=dbgL_||sc.dbgMin!=dbgMin_||sc.N!=N||sc.p1!=p1||sc.p2!=p2||sc.debug!=int(debug));
   if(rebind){
    arg(k,0,eff_cost);arg(k,1,sum_buf);arg(k,2,eff_roll);arg(k,3,rmin_buf);arg(k,4,dbgL_);arg(k,5,dbgMin_);
    arg(k,6,N);arg(k,11,p1);arg(k,12,p2);arg(k,13,int(debug));
    sc={};sc.k=k;sc.cost=eff_cost;sc.sum=sum_buf;sc.roll=eff_roll;sc.rmin=rmin_buf;sc.dbgL=dbgL_;sc.dbgMin=dbgMin_;sc.N=N;sc.p1=p1;sc.p2=p2;sc.debug=int(debug);
   }
   if(sc.roll!=eff_roll){arg(k,2,eff_roll);sc.roll=eff_roll;}
   if(sc.rows_h!=rows_h){arg(k,7,rows_h);sc.rows_h=rows_h;}
   if(sc.dir!=dir){arg(k,8,dir);sc.dir=dir;}
   if(sc.start!=start){arg(k,9,start);sc.start=start;}
   if(sc.stop!=stop){arg(k,10,stop);sc.stop=stop;}
   if(sc.carry!=int(carry)){arg(k,14,int(carry));sc.carry=int(carry);}
   if(sc.save_roll!=int(save_rolling)){arg(k,15,int(save_rolling));sc.save_roll=int(save_rolling);}
   if(sc.lines!=lines){arg(k,16,lines);sc.lines=lines;}
   if(sc.use_rmin!=use_rmin){arg(k,17,use_rmin);sc.use_rmin=use_rmin;}
   if(use_coal&&sc.flags!=c_flags){arg(k,18,c_flags);sc.flags=c_flags;}
  }else{
   arg(k,0,eff_cost);arg(k,1,sum_buf);arg(k,2,eff_roll);arg(k,3,rmin_buf);arg(k,4,dbgL_);arg(k,5,dbgMin_);
   arg(k,6,N);arg(k,7,rows_h);arg(k,8,dir);arg(k,9,start);arg(k,10,stop);
   arg(k,11,p1);arg(k,12,p2);arg(k,13,int(debug));arg(k,14,int(carry));arg(k,15,int(save_rolling));arg(k,16,lines);arg(k,17,use_rmin);
   if(use_coal)arg(k,18,c_flags);
  }
  launch(k,size_t(lines)*sub_wg,wg,4+dir);
 }else{
  throw std::invalid_argument("unsupported SGBM_SGM_MODE: "+std::to_string(mode));
 }
}
void OpenClSgm::fill_wta_borders(size_t pixels,int mind,bool diag_wta){
 const cl_short invalid_q4=static_cast<cl_short>((mind-1)*16);
 auto do_fill=[&](cl_mem dst){
  auto tic=Clock::now();
  cl_event pred=(!omit_inorder_wait_&&!events_.empty())?events_.back().first:nullptr;
  if(track_events_){cl_event ev{};check(clEnqueueFillBuffer(active_q_,dst,&invalid_q4,sizeof(invalid_q4),0,2*pixels,pred?1:0,pred?&pred:nullptr,&ev),"wta border fill");events_.push_back({ev,7});}
  else{check(clEnqueueFillBuffer(active_q_,dst,&invalid_q4,sizeof(invalid_q4),0,2*pixels,0,nullptr,nullptr),"wta border fill");}
  metrics_.enqueue_ms+=elapsed(tic);
 };
 do_fill(out_);if(diag_wta)do_fill(dbgWta_);
}
void OpenClSgm::dispatch_sgm_ud_wta(const SgmEnvPlan& plan,bool narrow,int sub_wg_sel,bool inline_border,cl_mem cost_buf,cl_mem sum_buf,cl_mem rolling_buf,int W,int N,int rows_h,int x0,int mind,int uniqueness,int rowBase,int start,int stop,int p1,int p2,bool debug,bool diag_wta,bool carry,bool save_rolling){
 require_mem(rolling_buf,"path_ud_wta rolling");
 const int wg_req=plan.wg_d[2];
 validate_pow2_wg(wg_req,"SGM WG_V");
 const int flags=(plan.prefetch_c==1?2:(plan.prefetch_c==2?4:0))|(inline_border?8:0);
 const int use_rmin=(rolling_min_!=nullptr)?plan.want_rmin:0;
 cl_mem rmin_buf=rolling_min_?rolling_min_:rolling_buf;
 cl_kernel k=nullptr;int sub_wg=8,wg=16;
 if(!narrow){
  k=pathUdWta8_32_;sub_wg=8;wg=std::max(8,std::min(wg_req,64));
 }else if(sub_wg_sel==16){
  k=pathUdWta16_16_;sub_wg=16;wg=std::max(16,std::min(wg_req,128));
 }else{
  k=pathUdWta8_16_;sub_wg=8;wg=std::max(8,std::min(wg_req,128));
 }
 if(plan.host_opt){
  auto& uc=udwta_cache_;
  const bool rebind=(uc.k!=k||uc.cost!=cost_buf||uc.sum!=sum_buf||uc.roll!=rolling_buf||uc.rmin!=rmin_buf||uc.out!=out_||uc.rawOut!=dbgWta_||uc.dbgL!=dbgL_||uc.dbgMin!=dbgMin_||uc.W!=W||uc.N!=N||uc.x0!=x0||uc.mind!=mind||uc.uniq!=uniqueness||uc.p1!=p1||uc.p2!=p2||uc.debug!=int(debug)||uc.diag_wta!=int(diag_wta)||uc.use_rmin!=use_rmin||uc.flags!=flags);
  if(rebind){
   arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,rolling_buf);arg(k,3,rmin_buf);
   arg(k,4,out_);arg(k,5,dbgWta_);arg(k,6,dbgL_);arg(k,7,dbgMin_);
   arg(k,8,W);arg(k,9,N);arg(k,11,x0);arg(k,12,mind);arg(k,13,uniqueness);
   arg(k,17,p1);arg(k,18,p2);arg(k,19,int(debug));arg(k,20,int(diag_wta));arg(k,23,use_rmin);arg(k,24,flags);
   uc={};uc.k=k;uc.cost=cost_buf;uc.sum=sum_buf;uc.roll=rolling_buf;uc.rmin=rmin_buf;uc.out=out_;uc.rawOut=dbgWta_;uc.dbgL=dbgL_;uc.dbgMin=dbgMin_;
   uc.W=W;uc.N=N;uc.x0=x0;uc.mind=mind;uc.uniq=uniqueness;uc.p1=p1;uc.p2=p2;uc.debug=int(debug);uc.diag_wta=int(diag_wta);uc.use_rmin=use_rmin;uc.flags=flags;
  }
  if(uc.rows_h!=rows_h){arg(k,10,rows_h);uc.rows_h=rows_h;}
  if(uc.rowBase!=rowBase){arg(k,14,rowBase);uc.rowBase=rowBase;}
  if(uc.start!=start){arg(k,15,start);uc.start=start;}
  if(uc.stop!=stop){arg(k,16,stop);uc.stop=stop;}
  if(uc.carry!=int(carry)){arg(k,21,int(carry));uc.carry=int(carry);}
  if(uc.save_roll!=int(save_rolling)){arg(k,22,int(save_rolling));uc.save_roll=int(save_rolling);}
 }else{
  arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,rolling_buf);arg(k,3,rmin_buf);
  arg(k,4,out_);arg(k,5,dbgWta_);arg(k,6,dbgL_);arg(k,7,dbgMin_);
  arg(k,8,W);arg(k,9,N);arg(k,10,rows_h);arg(k,11,x0);arg(k,12,mind);arg(k,13,uniqueness);arg(k,14,rowBase);
  arg(k,15,start);arg(k,16,stop);arg(k,17,p1);arg(k,18,p2);arg(k,19,int(debug));arg(k,20,int(diag_wta));
  arg(k,21,int(carry));arg(k,22,int(save_rolling));arg(k,23,use_rmin);arg(k,24,flags);
 }
 launch(k,size_t(N)*sub_wg,wg,6);
}
void OpenClSgm::dispatch_sgm_ud_grp(const SgmEnvPlan& plan,bool narrow,int sub_wg_sel,cl_mem cost_buf,cl_mem sum_buf,cl_mem rolling_buf,cl_mem grp_buf,int N,int rows_h,int start,int stop,int p1,int p2,bool debug,bool carry,bool save_rolling){
 require_mem(rolling_buf,"path_ud_grp rolling");
 require_mem(grp_buf,"path_ud_grp scratch");
 const int wg_req=plan.wg_d[2];
 validate_pow2_wg(wg_req,"SGM WG_V");
 const int flags=(plan.prefetch_c==1?2:(plan.prefetch_c==2?4:0));
 const int use_rmin=(rolling_min_!=nullptr)?plan.want_rmin:0;
 cl_mem rmin_buf=rolling_min_?rolling_min_:rolling_buf;
 cl_kernel k=nullptr;int sub_wg=8,wg=16;
 if(!narrow){
  k=pathUdGrp8_32_;sub_wg=8;wg=std::max(8,std::min(wg_req,64));
 }else if(sub_wg_sel==16){
  k=pathUdGrp16_16_;sub_wg=16;wg=std::max(16,std::min(wg_req,128));
 }else{
  k=pathUdGrp8_16_;sub_wg=8;wg=std::max(8,std::min(wg_req,128));
 }
 if(plan.host_opt){
  auto& gc=udgrp_cache_;
  const bool rebind=(gc.k!=k||gc.cost!=cost_buf||gc.sum!=sum_buf||gc.roll!=rolling_buf||gc.rmin!=rmin_buf||gc.grp!=grp_buf||gc.dbgL!=dbgL_||gc.dbgMin!=dbgMin_||gc.N!=N||gc.p1!=p1||gc.p2!=p2||gc.debug!=int(debug)||gc.use_rmin!=use_rmin||gc.flags!=flags);
  if(rebind){
   arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,rolling_buf);arg(k,3,rmin_buf);
   arg(k,4,grp_buf);arg(k,5,dbgL_);arg(k,6,dbgMin_);
   arg(k,7,N);arg(k,11,p1);arg(k,12,p2);arg(k,13,int(debug));arg(k,16,use_rmin);arg(k,17,flags);
   gc={};gc.k=k;gc.cost=cost_buf;gc.sum=sum_buf;gc.roll=rolling_buf;gc.rmin=rmin_buf;gc.grp=grp_buf;gc.dbgL=dbgL_;gc.dbgMin=dbgMin_;
   gc.N=N;gc.p1=p1;gc.p2=p2;gc.debug=int(debug);gc.use_rmin=use_rmin;gc.flags=flags;
  }
  if(gc.rows_h!=rows_h){arg(k,8,rows_h);gc.rows_h=rows_h;}
  if(gc.start!=start){arg(k,9,start);gc.start=start;}
  if(gc.stop!=stop){arg(k,10,stop);gc.stop=stop;}
  if(gc.carry!=int(carry)){arg(k,14,int(carry));gc.carry=int(carry);}
  if(gc.save_roll!=int(save_rolling)){arg(k,15,int(save_rolling));gc.save_roll=int(save_rolling);}
 }else{
  arg(k,0,cost_buf);arg(k,1,sum_buf);arg(k,2,rolling_buf);arg(k,3,rmin_buf);
  arg(k,4,grp_buf);arg(k,5,dbgL_);arg(k,6,dbgMin_);
  arg(k,7,N);arg(k,8,rows_h);arg(k,9,start);arg(k,10,stop);
  arg(k,11,p1);arg(k,12,p2);arg(k,13,int(debug));arg(k,14,int(carry));arg(k,15,int(save_rolling));arg(k,16,use_rmin);arg(k,17,flags);
 }
 launch(k,size_t(N)*sub_wg,wg,6);
}
void OpenClSgm::dispatch_wta_slim(const SgmEnvPlan& plan,bool narrow,int grp_lanes,cl_mem grp_buf,int W,int N,int x0,int mind,int uniqueness,int tileRows,int rowBase,bool diag_wta,int wta_wg){
 require_mem(grp_buf,"wta_slim scratch");
 cl_kernel k=narrow?wtaSlim16_:wtaSlim32_;
 const int eff_lanes=narrow?((grp_lanes==16)?16:8):8;
 if(plan.host_opt){
  auto& wc=wtaslim_cache_;
  const bool rebind=(wc.k!=k||wc.grp!=grp_buf||wc.out!=out_||wc.rawOut!=dbgWta_||wc.W!=W||wc.N!=N||wc.x0!=x0||wc.mind!=mind||wc.uniq!=uniqueness||wc.diag_wta!=int(diag_wta)||wc.grp_lanes!=eff_lanes);
  if(rebind){
   arg(k,0,grp_buf);arg(k,1,out_);arg(k,2,dbgWta_);arg(k,3,W);arg(k,4,N);arg(k,5,x0);arg(k,6,mind);arg(k,7,uniqueness);arg(k,10,int(diag_wta));arg(k,11,eff_lanes);
   wc={};wc.k=k;wc.grp=grp_buf;wc.out=out_;wc.rawOut=dbgWta_;wc.W=W;wc.N=N;wc.x0=x0;wc.mind=mind;wc.uniq=uniqueness;wc.diag_wta=int(diag_wta);wc.grp_lanes=eff_lanes;
  }
  if(wc.tileRows!=tileRows){arg(k,8,tileRows);wc.tileRows=tileRows;}
  if(wc.rowBase!=rowBase){arg(k,9,rowBase);wc.rowBase=rowBase;}
 }else{
  arg(k,0,grp_buf);arg(k,1,out_);arg(k,2,dbgWta_);arg(k,3,W);arg(k,4,N);arg(k,5,x0);arg(k,6,mind);arg(k,7,uniqueness);arg(k,8,tileRows);arg(k,9,rowBase);arg(k,10,int(diag_wta));arg(k,11,eff_lanes);
 }
 launch(k,size_t(tileRows)*W,wta_wg,7);
}
void OpenClSgm::read(cl_mem b,void* dst,size_t n,bool measured){
 cl_event ev{};auto t=Clock::now();
 cl_event pred=(!omit_inorder_wait_&&!events_.empty())?events_.back().first:nullptr;
 check(clEnqueueReadBuffer(active_q_,b,CL_FALSE,0,n,dst,pred?1:0,pred?&pred:nullptr,&ev),"read");
 metrics_.enqueue_ms+=elapsed(t);
 if(track_events_){events_.push_back({ev,measured?3:9});}
 else{if(last_sync_event_)clReleaseEvent(last_sync_event_);last_sync_event_=ev;}
 if(measured){metrics_.d2h_bytes+=n;++metrics_.reads;}
}
void OpenClSgm::wait(){
 auto t=Clock::now();
 if(track_events_){if(!events_.empty())check(clWaitForEvents(1,&events_.back().first),"wait");}
 else if(last_sync_event_){check(clWaitForEvents(1,&last_sync_event_),"wait");clReleaseEvent(last_sync_event_);last_sync_event_=nullptr;}
 else{check(clFinish(active_q_),"finish");}
 metrics_.wait_ms+=elapsed(t);++metrics_.waits;
}
ClMetrics OpenClSgm::run_feature_generation(const uint8_t *left,const uint8_t *right,int W,int H,int cap,
                                              std::vector<uint8_t>& natural,std::vector<uint8_t>& reversed){
 ErrorDrain call_drain(*this);
 if(active_q_&&active_q_!=queue_)check(clFinish(active_q_),"queue switch finish");active_q_=queue_;track_events_=true;omit_inorder_wait_=false;
 const size_t pixels=size_t(W)*H,bytes=6*pixels;
 if(W<=0||H<=0||cap<1||cap>63)throw std::invalid_argument("invalid feature dimensions/cap");
 if(!events_.empty())profile();
 metrics_={};metrics_.events_profiled=true;
 if(key_!="features,"+std::to_string(W)+","+std::to_string(H)){
  clear();buffer(a_,pixels);buffer(b_,pixels);buffer(feature_a_,bytes);buffer(feature_b_,bytes);key_="features,"+std::to_string(W)+","+std::to_string(H);
 }
 metrics_.device_bytes=bytes_;
 auto upload=[&](cl_mem b,const uint8_t*p){cl_event e;check(clEnqueueWriteBuffer(queue_,b,CL_FALSE,0,pixels,p,0,nullptr,&e),"feature source upload");events_.push_back({e,0});metrics_.h2d_bytes+=pixels;++metrics_.writes;};
 upload(a_,left);upload(b_,right);
 auto launch_features=[&](cl_mem src,cl_mem dst){arg(feature_center_,0,src);arg(feature_center_,1,dst);arg(feature_center_,2,W);arg(feature_center_,3,H);arg(feature_center_,4,cap);launch(feature_center_,pixels,256,12);arg(feature_bounds_,0,dst);arg(feature_bounds_,1,W);arg(feature_bounds_,2,H);launch(feature_bounds_,pixels,256,13);};
 launch_features(a_,feature_a_);launch_features(b_,feature_b_);
 natural.resize(bytes);reversed.resize(bytes);
 auto read_diag=[&](cl_mem b,void*p){cl_event e;check(clEnqueueReadBuffer(queue_,b,CL_FALSE,0,bytes,p,0,nullptr,&e),"feature debug read");events_.push_back({e,9});};
 read_diag(feature_a_,natural.data());read_diag(feature_b_,reversed.data());wait();profile();return metrics_;
}
ClMetrics OpenClSgm::prepare_device_features(const uint8_t*left,const uint8_t*right,int W,int H,int cap){
 ErrorDrain call_drain(*this);
 if(active_q_&&active_q_!=queue_)check(clFinish(active_q_),"queue switch finish");active_q_=queue_;track_events_=true;omit_inorder_wait_=false;
 const size_t pixels=size_t(W)*H,bytes=6*pixels;if(!events_.empty())profile();metrics_={};metrics_.events_profiled=true;
 if(key_!="feature_resident,"+std::to_string(W)+","+std::to_string(H)){
  clear();buffer(a_,pixels);buffer(b_,pixels);buffer(feature_a_,bytes);buffer(feature_b_,bytes);key_="feature_resident,"+std::to_string(W)+","+std::to_string(H);
 }
 metrics_.device_bytes=bytes_;
 auto upload=[&](cl_mem b,const uint8_t*p){cl_event e;check(clEnqueueWriteBuffer(queue_,b,CL_FALSE,0,pixels,p,0,nullptr,&e),"raw image upload");events_.push_back({e,0});metrics_.h2d_bytes+=pixels;++metrics_.writes;};upload(a_,left);upload(b_,right);
 for(auto srcdst:{std::pair<cl_mem,cl_mem>{a_,feature_a_},{b_,feature_b_}}){arg(feature_center_,0,srcdst.first);arg(feature_center_,1,srcdst.second);arg(feature_center_,2,W);arg(feature_center_,3,H);arg(feature_center_,4,cap);launch(feature_center_,pixels,256,12);arg(feature_bounds_,0,srcdst.second);arg(feature_bounds_,1,W);arg(feature_bounds_,2,H);launch(feature_bounds_,pixels,256,13);}
 wait();profile();resident_features_=true;return metrics_;
}
ClMetrics OpenClSgm::run_with_gpu_features(const uint8_t*left,const uint8_t*right,int W,int H,
 const CustomSgbmConfig&c,bool narrow,cv::Mat&disp,SgmDebug*debug,SgmDiagnostics*diag){
 ErrorDrain call_drain(*this);
 const int D=c.disparities,K=c.block_size,r=K/2,x0=std::max(0,c.minimum_disparity+D-1),N=std::min(W,W+c.minimum_disparity)-x0,rows=H+2*r;
 const int requestedTile=c.streaming_tile;
 const int streamTile=std::min(H,requestedTile);const bool streaming=streamTile>0;
 const bool streamRing=c.streaming_ring;
 const size_t count=size_t(H)*N*D,halo=size_t(rows)*N*D,pixels=size_t(W)*H,sz=narrow?2:4;
 const bool full=c.kernel==SgmKernel::OpenClSgmWtaGpuFeatures||c.kernel==SgmKernel::OpenClSgmStreaming;
 const SgmEnvPlan plan=make_sgm_plan(c.cl_sgm_wg);
 const bool want_track=plan.host_opt?((plan.profile!=0&&plan.light_events==0)||debug!=nullptr):true;
 cl_command_queue next_q=want_track?queue_:queue_fast_;
 if(active_q_&&active_q_!=next_q)check(clFinish(active_q_),"queue switch finish");
 active_q_=next_q;track_events_=want_track;omit_inorder_wait_=(plan.host_opt!=0);
 const int wg=c.cl_work_group,layout=c.cl_layout;
 const bool useBtVec4=(plan.ai1_bt_vec4==1)&&(D%4==0);
 const bool useBlockVec4=(plan.ai1_block_vec4==1)&&(D%4==0);
 const bool useWtaTop4=(plan.ai1_wta_top4==1);
 const bool useBtHfused=(plan.ai1_bt_h_fused==1);
 const bool useBtHlocal=(plan.ai1_bt_local8==1)&&(wg==16)&&(r==2);
 const int registerFusionX=((plan.ai1_bt_reg_x==4||plan.ai1_bt_reg_x==8||plan.ai1_bt_reg_x==16)&&r==2)?plan.ai1_bt_reg_x:1;
 const bool useBtBlockFusion=streaming&&(useBtHfused||useBtHlocal||registerFusionX>1);
 const int slideX=std::max(1,plan.ai1_slide_x);
 const int slideY=std::max(1,plan.ai1_slide_y);
 const int coopLanes=(plan.ai1_wta_coop==4||plan.ai1_wta_coop==8||plan.ai1_wta_coop==16)?plan.ai1_wta_coop:0;

 // Exact consumer-driven bt_scratch_ lifetime resolution BEFORE buffer allocation:
 int fuse_sub_wg=8;
 const int fmode_stream=streaming?resolve_fusion_strategy(plan,full,narrow,D,K,c.p2,c.paths,true,fuse_sub_wg):0;
 const bool eff_bidir_h=streaming&&(plan.bidir_h!=0)&&(D==128);
 const bool horiz_needs_scratch=!eff_bidir_h&&(plan.mode_d[0]==0||plan.mode_d[1]==0);
 const bool wta_needs_scratch=(fmode_stream==2);
 const bool can_omit_bt_scratch=streaming&&useBtBlockFusion&&!horiz_needs_scratch&&!wta_needs_scratch;
 const bool allocate_bt_scratch=!(plan.omit_bt_scratch!=0&&can_omit_bt_scratch);

 const int capN=W-D+1;const size_t capCount=size_t(H)*capN*D,capHalo=size_t(rows)*capN*D;
 const int want_rmin=plan.want_rmin;
 const int want_ct=plan.exp_trans_c;
 std::string key="gpu_features,"+std::to_string(W)+","+std::to_string(H)+","+std::to_string(D)+","+std::to_string(K)+","+std::to_string(sz)+","+std::to_string(debug!=nullptr)+","+std::to_string(diag!=nullptr)+",tile="+std::to_string(streamTile)+",ring="+std::to_string(streamRing)+",rmin="+std::to_string(want_rmin!=0)+",ct="+std::to_string(want_ct!=0)+",bts="+std::to_string(allocate_bt_scratch);
 if(key_!=key){
  clear();buffer(a_,pixels);buffer(b_,pixels);buffer(feature_a_,6*pixels);buffer(feature_b_,6*pixels);
  if(streaming){
   const size_t tileRows=std::min(H,streamTile),tileHaloRows=tileRows+2*r;
   if(allocate_bt_scratch)buffer(bt_scratch_,tileHaloRows*size_t(capN)*D);
   buffer(horizontal_,2*tileHaloRows*size_t(capN)*D);
   buffer(cost_,tileRows*size_t(N)*D*sz);
   if(want_ct)buffer(cost_t_,tileRows*size_t(N)*D*sz);
#if !SGM_V15_REUSE_HORIZONTAL_S
   buffer(sum_,tileRows*size_t(N)*D*sz);
#else
   if(!narrow)buffer(sum_,tileRows*size_t(N)*D*sz);
#endif
   buffer(rolling_,size_t(std::max<int>(tileRows,N))*D*sz);
   if(want_rmin)buffer(rolling_min_,size_t(std::max<int>(tileRows,std::max(N,capN)))*sizeof(cl_int));
   if(streamRing)buffer(haloRing_,size_t(2*r)*N*D*sizeof(cl_ushort));
  }else{
   buffer(bt_scratch_,capHalo);buffer(horizontal_,2*capHalo);buffer(cost_,capCount*sz);
   if(want_ct)buffer(cost_t_,capCount*sz);
#if !SGM_V15_REUSE_HORIZONTAL_S
   buffer(sum_,capCount*sz);
#else
   if(!narrow)buffer(sum_,capCount*sz);
#endif
#if !SGBM_V14_REUSE_BT_SCRATCH
   buffer(rolling_,size_t(std::max(H,capN))*D*sz);
#endif
  }
  buffer(out_,2*pixels);buffer(dbgWta_,(debug||diag)?2*pixels:2);
  buffer(dbgL_,debug?(streaming?3*size_t(std::min(H,streamTile))*N*D*sz:3*capCount*sz):sz);
  buffer(dbgMin_,debug?(streaming?3*size_t(std::min(H,streamTile))*N*4:3*size_t(H)*capN*4):4);
  key_=key;resident_features_=false;
  if(std::getenv("SGBM_BUFFER_TRACE")){
   std::cerr<<"buffer_trace streaming="<<streaming<<" tile="<<streamTile<<" ring="<<streamRing<<" narrow="<<narrow<<" bt_scratch_alloc="<<(bt_scratch_!=nullptr)<<" total_bytes="<<bytes_<<"\n";
  }
 }
 metrics_={};
 metrics_.device_bytes=bytes_;
 metrics_.events_profiled=track_events_;
 metrics_.bt_scratch_allocated=(bt_scratch_!=nullptr);
 metrics_.fast_queue_active=(active_q_==queue_fast_);
 metrics_.active_ring=(streaming&&streamRing)?1:0;

 const bool swapped=(left==host_right_&&right==host_left_);
 const bool reuse=SGM_V15_REUSE_GPU_FEATURES&&c.gpu_feature_frame_token!=0&&resident_features_&&swapped&&c.gpu_feature_frame_token==last_feature_frame_token_&&c.minimum_disparity!=last_feature_min_d_;
 if(std::getenv("SGBM_FEATURE_TRACE"))std::cerr<<"feature-cache token="<<c.gpu_feature_frame_token<<" last="<<last_feature_frame_token_<<" resident="<<resident_features_<<" swapped="<<swapped<<" min="<<c.minimum_disparity<<" last_min="<<last_feature_min_d_<<" reuse="<<reuse<<"\n";
 if(!reuse){
  auto upload=[&](cl_mem b,const uint8_t*p){auto tu=Clock::now();if(track_events_){cl_event e{};check(clEnqueueWriteBuffer(active_q_,b,CL_FALSE,0,pixels,p,0,nullptr,&e),"image upload");events_.push_back({e,0});}else{check(clEnqueueWriteBuffer(active_q_,b,CL_FALSE,0,pixels,p,0,nullptr,nullptr),"image upload");}metrics_.enqueue_ms+=elapsed(tu);metrics_.h2d_bytes+=pixels;++metrics_.writes;};
  upload(a_,left);upload(b_,right);host_left_=left;host_right_=right;last_feature_frame_token_=c.gpu_feature_frame_token;
  for(auto pair:{std::pair<cl_mem,cl_mem>{a_,feature_a_},{b_,feature_b_}}){arg(feature_center_,0,pair.first);arg(feature_center_,1,pair.second);arg(feature_center_,2,W);arg(feature_center_,3,H);arg(feature_center_,4,c.prefilter_cap);launch(feature_center_,pixels,256,12);arg(feature_bounds_,0,pair.second);arg(feature_bounds_,1,W);arg(feature_bounds_,2,H);launch(feature_bounds_,pixels,256,13);}
  resident_features_=true;
 }
 const bool reverse_order=reuse;cl_mem source_features=reverse_order?feature_b_:feature_a_,target_features=reverse_order?feature_a_:feature_b_;last_feature_min_d_=c.minimum_disparity;
#if SGM_V15_REUSE_HORIZONTAL_S
 cl_mem sum_buffer=(narrow?horizontal_:sum_);
#else
 cl_mem sum_buffer=sum_;
#endif
 if(streaming){
  const int fmode=fmode_stream;
  const bool inline_border=(fmode==1)&&((W-N)<=N);
  metrics_.active_fmode=fmode;
  metrics_.active_fuse_sub_wg=(fmode>0)?fuse_sub_wg:0;
  metrics_.active_bt_fusion_x=useBtBlockFusion?(useBtHfused?-1:useBtHlocal?-2:registerFusionX):1;
  metrics_.active_slide_x=(!useBtBlockFusion&&streamRing)?slideX:1;
  metrics_.active_slide_y=slideY;
  metrics_.active_wta_coop=(fmode==1)?-1:(fmode==2)?-2:(coopLanes>0)?coopLanes:(useWtaTop4?-4:0);
  metrics_.active_bidir_h=eff_bidir_h?1:0;
  metrics_.active_mode_h0=eff_bidir_h?-1:plan.mode_d[0];
  metrics_.active_mode_h1=eff_bidir_h?-1:plan.mode_d[1];
  metrics_.active_mode_v=(fmode>0)?(10+fmode):plan.mode_d[2];
  if(std::getenv("SGBM_FUSION_TRACE")||std::getenv("SGBM_CONFIG_TRACE")){
   std::ostringstream oss;
   oss<<"v23_active_config streaming=1 tile="<<streamTile<<" ring="<<streamRing<<" D="<<D<<" K="<<K<<" narrow="<<narrow
      <<" bt_scratch_alloc="<<metrics_.bt_scratch_allocated<<" device_bytes="<<bytes_
      <<" bt_fusion="<<metrics_.active_bt_fusion_x<<" slide_x="<<metrics_.active_slide_x<<" slide_y="<<metrics_.active_slide_y
      <<" bidir_h="<<metrics_.active_bidir_h<<" mode_h0="<<metrics_.active_mode_h0<<" mode_h1="<<metrics_.active_mode_h1
      <<" mode_v="<<metrics_.active_mode_v<<" fmode_req="<<plan.fuse_wta<<" fmode_eff="<<fmode<<" fuse_sub_wg="<<fuse_sub_wg
      <<" wta_mode="<<metrics_.active_wta_coop<<" host_opt="<<plan.host_opt<<" fast_q="<<metrics_.fast_queue_active<<" track_events="<<track_events_;
   const std::string cfg_line=oss.str();
   if(cfg_line!=last_cfg_trace_){std::cerr<<cfg_line<<"\n";last_cfg_trace_=cfg_line;}
  }
  if(!plan.host_opt){
   const size_t rollingBytes=size_t(std::max(streamTile,N))*D*sz;const uint8_t zero=0;
   auto enq=Clock::now();cl_event pred=(!omit_inorder_wait_&&!events_.empty())?events_.back().first:nullptr;
   if(track_events_){cl_event init{};check(clEnqueueFillBuffer(active_q_,rolling_,&zero,sizeof(zero),0,rollingBytes,pred?1:0,pred?&pred:nullptr,&init),"stream rolling init");events_.push_back({init,8});}
   else{check(clEnqueueFillBuffer(active_q_,rolling_,&zero,sizeof(zero),0,rollingBytes,0,nullptr,nullptr),"stream rolling init");}
   metrics_.enqueue_ms+=elapsed(enq);
  }
  if(fmode==1&&!inline_border)fill_wta_borders(pixels,c.minimum_disparity,diag!=nullptr);
  cl_kernel wta=coopLanes?(narrow?wtaTileCoop16_:wtaTileCoop32_):(useWtaTop4?(narrow?wtaTileTop4_16_:wtaTileTop4_32_):(narrow?wtaTile16_:wtaTile32_));
  auto copy_device=[&](cl_mem src,size_t srcOffset,cl_mem dst,size_t dstOffset,size_t n){auto tic=Clock::now();cl_event p=(!omit_inorder_wait_&&!events_.empty())?events_.back().first:nullptr;if(track_events_){cl_event ev{};check(clEnqueueCopyBuffer(active_q_,src,dst,srcOffset,dstOffset,n,p?1:0,p?&p:nullptr,&ev),"stream device copy");events_.push_back({ev,8});}else{check(clEnqueueCopyBuffer(active_q_,src,dst,srcOffset,dstOffset,n,0,nullptr,nullptr),"stream device copy");}metrics_.enqueue_ms+=elapsed(tic);metrics_.device_copy_bytes+=n;++metrics_.device_copies;};
  const size_t rowBytes=size_t(N)*D*sizeof(cl_ushort);int tileIndex=0;
  if(debug){debug->cost.resize(count);debug->sum.resize(count);debug->directions.assign(3,std::vector<int32_t>(count));debug->minima.resize(3*size_t(H)*N);}
  int prev_btRows=-1,prev_hRows=-1,prev_tileRows=-1,prev_carry_off=-1,prev_bt_carry_off=-1;
  if(plan.host_opt){
   if(useBtHfused){arg(btHfused_,0,source_features);arg(btHfused_,1,target_features);arg(btHfused_,2,horizontal_);arg(btHfused_,3,W);arg(btHfused_,4,H);arg(btHfused_,5,N);arg(btHfused_,6,D);arg(btHfused_,7,x0);arg(btHfused_,8,c.minimum_disparity);arg(btHfused_,11,r);arg(btHfused_,12,1);}
   else if(useBtHlocal){arg(btHlocal_,0,source_features);arg(btHlocal_,1,target_features);arg(btHlocal_,2,horizontal_);arg(btHlocal_,3,W);arg(btHlocal_,4,H);arg(btHlocal_,5,N);arg(btHlocal_,6,D);arg(btHlocal_,7,x0);arg(btHlocal_,8,c.minimum_disparity);arg(btHlocal_,11,r);arg(btHlocal_,12,1);}
   else if(registerFusionX>1){arg(btHregister_,0,source_features);arg(btHregister_,1,target_features);arg(btHregister_,2,horizontal_);arg(btHregister_,3,W);arg(btHregister_,4,H);arg(btHregister_,5,N);arg(btHregister_,6,D);arg(btHregister_,7,x0);arg(btHregister_,8,c.minimum_disparity);arg(btHregister_,11,r);arg(btHregister_,12,1);arg(btHregister_,14,registerFusionX);}
   else if(useBtVec4){require_mem(bt_scratch_,"bt_vec4");arg(btVec4_,0,source_features);arg(btVec4_,1,target_features);arg(btVec4_,2,bt_scratch_);arg(btVec4_,3,W);arg(btVec4_,4,H);arg(btVec4_,5,N);arg(btVec4_,6,D);arg(btVec4_,7,x0);arg(btVec4_,8,c.minimum_disparity);arg(btVec4_,11,r);arg(btVec4_,12,1);}
   else{require_mem(bt_scratch_,"bt");arg(bt_,0,source_features);arg(bt_,1,target_features);arg(bt_,2,bt_scratch_);arg(bt_,3,W);arg(bt_,4,H);arg(bt_,5,N);arg(bt_,6,D);arg(bt_,7,x0);arg(bt_,8,c.minimum_disparity);arg(bt_,11,r);arg(bt_,12,layout);arg(bt_,13,1);}

   if(!useBtBlockFusion){
    require_mem(bt_scratch_,"box_h");
    if(streamRing&&slideX>1){arg(bhStreamSlide_,0,bt_scratch_);arg(bhStreamSlide_,1,horizontal_);arg(bhStreamSlide_,2,N);arg(bhStreamSlide_,3,D);arg(bhStreamSlide_,5,r);arg(bhStreamSlide_,7,slideX);}
    else if(streamRing&&useBlockVec4){arg(bhStreamVec4_,0,bt_scratch_);arg(bhStreamVec4_,1,horizontal_);arg(bhStreamVec4_,2,N);arg(bhStreamVec4_,3,D);arg(bhStreamVec4_,5,r);}
    else if(streamRing){arg(bhStream_,0,bt_scratch_);arg(bhStream_,1,horizontal_);arg(bhStream_,2,N);arg(bhStream_,3,D);arg(bhStream_,5,r);}
    else if(useBlockVec4){arg(bhVec4_,0,bt_scratch_);arg(bhVec4_,1,horizontal_);arg(bhVec4_,2,N);arg(bhVec4_,3,D);arg(bhVec4_,5,r);}
    else{arg(bh_,0,bt_scratch_);arg(bh_,1,horizontal_);arg(bh_,2,N);arg(bh_,3,D);arg(bh_,5,r);}
   }

   if(slideY>1){arg(bvStreamSlide_,0,horizontal_);arg(bvStreamSlide_,1,cost_);arg(bvStreamSlide_,2,N);arg(bvStreamSlide_,3,D);arg(bvStreamSlide_,5,r);arg(bvStreamSlide_,6,slideY);arg(bvStreamSlide_,7,int(narrow));}
   else{arg(bv_,0,horizontal_);arg(bv_,1,cost_);arg(bv_,2,N);arg(bv_,3,D);arg(bv_,5,r);arg(bv_,6,int(narrow));}

   if(fmode==0){
    arg(wta,0,sum_buffer);arg(wta,1,out_);arg(wta,2,dbgWta_);arg(wta,3,W);arg(wta,4,N);arg(wta,5,D);arg(wta,6,x0);arg(wta,7,c.minimum_disparity);arg(wta,8,c.uniqueness);arg(wta,11,int(diag!=nullptr));
    if(coopLanes)arg(wta,12,coopLanes);
   }
  }
  for(int rowBase=0;rowBase<H;rowBase+=streamTile,++tileIndex){
   const int tileRows=std::min(streamTile,H-rowBase);
   const bool carryHalo=streamRing&&tileIndex>0;
   const int btRows=tileRows+((!streamRing||tileIndex==0)?2*r:0);
   const int hRows=btRows;
   const size_t tileCount=size_t(tileRows)*N*D,tileHalo=size_t(hRows)*N*D;
   const int y0=carryHalo?rowBase+2*r:rowBase;
   const int carry_off=carryHalo?2*r:0;
   if(carryHalo)copy_device(haloRing_,0,horizontal_,0,size_t(2*r)*rowBytes);

   if(useBtHfused){
    if(plan.host_opt){arg(btHfused_,9,y0);if(btRows!=prev_btRows){arg(btHfused_,10,btRows);prev_btRows=btRows;}if(carry_off!=prev_bt_carry_off){arg(btHfused_,13,carry_off);prev_bt_carry_off=carry_off;}}
    else{arg(btHfused_,0,source_features);arg(btHfused_,1,target_features);arg(btHfused_,2,horizontal_);arg(btHfused_,3,W);arg(btHfused_,4,H);arg(btHfused_,5,N);arg(btHfused_,6,D);arg(btHfused_,7,x0);arg(btHfused_,8,c.minimum_disparity);arg(btHfused_,9,y0);arg(btHfused_,10,btRows);arg(btHfused_,11,r);arg(btHfused_,12,1);arg(btHfused_,13,carry_off);}
    launch(btHfused_,size_t(btRows)*N*D,wg,14);
   }else if(useBtHlocal){
    if(plan.host_opt){arg(btHlocal_,9,y0);if(btRows!=prev_btRows){arg(btHlocal_,10,btRows);prev_btRows=btRows;}if(carry_off!=prev_bt_carry_off){arg(btHlocal_,13,carry_off);prev_bt_carry_off=carry_off;}}
    else{arg(btHlocal_,0,source_features);arg(btHlocal_,1,target_features);arg(btHlocal_,2,horizontal_);arg(btHlocal_,3,W);arg(btHlocal_,4,H);arg(btHlocal_,5,N);arg(btHlocal_,6,D);arg(btHlocal_,7,x0);arg(btHlocal_,8,c.minimum_disparity);arg(btHlocal_,9,y0);arg(btHlocal_,10,btRows);arg(btHlocal_,11,r);arg(btHlocal_,12,1);arg(btHlocal_,13,carry_off);}
    size_t groups=size_t(btRows)*((N+7)/8)*D;launch(btHlocal_,groups*wg,wg,14);
   }else if(registerFusionX>1){
    if(plan.host_opt){arg(btHregister_,9,y0);if(btRows!=prev_btRows){arg(btHregister_,10,btRows);prev_btRows=btRows;}if(carry_off!=prev_bt_carry_off){arg(btHregister_,13,carry_off);prev_bt_carry_off=carry_off;}}
    else{arg(btHregister_,0,source_features);arg(btHregister_,1,target_features);arg(btHregister_,2,horizontal_);arg(btHregister_,3,W);arg(btHregister_,4,H);arg(btHregister_,5,N);arg(btHregister_,6,D);arg(btHregister_,7,x0);arg(btHregister_,8,c.minimum_disparity);arg(btHregister_,9,y0);arg(btHregister_,10,btRows);arg(btHregister_,11,r);arg(btHregister_,12,1);arg(btHregister_,13,carry_off);arg(btHregister_,14,registerFusionX);}
    launch(btHregister_,size_t(btRows)*((N+registerFusionX-1)/registerFusionX)*D,wg,14);
   }else if(useBtVec4){
    require_mem(bt_scratch_,"bt_vec4");
    if(plan.host_opt){arg(btVec4_,9,y0);if(btRows!=prev_btRows){arg(btVec4_,10,btRows);prev_btRows=btRows;}}
    else{arg(btVec4_,0,source_features);arg(btVec4_,1,target_features);arg(btVec4_,2,bt_scratch_);arg(btVec4_,3,W);arg(btVec4_,4,H);arg(btVec4_,5,N);arg(btVec4_,6,D);arg(btVec4_,7,x0);arg(btVec4_,8,c.minimum_disparity);arg(btVec4_,9,y0);arg(btVec4_,10,btRows);arg(btVec4_,11,r);arg(btVec4_,12,1);}
    launch(btVec4_,size_t(btRows)*N*(D/4),wg,1);
   }else{
    require_mem(bt_scratch_,"bt");
    if(plan.host_opt){arg(bt_,9,y0);if(btRows!=prev_btRows){arg(bt_,10,btRows);prev_btRows=btRows;}}
    else{arg(bt_,0,source_features);arg(bt_,1,target_features);arg(bt_,2,bt_scratch_);arg(bt_,3,W);arg(bt_,4,H);arg(bt_,5,N);arg(bt_,6,D);arg(bt_,7,x0);arg(bt_,8,c.minimum_disparity);arg(bt_,9,y0);arg(bt_,10,btRows);arg(bt_,11,r);arg(bt_,12,layout);arg(bt_,13,1);}
    launch(bt_,size_t(btRows)*N*((D+layout-1)/layout),wg,1);
   }
   metrics_.bt_rows+=btRows;

   if(!useBtBlockFusion){
    require_mem(bt_scratch_,"box_h");
    if(streamRing&&slideX>1){
     if(plan.host_opt){if(btRows!=prev_hRows){arg(bhStreamSlide_,4,btRows);prev_hRows=btRows;}if(carry_off!=prev_carry_off){arg(bhStreamSlide_,6,carry_off);prev_carry_off=carry_off;}}
     else{arg(bhStreamSlide_,0,bt_scratch_);arg(bhStreamSlide_,1,horizontal_);arg(bhStreamSlide_,2,N);arg(bhStreamSlide_,3,D);arg(bhStreamSlide_,4,btRows);arg(bhStreamSlide_,5,r);arg(bhStreamSlide_,6,carry_off);arg(bhStreamSlide_,7,slideX);}
     launch(bhStreamSlide_,size_t(btRows)*((N+slideX-1)/slideX)*D,wg,10);
    }else if(streamRing&&useBlockVec4){
     if(plan.host_opt){if(btRows!=prev_hRows){arg(bhStreamVec4_,4,btRows);prev_hRows=btRows;}if(carry_off!=prev_carry_off){arg(bhStreamVec4_,6,carry_off);prev_carry_off=carry_off;}}
     else{arg(bhStreamVec4_,0,bt_scratch_);arg(bhStreamVec4_,1,horizontal_);arg(bhStreamVec4_,2,N);arg(bhStreamVec4_,3,D);arg(bhStreamVec4_,4,btRows);arg(bhStreamVec4_,5,r);arg(bhStreamVec4_,6,carry_off);}
     launch(bhStreamVec4_,size_t(btRows)*N*(D/4),wg,10);
    }else if(streamRing){
     if(plan.host_opt){if(btRows!=prev_hRows){arg(bhStream_,4,btRows);prev_hRows=btRows;}if(carry_off!=prev_carry_off){arg(bhStream_,6,carry_off);prev_carry_off=carry_off;}}
     else{arg(bhStream_,0,bt_scratch_);arg(bhStream_,1,horizontal_);arg(bhStream_,2,N);arg(bhStream_,3,D);arg(bhStream_,4,btRows);arg(bhStream_,5,r);arg(bhStream_,6,carry_off);}
     launch(bhStream_,size_t(btRows)*N*D,wg,10);
    }else if(useBlockVec4){
     if(plan.host_opt){if(hRows!=prev_hRows){arg(bhVec4_,4,hRows);prev_hRows=hRows;}}
     else{arg(bhVec4_,0,bt_scratch_);arg(bhVec4_,1,horizontal_);arg(bhVec4_,2,N);arg(bhVec4_,3,D);arg(bhVec4_,4,hRows);arg(bhVec4_,5,r);}
     launch(bhVec4_,tileHalo/4,wg,10);
    }else{
     if(plan.host_opt){if(hRows!=prev_hRows){arg(bh_,4,hRows);prev_hRows=hRows;}}
     else{arg(bh_,0,bt_scratch_);arg(bh_,1,horizontal_);arg(bh_,2,N);arg(bh_,3,D);arg(bh_,4,hRows);arg(bh_,5,r);}
     launch(bh_,tileHalo,wg,10);
    }
   }
   metrics_.horizontal_rows+=btRows;if(!streamRing&&tileIndex>0)metrics_.halo_repeat_rows+=2*r;

   if(slideY>1){
    if(plan.host_opt){if(tileRows!=prev_tileRows)arg(bvStreamSlide_,4,tileRows);}
    else{arg(bvStreamSlide_,0,horizontal_);arg(bvStreamSlide_,1,cost_);arg(bvStreamSlide_,2,N);arg(bvStreamSlide_,3,D);arg(bvStreamSlide_,4,tileRows);arg(bvStreamSlide_,5,r);arg(bvStreamSlide_,6,slideY);arg(bvStreamSlide_,7,int(narrow));}
    launch(bvStreamSlide_,size_t((tileRows+slideY-1)/slideY)*N*D,wg,11);
   }else{
    if(plan.host_opt){if(tileRows!=prev_tileRows)arg(bv_,4,tileRows);}
    else{arg(bv_,0,horizontal_);arg(bv_,1,cost_);arg(bv_,2,N);arg(bv_,3,D);arg(bv_,4,tileRows);arg(bv_,5,r);arg(bv_,6,int(narrow));}
    launch(bv_,tileCount,wg,11);
   }
   if(streamRing)copy_device(horizontal_,size_t(tileRows)*rowBytes,haloRing_,0,size_t(2*r)*rowBytes);

   for(int dir=0;dir<3;++dir){
    int length=dir==2?tileRows:N;bool save_roll=(dir==2&&(rowBase+tileRows<H));
    if(dir==2&&fmode==1)dispatch_sgm_ud_wta(plan,narrow,fuse_sub_wg,inline_border,cost_,sum_buffer,rolling_,W,N,tileRows,x0,c.minimum_disparity,c.uniqueness,rowBase,0,length,c.p1,c.p2,debug!=nullptr,diag!=nullptr,rowBase>0,save_roll);
    else if(dir==2&&fmode==2)dispatch_sgm_ud_grp(plan,narrow,fuse_sub_wg,cost_,sum_buffer,rolling_,bt_scratch_,N,tileRows,0,length,c.p1,c.p2,debug!=nullptr,rowBase>0,save_roll);
    else dispatch_sgm_direction(plan,narrow,cost_,sum_buffer,dir==2?rolling_:bt_scratch_,N,tileRows,D,dir,0,length,c.p1,c.p2,debug!=nullptr,dir==2&&rowBase>0,save_roll);
   }
   if(fmode==0){
    if(plan.host_opt){if(tileRows!=prev_tileRows)arg(wta,9,tileRows);arg(wta,10,rowBase);}
    else{
     arg(wta,0,sum_buffer);arg(wta,1,out_);arg(wta,2,dbgWta_);arg(wta,3,W);arg(wta,4,N);arg(wta,5,D);arg(wta,6,x0);arg(wta,7,c.minimum_disparity);arg(wta,8,c.uniqueness);arg(wta,9,tileRows);arg(wta,10,rowBase);arg(wta,11,int(diag!=nullptr));
     if(coopLanes)arg(wta,12,coopLanes);
    }
    if(coopLanes){
     constexpr size_t coopWg=16;
     size_t pixelsPerGroup=coopWg/size_t(coopLanes);
     size_t groups=(size_t(tileRows)*W+pixelsPerGroup-1)/pixelsPerGroup;
     launch(wta,groups*coopWg,coopWg,7);
    }else{
     launch(wta,size_t(tileRows)*W,c.cl_work_group,7);
    }
   }else if(fmode==2){
    dispatch_wta_slim(plan,narrow,fuse_sub_wg,bt_scratch_,W,N,x0,c.minimum_disparity,c.uniqueness,tileRows,rowBase,diag!=nullptr,c.cl_work_group);
   }
   prev_tileRows=tileRows;
   if(plan.host_opt&&tileIndex==0&&(rowBase+streamTile<H)){auto tf=Clock::now();check(clFlush(active_q_),"tile0 flush");metrics_.enqueue_ms+=elapsed(tf);}
   if(debug){const size_t tilePixels=size_t(tileRows)*N,localCount=tilePixels*D;std::vector<int16_t>c16,s16,l16;std::vector<int32_t>c32,s32,l32,mins(3*tilePixels);ErrorDrain tile_drain(*this);
    auto rd=[&](cl_mem b,size_t n,std::vector<int16_t>&v16,std::vector<int32_t>&v32){if(narrow){v16.resize(n);read(b,v16.data(),n*sizeof(int16_t),false);}else{v32.resize(n);read(b,v32.data(),n*sizeof(int32_t),false);}};
    rd(cost_,localCount,c16,c32);rd(sum_buffer,localCount,s16,s32);rd(dbgL_,3*localCount,l16,l32);read(dbgMin_,mins.data(),mins.size()*sizeof(int32_t),false);wait();profile();
    auto copyRows=[&](const std::vector<int16_t>&v16,const std::vector<int32_t>&v32,std::vector<int32_t>&dst,int direction){for(int y=0;y<tileRows;++y){size_t src=size_t(y)*N*D,dest=(size_t(rowBase+y)*N*D)+(direction?size_t(direction)*count:0);if(narrow)std::copy_n(v16.begin()+src,N*D,dst.begin()+dest);else std::copy_n(v32.begin()+src,N*D,dst.begin()+dest);}};
    copyRows(c16,c32,debug->cost,0);copyRows(s16,s32,debug->sum,0);for(int dir=0;dir<3;++dir){if(narrow){std::copy_n(l16.begin()+size_t(dir)*localCount,localCount,debug->directions[dir].begin()+size_t(rowBase)*N*D);}else{std::copy_n(l32.begin()+size_t(dir)*localCount,localCount,debug->directions[dir].begin()+size_t(rowBase)*N*D);}std::copy_n(mins.begin()+size_t(dir)*tilePixels,tilePixels,debug->minima.begin()+size_t(dir)*H*N+size_t(rowBase)*N);}
   }
  }
  metrics_.device_bytes=bytes_;read(out_,disp.data,2*pixels);if(diag){diag->wta.create(H,W,CV_16S);read(dbgWta_,diag->wta.data,2*pixels,false);}
  if(plan.host_opt){auto tf=Clock::now();check(clFlush(active_q_),"stream end flush");metrics_.enqueue_ms+=elapsed(tf);}
  wait();profile();
  if(diag)diag->unique=disp.clone();
  return metrics_;
 }

 // Non-streaming GPU-features path
 require_mem(bt_scratch_,"nonstream bt/bh");
 if(useBtVec4){arg(btVec4_,0,source_features);arg(btVec4_,1,target_features);arg(btVec4_,2,bt_scratch_);arg(btVec4_,3,W);arg(btVec4_,4,H);arg(btVec4_,5,N);arg(btVec4_,6,D);arg(btVec4_,7,x0);arg(btVec4_,8,c.minimum_disparity);arg(btVec4_,9,0);arg(btVec4_,10,rows);arg(btVec4_,11,r);arg(btVec4_,12,1);launch(btVec4_,size_t(rows)*N*(D/4),wg,1);}
 else{arg(bt_,0,source_features);arg(bt_,1,target_features);arg(bt_,2,bt_scratch_);arg(bt_,3,W);arg(bt_,4,H);arg(bt_,5,N);arg(bt_,6,D);arg(btVec4_?bt_:bt_,7,x0);arg(bt_,8,c.minimum_disparity);arg(bt_,9,0);arg(bt_,10,rows);arg(bt_,11,r);arg(bt_,12,layout);arg(bt_,13,1);launch(bt_,size_t(rows)*N*((D+layout-1)/layout),wg,1);}
 if(useBlockVec4){arg(bhVec4_,0,bt_scratch_);arg(bhVec4_,1,horizontal_);arg(bhVec4_,2,N);arg(bhVec4_,3,D);arg(bhVec4_,4,rows);arg(bhVec4_,5,r);launch(bhVec4_,halo/4,wg,10);}
 else{arg(bh_,0,bt_scratch_);arg(bh_,1,horizontal_);arg(bh_,2,N);arg(bh_,3,D);arg(bh_,4,rows);arg(bh_,5,r);launch(bh_,halo,wg,10);}
 arg(bv_,0,horizontal_);arg(bv_,1,cost_);arg(bv_,2,N);arg(bv_,3,D);arg(bv_,4,H);arg(bv_,5,r);arg(bv_,6,int(narrow));launch(bv_,count,wg,11);
 cl_mem nonstream_rolling=
#if SGBM_V14_REUSE_BT_SCRATCH
  bt_scratch_;
#else
  rolling_;
#endif
 int fuse_sub_ns=8;
 const bool can_grp_ns=(bt_scratch_!=nullptr&&nonstream_rolling!=bt_scratch_);
 const int fmode_ns=resolve_fusion_strategy(plan,full,narrow,D,K,c.p2,c.paths,can_grp_ns,fuse_sub_ns);
 metrics_.active_fmode=fmode_ns;
 metrics_.active_fuse_sub_wg=(fmode_ns>0)?fuse_sub_ns:0;
 const bool inline_border_ns=(fmode_ns==1)&&((W-N)<=N);
 if(fmode_ns==1&&!inline_border_ns)fill_wta_borders(pixels,c.minimum_disparity,diag!=nullptr);
 for(int dir=0;dir<3;++dir){int length=dir==2?H:N,step=c.cl_sgm_tile?c.cl_sgm_tile:length;for(int start=0;start<length;start+=step){int stop=std::min(length,start+step);if(dir==2&&fmode_ns==1)dispatch_sgm_ud_wta(plan,narrow,fuse_sub_ns,inline_border_ns,cost_,sum_buffer,nonstream_rolling,W,N,H,x0,c.minimum_disparity,c.uniqueness,0,start,stop,c.p1,c.p2,debug!=nullptr,diag!=nullptr,false,stop<length);else if(dir==2&&fmode_ns==2)dispatch_sgm_ud_grp(plan,narrow,fuse_sub_ns,cost_,sum_buffer,nonstream_rolling,bt_scratch_,N,H,start,stop,c.p1,c.p2,debug!=nullptr,false,stop<length);else dispatch_sgm_direction(plan,narrow,cost_,sum_buffer,nonstream_rolling,N,H,D,dir,start,stop,c.p1,c.p2,debug!=nullptr,false,stop<length);}}
 if(fmode_ns==0){cl_kernel wta=useWtaTop4?(narrow?wtaTop4_16_:wtaTop4_32_):(narrow?wta16_:wta32_);arg(wta,0,sum_buffer);arg(wta,1,out_);arg(wta,2,dbgWta_);arg(wta,3,W);arg(wta,4,H);arg(wta,5,N);arg(wta,6,D);arg(wta,7,x0);arg(wta,8,c.minimum_disparity);arg(wta,9,c.uniqueness);arg(wta,10,c.cl_wta_layout);arg(wta,11,int(diag!=nullptr));launch(wta,pixels*(c.cl_wta_layout?c.cl_sgm_wg:1),c.cl_wta_layout?c.cl_sgm_wg:c.cl_work_group,7);}
 else if(fmode_ns==2){dispatch_wta_slim(plan,narrow,fuse_sub_ns,bt_scratch_,W,N,x0,c.minimum_disparity,c.uniqueness,H,0,diag!=nullptr,c.cl_work_group);}
 read(out_,disp.data,2*pixels);if(plan.host_opt){auto tf=Clock::now();check(clFlush(active_q_),"end flush");metrics_.enqueue_ms+=elapsed(tf);}wait();profile();
 if(debug){auto decode=[&](cl_mem b,std::vector<int16_t>&tmp16,std::vector<int32_t>&dst,size_t n){dst.resize(n);if(narrow){tmp16.resize(n);read(b,tmp16.data(),n*2,false);wait();profile();std::copy(tmp16.begin(),tmp16.end(),dst.begin());}else{read(b,dst.data(),n*4,false);wait();profile();}};std::vector<int16_t>tmp16;ErrorDrain tmp_drain(*this);decode(cost_,tmp16,debug->cost,count);decode(sum_buffer,tmp16,debug->sum,count);std::vector<int32_t>paths;ErrorDrain paths_drain(*this);decode(dbgL_,tmp16,paths,3*count);debug->directions.resize(3);for(int dir=0;dir<3;++dir)debug->directions[dir].assign(paths.begin()+dir*count,paths.begin()+(dir+1)*count);debug->minima.resize(3*size_t(H)*N);read(dbgMin_,debug->minima.data(),debug->minima.size()*4,false);wait();profile();}
 if(diag){diag->wta.create(H,W,CV_16S);read(dbgWta_,diag->wta.data,2*pixels,false);wait();profile();}
 return metrics_;
}
void OpenClSgm::debug_read_features(std::vector<uint8_t>&a,std::vector<uint8_t>&b,int W,int H,const uint8_t*left,const uint8_t*right){
 ErrorDrain call_drain(*this);
 if(active_q_&&active_q_!=queue_)check(clFinish(active_q_),"queue switch finish");active_q_=queue_;track_events_=true;omit_inorder_wait_=false;
 if(!resident_features_)throw std::runtime_error("GPU features are not resident");size_t bytes=6ull*W*H;a.resize(bytes);b.resize(bytes);
 bool swapped=left&&right&&left==host_right_&&right==host_left_;auto first=swapped?feature_b_:feature_a_,second=swapped?feature_a_:feature_b_;
 for(auto pair:{std::pair<cl_mem,void*>{first,a.data()},{second,b.data()}}){cl_event e;check(clEnqueueReadBuffer(queue_,pair.first,CL_FALSE,0,bytes,pair.second,0,nullptr,&e),"debug feature read");events_.push_back({e,9});}wait();profile();
}
void OpenClSgm::profile(){
 if(events_.empty())return;
 double trans_ms=0.0,pure_ud_ms=0.0,all_sum_ms=0.0,kern_sum_ms=0.0;
 cl_ulong min_s=std::numeric_limits<cl_ulong>::max(),max_e=0;
 cl_ulong kmin_s=std::numeric_limits<cl_ulong>::max(),kmax_e=0;
 const int exp_tc=env_int("SGBM_SGM_EXP_TRANSPOSE_C",0);
 const bool trace_tl=(std::getenv("SGBM_TIMELINE_TRACE")!=nullptr);
 for(auto& ev:events_){
  if(!ev.first)continue;
  cl_ulong a=0,b=0;
  check(clGetEventProfilingInfo(ev.first,CL_PROFILING_COMMAND_START,sizeof(a),&a,nullptr),"profile start");
  check(clGetEventProfilingInfo(ev.first,CL_PROFILING_COMMAND_END,sizeof(b),&b,nullptr),"profile end");
  double t=(b>a)?((b-a)*1e-6):0.0;
  if(ev.second!=9){all_sum_ms+=t;if(a<min_s)min_s=a;if(b>max_e)max_e=b;}
  if(ev.second==1||ev.second==2||ev.second==4||ev.second==5||ev.second==6||ev.second==7||ev.second==10||ev.second==11||ev.second==12||ev.second==13||ev.second==14||ev.second==15){
   kern_sum_ms+=t;if(a<kmin_s)kmin_s=a;if(b>kmax_e)kmax_e=b;
  }
  switch(ev.second){
   case 0:metrics_.h2d_ms+=t;break;
   case 1:metrics_.bt_ms+=t;break;
   case 2:metrics_.block_ms+=t;break;
   case 3:metrics_.d2h_ms+=t;break;
   case 4:metrics_.path0_ms+=t;break;
   case 5:metrics_.path1_ms+=t;break;
   case 6:metrics_.path2_ms+=t;pure_ud_ms+=t;break;
   case 7:metrics_.wta_ms+=t;break;
   case 8:metrics_.device_copy_ms+=t;break;
   case 10:metrics_.box_h_ms+=t;metrics_.block_ms+=t;break;
   case 11:metrics_.box_v_ms+=t;metrics_.block_ms+=t;break;
   case 12:case 13:metrics_.feature_ms+=t;break;
   case 14:metrics_.bt_block_fused_ms+=t;break;
   case 15:trans_ms+=t;if(exp_tc==1)metrics_.path2_ms+=t;break;
  }
  clReleaseEvent(ev.first);ev.first=nullptr;
 }
 events_.clear();
 if(trace_tl&&max_e>=min_s){
  const double gpu_span_ms=(max_e-min_s)*1e-6;
  const double kern_span_ms=(kmax_e>=kmin_s)?((kmax_e-kmin_s)*1e-6):0.0;
  std::cerr<<"timeline_trace launches="<<metrics_.launches<<" kern_event_sum_ms="<<kern_sum_ms<<" all_event_sum_ms="<<all_sum_ms<<" kern_span_ms="<<kern_span_ms<<" gpu_span_ms="<<gpu_span_ms<<" gpu_gap_ms="<<(gpu_span_ms-all_sum_ms)<<"\n";
 }
 if(trans_ms>0.0&&std::getenv("SGBM_TRANSPOSE_TRACE"))std::cerr<<"transpose_cost_ms="<<trans_ms<<" pure_ud_ms="<<pure_ud_ms<<"\n";
}
ClMetrics OpenClSgm::run(const uint8_t*a,const uint8_t*b,int W,int H,const CustomSgbmConfig& c,bool narrow,cv::Mat&disp,SgmDebug*debug,SgmDiagnostics*diag){
 ErrorDrain call_drain(*this);
 const int D=c.disparities,K=c.block_size,r=K/2,x0=std::max(0,c.minimum_disparity+D-1),N=std::min(W,W+c.minimum_disparity)-x0,rows=H+2*r;
 const int capN=W-D+1;const size_t count=size_t(H)*N*D,halo=size_t(rows)*N*D,capCount=size_t(H)*capN*D,capHalo=size_t(rows)*capN*D,pixels=size_t(W)*H,sz=narrow?2:4;
 bool full=c.kernel==SgmKernel::OpenClSgmWta,debugging=debug||diag;
 int wg=c.cl_sgm_wg,tile=c.cl_sgm_tile;
 if(wg<1||wg>256||(wg&(wg-1))||tile<0||c.cl_work_group<1||c.cl_layout<1||c.cl_wta_layout<0||c.cl_wta_layout>1)throw std::invalid_argument("invalid OpenCL SGM WG/tile/layout");
 const SgmEnvPlan plan=make_sgm_plan(wg);
 const bool want_track=plan.host_opt?((plan.profile!=0&&plan.light_events==0)||debugging):true;
 cl_command_queue next_q=want_track?queue_:queue_fast_;
 if(active_q_&&active_q_!=next_q)check(clFinish(active_q_),"queue switch finish");
 active_q_=next_q;track_events_=want_track;omit_inorder_wait_=(plan.host_opt!=0);
 const int want_ct=plan.exp_trans_c;
 std::string key=std::to_string(W)+","+std::to_string(H)+","+std::to_string(D)+","+std::to_string(K)+","+std::to_string(sz)+","+std::to_string(debugging)+","+std::to_string(debug!=nullptr)+",ct="+std::to_string(want_ct!=0);
 if(key_!=key){clear();buffer(a_,6*pixels);buffer(b_,6*pixels);buffer(raw_,capHalo);buffer(horizontal_,2*capHalo);buffer(cost_,capCount*sz);
 if(want_ct)buffer(cost_t_,capCount*sz);
#if !SGM_V15_REUSE_HORIZONTAL_S
 buffer(sum_,capCount*sz);
#else
 if(!narrow)buffer(sum_,capCount*sz);
#endif
#if !SGBM_V14_REUSE_BT_SCRATCH
 buffer(rolling_,size_t(std::max(H,capN))*D*sz);
#endif
 buffer(out_,2*pixels);buffer(dbgWta_,debugging?2*pixels:2);buffer(dbgL_,debug?3*capCount*sz:sz);buffer(dbgMin_,debug?3*size_t(H)*capN*4:4);key_=key;std::cerr<<"SGM allocation bytes="<<bytes_<<" narrow="<<narrow<<" debug="<<debugging<<"\n";}
 metrics_={};metrics_.device_bytes=bytes_;metrics_.events_profiled=track_events_;metrics_.fast_queue_active=(active_q_==queue_fast_);
#if SGM_V15_REUSE_HORIZONTAL_S
 cl_mem sum_buffer=(narrow?horizontal_:sum_);
#else
 cl_mem sum_buffer=sum_;
#endif
 const bool useBtVec4=(plan.ai1_bt_vec4==1)&&(D%4==0);
 const bool useBlockVec4=(plan.ai1_block_vec4==1)&&(D%4==0);
 const bool useWtaTop4=(plan.ai1_wta_top4==1);
 for(auto p:{std::make_pair(a_,a),std::make_pair(b_,b)}){auto t=Clock::now();if(track_events_){cl_event ev{};check(clEnqueueWriteBuffer(active_q_,p.first,CL_FALSE,0,6*pixels,p.second,0,nullptr,&ev),"features upload");events_.push_back({ev,0});}else{check(clEnqueueWriteBuffer(active_q_,p.first,CL_FALSE,0,6*pixels,p.second,0,nullptr,nullptr),"features upload");}metrics_.enqueue_ms+=elapsed(t);metrics_.h2d_bytes+=6*pixels;++metrics_.writes;}
 if(useBtVec4){arg(btVec4_,0,a_);arg(btVec4_,1,b_);arg(btVec4_,2,raw_);arg(btVec4_,3,W);arg(btVec4_,4,H);arg(btVec4_,5,N);arg(btVec4_,6,D);arg(btVec4_,7,x0);arg(btVec4_,8,c.minimum_disparity);arg(btVec4_,9,0);arg(btVec4_,10,rows);arg(btVec4_,11,r);arg(btVec4_,12,0);launch(btVec4_,size_t(rows)*N*(D/4),c.cl_work_group,1);}
 else{arg(bt_,0,a_);arg(bt_,1,b_);arg(bt_,2,raw_);arg(bt_,3,W);arg(btVec4_?bt_:bt_,4,H);arg(bt_,5,N);arg(bt_,6,D);arg(bt_,7,x0);arg(bt_,8,c.minimum_disparity);arg(bt_,9,0);arg(bt_,10,rows);arg(bt_,11,r);arg(bt_,12,c.cl_layout);arg(bt_,13,0);launch(bt_,size_t(rows)*N*((D+c.cl_layout-1)/c.cl_layout),c.cl_work_group,1);}
 if(useBlockVec4){arg(bhVec4_,0,raw_);arg(bhVec4_,1,horizontal_);arg(bhVec4_,2,N);arg(bhVec4_,3,D);arg(bhVec4_,4,rows);arg(bhVec4_,5,r);launch(bhVec4_,halo/4,c.cl_work_group,10);}
 else{arg(bh_,0,raw_);arg(bh_,1,horizontal_);arg(bh_,2,N);arg(bh_,3,D);arg(bh_,4,rows);arg(bh_,5,r);launch(bh_,halo,c.cl_work_group,10);}
 arg(bv_,0,horizontal_);arg(bv_,1,cost_);arg(bv_,2,N);arg(bv_,3,D);arg(bv_,4,H);arg(bv_,5,r);arg(bv_,6,int(narrow));launch(bv_,count,c.cl_work_group,11);
 cl_mem run_rolling=
#if SGBM_V14_REUSE_BT_SCRATCH
  raw_;
#else
  rolling_;
#endif
 int fuse_sub_run=8;
 const bool can_grp_run=(raw_!=nullptr&&run_rolling!=raw_);
 const int fmode_run=resolve_fusion_strategy(plan,full,narrow,D,K,c.p2,c.paths,can_grp_run,fuse_sub_run);
 metrics_.active_fmode=fmode_run;
 metrics_.active_fuse_sub_wg=(fmode_run>0)?fuse_sub_run:0;
 const bool inline_border_run=(fmode_run==1)&&((W-N)<=N);
 if(fmode_run==1&&!inline_border_run)fill_wta_borders(pixels,c.minimum_disparity,diag!=nullptr);
 for(int dir=0;dir<3;++dir){int length=dir==2?H:N,step=tile?tile:length;for(int start=0;start<length;start+=step){int stop=std::min(length,start+step);if(dir==2&&fmode_run==1)dispatch_sgm_ud_wta(plan,narrow,fuse_sub_run,inline_border_run,cost_,sum_buffer,run_rolling,W,N,H,x0,c.minimum_disparity,c.uniqueness,0,start,stop,c.p1,c.p2,debug!=nullptr,diag!=nullptr,false,stop<length);else if(dir==2&&fmode_run==2)dispatch_sgm_ud_grp(plan,narrow,fuse_sub_run,cost_,sum_buffer,run_rolling,raw_,N,H,start,stop,c.p1,c.p2,debug!=nullptr,false,stop<length);else dispatch_sgm_direction(plan,narrow,cost_,sum_buffer,run_rolling,N,H,D,dir,start,stop,c.p1,c.p2,debug!=nullptr,false,stop<length);}}
 if(full){
  if(fmode_run==0){cl_kernel wta=useWtaTop4?(narrow?wtaTop4_16_:wtaTop4_32_):(narrow?wta16_:wta32_);arg(wta,0,sum_buffer);arg(wta,1,out_);arg(wta,2,dbgWta_);arg(wta,3,W);arg(wta,4,H);arg(wta,5,N);arg(wta,6,D);arg(wta,7,x0);arg(wta,8,c.minimum_disparity);arg(wta,9,c.uniqueness);arg(wta,10,c.cl_wta_layout);arg(wta,11,int(diag!=nullptr));launch(wta,pixels*(c.cl_wta_layout?wg:1),c.cl_wta_layout?wg:c.cl_work_group,7);}
  else if(fmode_run==2){dispatch_wta_slim(plan,narrow,fuse_sub_run,raw_,W,N,x0,c.minimum_disparity,c.uniqueness,H,0,diag!=nullptr,c.cl_work_group);}
  read(out_,disp.data,2*pixels);
 }
 else {if(narrow){host16_.resize(count);read(sum_buffer,host16_.data(),count*2);}else{host32_.resize(count);read(sum_buffer,host32_.data(),count*4);}}
 if(plan.host_opt){auto tf=Clock::now();check(clFlush(active_q_),"run flush");metrics_.enqueue_ms+=elapsed(tf);}
 wait();profile();
 if(debug){auto decode=[&](cl_mem b,std::vector<int32_t>&dst,size_t n){dst.resize(n);if(narrow){std::vector<int16_t>tmp(n);ErrorDrain tmp_drain(*this);read(b,tmp.data(),n*2,false);wait();profile();std::copy(tmp.begin(),tmp.end(),dst.begin());}else{read(b,dst.data(),n*4,false);wait();profile();}};decode(cost_,debug->cost,count);decode(sum_buffer,debug->sum,count);std::vector<int32_t>paths;ErrorDrain paths_drain(*this);decode(dbgL_,paths,3*count);debug->directions.resize(3);for(int dir=0;dir<3;++dir)debug->directions[dir].assign(paths.begin()+dir*count,paths.begin()+(dir+1)*count);debug->minima.resize(3*size_t(H)*N);read(dbgMin_,debug->minima.data(),debug->minima.size()*4,false);wait();profile();}
 if(diag&&full){diag->wta.create(H,W,CV_16S);read(dbgWta_,diag->wta.data,2*pixels,false);wait();profile();}
 return metrics_;
}
cv::Mat OpenClSgm::debug_wta(const std::vector<int32_t>& scores,int D,int mind,int uniqueness,bool narrow,int layout,cv::Mat& best){
 ErrorDrain call_drain(*this);
 if(active_q_&&active_q_!=queue_)check(clFinish(active_q_),"queue switch finish");active_q_=queue_;track_events_=true;omit_inorder_wait_=false;
 clear();key_.clear();metrics_={};metrics_.events_profiled=true;size_t pixels=scores.size()/D;
 buffer(sum_,scores.size()*(narrow?2:4));buffer(out_,pixels*2);buffer(dbgWta_,pixels*2);
 metrics_.device_bytes=bytes_;
 if(narrow){std::vector<int16_t> v(scores.begin(),scores.end());check(clEnqueueWriteBuffer(queue_,sum_,CL_TRUE,0,v.size()*2,v.data(),0,nullptr,nullptr),"test upload");}
 else check(clEnqueueWriteBuffer(queue_,sum_,CL_TRUE,0,scores.size()*4,scores.data(),0,nullptr,nullptr),"test upload");
 bool top4=env_int("AI1_WTA_TOP4",0)==1;auto k=top4?(narrow?wtaTop4_16_:wtaTop4_32_):(narrow?wta16_:wta32_);arg(k,0,sum_);arg(k,1,out_);arg(k,2,dbgWta_);arg(k,3,int(pixels));arg(k,4,1);arg(k,5,int(pixels));arg(k,6,D);arg(k,7,0);arg(k,8,mind);arg(k,9,uniqueness);arg(k,10,layout);arg(k,11,1);
 launch(k,pixels*(layout?64:1),64,7);cv::Mat out(1,pixels,CV_16S);ErrorDrain out_drain(*this);best.create(1,pixels,CV_16S);read(out_,out.data,pixels*2,false);read(dbgWta_,best.data,pixels*2,false);wait();profile();return out;
}

}
