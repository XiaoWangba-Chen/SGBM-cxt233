#include "opencl_sgm.hpp"
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <iostream>
#include <fstream>
#include <memory>
using namespace ace_unav::sensor;
using Clock=std::chrono::steady_clock;
void snapshot(const char*label){std::cerr<<"SNAPSHOT "<<label<<"\n";for(auto p:{"/proc/self/status","/proc/self/smaps_rollup","/proc/meminfo"}){std::ifstream f(p);std::cerr<<p<<"\n"<<f.rdbuf();}}
int main(int argc,char**argv)try{int T=std::stoi(argv[2]);auto a=cv::imread(std::string(argv[1])+"/left/000.png",0),b=cv::imread(std::string(argv[1])+"/right/000.png",0);if(a.empty()||b.empty())return 2;cv::setNumThreads(1);snapshot("before_context");auto begin=Clock::now();auto gpu=std::make_unique<OpenClSgm>();double init=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();snapshot("after_context");CustomSgbmConfig c;c.kernel=SgmKernel::OpenClSgmStreaming;c.streaming_tile=T;c.cl_layout=4;c.cl_work_group=32;c.cl_sgm_wg=32;cv::Mat out(a.size(),CV_16S);std::cout<<"tile,iteration,context_ms,first_use_or_frame_ms,algorithm_bytes,max_single_buffer_formula_bytes\n";for(int i=0;i<6;++i){c.minimum_disparity=i%2?-128:0;auto t=Clock::now();auto m=gpu->run_with_gpu_features(i%2?b.data:a.data,i%2?a.data:b.data,a.cols,a.rows,c,true,out,nullptr,nullptr);double ms=std::chrono::duration<double,std::milli>(Clock::now()-t).count();size_t capN=a.cols-c.disparities+1;size_t largest=std::max({size_t(2)*(T+4)*capN*128,size_t(6)*a.total(),size_t(std::max(T,int(capN)))*128*2});std::cout<<T<<','<<i<<','<<init<<','<<ms<<','<<m.device_bytes<<','<<largest<<'\n'<<std::flush;if(i==0)snapshot("first_use");}snapshot("steady_state");gpu.reset();snapshot("after_release");return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
