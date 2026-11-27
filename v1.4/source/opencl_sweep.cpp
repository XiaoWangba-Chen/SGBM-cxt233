#include "custom_sgbm.hpp"
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <iostream>
#include <iomanip>
using namespace ace_unav::sensor;
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv)try{
 cv::Mat a=cv::imread(std::string(argv[1])+"/left/000.png",0),b=cv::imread(std::string(argv[1])+"/right/000.png",0);if(a.empty()||b.empty())return 2;
 SgmFeatures fa,fb;fa.prepare_match(a,63,false);fb.prepare_match(b,63,true);OpenClCost gpu;std::vector<uint8_t>cpu;
 std::cout<<std::setprecision(10)<<"kind,block,tile,layout,wg,download,repeats,host_ms,bt_event_ms,block_event_ms,d2h_event_ms,h2d_event_ms,device_bytes,d2h_bytes\n";
 for(const char*label:{"scalar_bt","avx2_backend_bt_same_function"}){auto t=Clock::now();for(int i=0;i<10;++i)cpu_bt_volume(fa,fb,a.cols,a.rows,0,128,cpu);double ms=std::chrono::duration<double,std::milli>(Clock::now()-t).count()/10;std::cout<<label<<",0,608,0,0,1,10,"<<ms<<",0,0,0,0,0,0\n";}
 for(int block:{0,1})for(int tile:{1,8,16,32,64,608})for(int layout:{1,4})for(int wg:{64,128,256}){
 gpu.begin(fa.planes().data(),fb.planes().data(),a.cols,a.rows,0,128,5,block,tile,layout,wg);
 if(block){for(int y=0;y<a.rows;++y)gpu.block_row(y);}else{for(int y=0;y<a.rows;++y)gpu.bt_row(y);}gpu.finish();
 for(bool download:{false,true}){gpu.resident_trial(2,download);auto t=Clock::now();const int reps=8;auto m=gpu.resident_trial(reps,download);double host=std::chrono::duration<double,std::milli>(Clock::now()-t).count()/reps;
 std::cout<<"resident,"<<block<<','<<tile<<','<<layout<<','<<wg<<','<<download<<','<<reps<<','<<host<<','<<m.bt_ms/reps<<','<<m.block_ms/reps<<','<<m.d2h_ms/reps<<",0,"<<gpu.device_bytes()<<','<<m.d2h_bytes/reps<<'\n'<<std::flush;
 }
 // Upload included, resident CPU features. Tiled consumption (waits included).
 auto t=Clock::now();gpu.begin(fa.planes().data(),fb.planes().data(),a.cols,a.rows,0,128,5,block,tile,layout,wg);
 for(int y=0;y<a.rows;++y){if(block)gpu.block_row(y);else gpu.bt_row(y);}auto m=gpu.finish();double host=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
 std::cout<<"upload_download,"<<block<<','<<tile<<','<<layout<<','<<wg<<",1,1,"<<host<<','<<m.bt_ms<<','<<m.block_ms<<','<<m.d2h_ms<<','<<m.h2d_ms<<','<<gpu.device_bytes()<<','<<m.d2h_bytes<<'\n'<<std::flush;
 }
 return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
