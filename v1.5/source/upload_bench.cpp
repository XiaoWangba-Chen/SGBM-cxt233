#include "custom_sgbm.hpp"
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <iostream>
using namespace ace_unav::sensor;
int main(int argc,char**argv)try{auto a=cv::imread(std::string(argv[1])+"/left/000.png",0),b=cv::imread(std::string(argv[1])+"/right/000.png",0);SgmFeatures fa,fb;fa.prepare_match(a,63,false);fb.prepare_match(b,63,true);OpenClCost gpu;
 std::cout<<"block,tile,iteration,host_ms,h2d_ms,bt_ms,block_ms,h2d_bytes,device_bytes\n";
 for(int block:{0,1})for(int tile:{1,8,16,32,64,608})for(int i=0;i<35;++i){auto t=std::chrono::steady_clock::now();gpu.begin(fa.planes().data(),fb.planes().data(),a.cols,a.rows,0,128,5,block,tile,4,128,true,false);auto m=gpu.finish();double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();if(i>=5)std::cout<<block<<','<<tile<<','<<i-5<<','<<ms<<','<<m.h2d_ms<<','<<m.bt_ms<<','<<m.block_ms<<','<<m.h2d_bytes<<','<<gpu.device_bytes()<<'\n';}return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
