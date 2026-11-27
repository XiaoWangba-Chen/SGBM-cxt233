#include "custom_sgbm.hpp"
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <vector>
using namespace ace_unav::sensor;
int main(){
 std::vector<cv::Size> sizes{{1,1},{2,3},{17,9},{816,608}};
 for(auto size:sizes)for(int cap:{1,7,63})for(int seed=0;seed<3;++seed){
  cv::Mat image(size,CV_8UC1);cv::RNG rng(seed*7919+size.width*31+cap);rng.fill(image,cv::RNG::UNIFORM,0,256);
  if(!CustomSgbm::debug_gpu_features(image,cap,nullptr)){std::cerr<<"feature mismatch "<<size<<" cap="<<cap<<" seed="<<seed<<"\n";return 1;}
 }
 std::cout<<"GPU feature planes exact: sizes=4 caps=3 seeds=3 directions=natural+reverse\n";
}
