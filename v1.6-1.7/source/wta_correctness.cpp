#include "opencl_sgm.hpp"
#include <iostream>
#include <random>
#include <stdexcept>
using namespace ace_unav::sensor;
int main()try{OpenClSgm gpu;std::mt19937 rng(271828);size_t cases=0,neg=0,pos=0,ties=0,reject=0;
 for(int D:{2,7,16,128,256})for(int mind:{0,-128,3})for(int unique:{0,10,100})for(bool narrow:{true,false}){
  const int pixels=101;std::vector<int32_t>s(pixels*D);cv::Mat ref(1,pixels,CV_16S),bestref(1,pixels,CV_16S);
  for(int x=0;x<pixels;++x){int* c=s.data()+x*D;for(int d=0;d<D;++d)c[d]=rng()%(narrow?16000:712625);if(x==0)std::fill(c,c+D,100);if(x==1)std::fill(c,c+D,0);
   if(x>=2&&x<8&&D>2){std::fill(c,c+D,600);c[1]=100;c[0]=120+(x%3)*10;c[2]=125+(x%2)*17;}
   int best=std::min_element(c,c+D)-c,mc=c[best];bestref.at<short>(0,x)=(best+mind)*16;
   if(std::count(c,c+D,mc)>1)++ties;
   bool accept=true;for(int d=0;d<D;++d)if(std::abs(d-best)>1&&c[d]*(100-unique)<mc*100)accept=false;
   int q=0;if(accept&&best>0&&best+1<D){int den=std::max(1,c[best-1]+c[best+1]-2*mc);q=std::clamp((c[best-1]-c[best+1])*8/den,-8,8);}
   if(q<0)++neg;if(q>0)++pos;if(!accept)++reject;
   ref.at<short>(0,x)=accept?(best+mind)*16+q:(mind-1)*16;
  }
  for(int layout:{0,1}){cv::Mat best;auto out=gpu.debug_wta(s,D,mind,unique,narrow,layout,best);if(cv::countNonZero(out!=ref)||cv::countNonZero(best!=bestref))throw std::runtime_error("WTA crafted score mismatch D="+std::to_string(D));cases+=pixels;}
 }
 std::cout<<"PASS crafted WTA pixels="<<cases<<" ties="<<ties<<" negative_subpixel="<<neg<<" positive_subpixel="<<pos<<" rejected="<<reject<<" narrow/wide layouts0/1 exact\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
