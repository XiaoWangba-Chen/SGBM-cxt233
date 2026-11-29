#include "custom_sgbm.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace ace_unav::sensor;
#if defined(__aarch64__)
static constexpr SgmKernel CpuVectorKernel=SgmKernel::Neon;
#else
static constexpr SgmKernel CpuVectorKernel=SgmKernel::Avx2;
#endif
static void equal(const cv::Mat&a,const cv::Mat&b,const std::string&what){int bad=cv::countNonZero(a!=b);if(bad)throw std::runtime_error(what+" disparity mismatch="+std::to_string(bad));}
static void check_cost(const cv::Mat&a,const cv::Mat&b,CustomSgbmConfig c,int tile,int layout,int wg,OpenClCost&gpu){
 SgmFeatures fa,fb;fa.prepare_match(a,c.prefilter_cap,false);fb.prepare_match(b,c.prefilter_cap,true);
 const int W=a.cols,H=a.rows,D=c.disparities,x0=std::max(0,c.minimum_disparity+D-1),N=std::min(W,W+c.minimum_disparity)-x0,r=c.block_size/2;
 // Independent image-based reference for all 12 feature planes: clamp neighbors before gradient.
 const cv::Mat ims[]={a,b};const SgmFeatures*fs[]={&fa,&fb};size_t p=a.total();
 for(int side=0;side<2;++side){auto px=[&](int y,int x){return int(ims[side].at<uchar>(std::clamp(y,0,H-1),std::clamp(x,0,W-1)));};
 auto val=[&](int y,int x,int ch){x=std::clamp(x,0,W-1);if(!ch)return px(y,x);int g=2*(px(y,x+1)-px(y,x-1))+px(y-1,x+1)-px(y-1,x-1)+px(y+1,x+1)-px(y+1,x-1);return std::clamp(g,-c.prefilter_cap,c.prefilter_cap)+c.prefilter_cap;};
 for(int ch=0;ch<2;++ch)for(int y=0;y<H;++y)for(int x=0;x<W;++x){int v=val(y,x,ch),l=(v+val(y,x-1,ch))/2,h=(v+val(y,x+1,ch))/2;int ex[]={v,std::min({v,l,h}),std::max({v,l,h})};for(int j=0;j<3;++j){size_t ix=size_t(ch*3+j)*p+size_t(y)*W+(side?W-1-x:x);if(fs[side]->planes()[ix]!=ex[j])throw std::runtime_error("feature clipping/border mismatch");}}}
 std::vector<uint8_t>raw;cpu_bt_volume(fa,fb,W,H,c.minimum_disparity,D,raw);
 gpu.begin(fa.planes().data(),fb.planes().data(),W,H,c.minimum_disparity,D,c.block_size,false,tile,layout,wg);
 for(int y=0;y<H;++y){auto*v=gpu.bt_row(y);for(size_t i=0;i<size_t(N)*D;++i)if(v[i]!=raw[size_t(y)*N*D+i])throw std::runtime_error("BT mismatch y="+std::to_string(y)+" x="+std::to_string(x0+i/D)+" d="+std::to_string(c.minimum_disparity+i%D)+" gpu="+std::to_string(v[i])+" cpu="+std::to_string(raw[size_t(y)*N*D+i]));}gpu.finish();
 // Independently summed horizontal and vertical boxes, with legal-center border replication.
 std::vector<int>horizontal(raw.size());
 for(int y=0;y<H;++y)for(int x=0;x<N;++x)for(int d=0;d<D;++d){int v=0;for(int dx=-r;dx<=r;++dx)v+=raw[(size_t(y)*N+std::clamp(x+dx,0,N-1))*D+d];horizontal[(size_t(y)*N+x)*D+d]=v;}
 gpu.begin(fa.planes().data(),fb.planes().data(),W,H,c.minimum_disparity,D,c.block_size,true,tile,layout,wg,true,true,true);
 for(int y=0;y<H;++y){auto*v=gpu.block_row(y);for(size_t i=0;i<size_t(N)*D;++i){int ex=0;for(int dy=-r;dy<=r;++dy)ex+=horizontal[size_t(std::clamp(y+dy,0,H-1))*N*D+i];if(v[i]!=ex)throw std::runtime_error("Block mismatch y="+std::to_string(y)+" x="+std::to_string(x0+i/D)+" d="+std::to_string(c.minimum_disparity+i%D)+" gpu="+std::to_string(v[i])+" cpu="+std::to_string(ex));}}gpu.finish();
}
int main(int argc,char**argv)try{
 cv::setNumThreads(1);OpenClCost gpu;cv::RNG rng(314159);int tests=0;
 for(int pattern=0;pattern<6;++pattern)for(int mind:{0,-16,3}){CustomSgbmConfig c;c.disparities=16;c.minimum_disparity=mind;c.speckle_size=5;cv::Mat a(13,43,CV_8U),b(a.size(),a.type());rng.fill(a,cv::RNG::UNIFORM,0,256);rng.fill(b,cv::RNG::UNIFORM,0,256);
 if(pattern==0){a.setTo(0);b.setTo(255);}if(pattern==1){a.setTo(73);b.setTo(73);}if(pattern==2)for(int y=0;y<a.rows;++y)for(int x=0;x<a.cols;++x)a.at<uchar>(y,x)=((x+y)%2)*255;
 if(pattern==3){a.setTo(0);b.setTo(0);a.col(0).setTo(255);b.col(b.cols-1).setTo(255);}if(pattern==4)c.prefilter_cap=1;if(pattern==5){c.disparities=7;c.block_size=3;}
 for(int layout:{1,4})check_cost(a,b,c,pattern%2?1:8,layout,64,gpu);
 cv::Mat ref,cpu,actual;reference_sgm(a,b,c,ref);CustomSgbm(c).compute(a,b,cpu);equal(ref,cpu,"reference/scalar");
 for(auto kernel:{CpuVectorKernel,SgmKernel::OpenClBt,SgmKernel::OpenClBlock}){c.kernel=kernel;c.cl_tile=8;c.cl_compact=true;CustomSgbm(c).compute(a,b,actual);equal(cpu,actual,"synthetic backend");}++tests;}
 for(int mind:{0,-256}){CustomSgbmConfig c;c.minimum_disparity=mind;c.disparities=256;c.block_size=15;c.p1=1800;c.p2=7200;cv::Mat a(5,300,CV_8U),b(a.size(),a.type());rng.fill(a,cv::RNG::UNIFORM,0,256);rng.fill(b,cv::RNG::UNIFORM,0,256);check_cost(a,b,c,1,4,128,gpu);cv::Mat expected,actual;reference_sgm(a,b,c,expected);c.kernel=SgmKernel::OpenClBlock;c.cl_compact=true;c.cl_tile=1;CustomSgbm(c).compute(a,b,actual);equal(expected,actual,"K15/D256 compact");++tests;}
 if(argc>1&&std::string(argv[1])=="--synthetic-only"){std::cout<<"PASS synthetic_reference_cases="<<tests<<" BT/Block/feature mismatches=0\n";return 0;}
 std::cout<<"synthetic_reference_cases="<<tests<<" raw/block/feature mismatches=0\n";
 std::ifstream pairs(std::string(argv[1])+"/pairs.txt");std::string name;int frames=0;
 CustomSgbmConfig base;CustomSgbm scalar(base);auto c=base;c.kernel=CpuVectorKernel;CustomSgbm avx(c);c.kernel=SgmKernel::OpenClBt;CustomSgbm bt(c);c.kernel=SgmKernel::OpenClBlock;CustomSgbm block(c);
 while(std::getline(pairs,name)){cv::Mat left=cv::imread(std::string(argv[1])+"/left/"+name,0),right=cv::imread(std::string(argv[1])+"/right/"+name,0);if(left.empty()||right.empty())throw std::runtime_error("image missing");
 for(int side=0;side<2;++side){auto a=side?right:left,b=side?left:right;c=base;c.minimum_disparity=side?-128:0;
 check_cost(a,b,c,32,frames%2?1:4,128,gpu);
 cv::Mat expected,actual;CustomSgbm(c).compute(a,b,expected);for(auto kernel:{CpuVectorKernel,SgmKernel::OpenClBt,SgmKernel::OpenClBlock}){c.kernel=kernel;c.cl_compact=true;CustomSgbm(c).compute(a,b,actual);equal(expected,actual,"hover35 "+name+" side="+std::to_string(side));}
 }++frames;std::cout<<"hover="<<frames<<" BT/Block/Q4 mismatches=0\n"<<std::flush;}
 if(frames!=35)throw std::runtime_error("expected hover35");std::cout<<"PASS hover35 both directions and all backend outputs exact\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
