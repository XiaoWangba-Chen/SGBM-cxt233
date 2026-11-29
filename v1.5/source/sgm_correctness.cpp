#include "custom_sgbm.hpp"
#include <opencv2/imgcodecs.hpp>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace ace_unav::sensor;
#if defined(__aarch64__)
static constexpr SgmKernel CpuVectorKernel=SgmKernel::Neon;
#else
static constexpr SgmKernel CpuVectorKernel=SgmKernel::Avx2;
#endif
static uint64_t checked=0;
void equal(const cv::Mat&a,const cv::Mat&b,const char*stage){for(int y=0;y<a.rows;++y)for(int x=0;x<a.cols;++x)if(a.at<short>(y,x)!=b.at<short>(y,x))throw std::runtime_error(std::string(stage)+" y="+std::to_string(y)+" x="+std::to_string(x));}
void vector_equal(const std::vector<int>&a,const std::vector<int>&b,int N,int D,int x0,int mind,const std::string&stage){if(a.size()!=b.size())throw std::runtime_error(stage+" size");for(size_t i=0;i<a.size();++i){if(a[i]!=b[i])throw std::runtime_error(stage+" y="+std::to_string(i/(N*D))+" x="+std::to_string(x0+(i/D)%N)+" d="+std::to_string(mind+i%D)+" CPU="+std::to_string(a[i])+" GPU="+std::to_string(b[i]));}checked+=a.size();}
void test(const cv::Mat&a,const cv::Mat&b,CustomSgbmConfig c,bool small,int index){
 int D=c.disparities,x0=std::max(0,c.minimum_disparity+D-1),N=std::min(a.cols,a.cols+c.minimum_disparity)-x0;
 cv::Mat cpu,selected;SgmDebug expected;SgmDiagnostics cd;CustomSgbm(c).compute(a,b,cpu,nullptr,&expected,&selected,&cd);
 if(small){SgmDebug r;cv::Mat ref;reference_sgm(a,b,c,ref,&r);equal(cpu,ref,"reference Q4");vector_equal(expected.cost,r.cost,N,D,x0,c.minimum_disparity,"reference cost");vector_equal(expected.sum,r.sum,N,D,x0,c.minimum_disparity,"reference S");for(int d=0;d<3;++d)vector_equal(expected.directions[d],r.directions[d],N,D,x0,c.minimum_disparity,"reference Lr");}
 {cv::Mat av;auto avc=c;avc.kernel=CpuVectorKernel;SgmDebug ad;CustomSgbm(avc).compute(a,b,av,nullptr,&ad);equal(cpu,av,"CPU vector Q4");{vector_equal(expected.cost,ad.cost,N,D,x0,c.minimum_disparity,"CPU vector cost");vector_equal(expected.sum,ad.sum,N,D,x0,c.minimum_disparity,"CPU vector S");for(int d=0;d<3;++d)vector_equal(expected.directions[d],ad.directions[d],N,D,x0,c.minimum_disparity,"CPU vector Lr");}}
 if(std::getenv("SGBM_CORRECTNESS_STREAMING")){auto g=c;g.kernel=SgmKernel::OpenClSgmStreaming;g.streaming_tile=std::stoi(std::getenv("SGBM_STREAM_TILE")?std::getenv("SGBM_STREAM_TILE"):"128");g.streaming_ring=std::getenv("SGBM_STREAM_RING")&&std::string(std::getenv("SGBM_STREAM_RING"))!="0";if(auto*p=std::getenv("SGBM_CL_WG"))g.cl_work_group=std::stoi(p);if(auto*p=std::getenv("SGBM_CL_LAYOUT"))g.cl_layout=std::stoi(p);if(auto*p=std::getenv("SGBM_SGM_WG"))g.cl_sgm_wg=std::stoi(p);cv::Mat actual,sel;SgmDebug got;SgmDiagnostics gd;CustomSgbm(g).compute(a,b,actual,nullptr,&got,&sel,&gd);vector_equal(expected.cost,got.cost,N,D,x0,c.minimum_disparity,"stream Block C");vector_equal(expected.sum,got.sum,N,D,x0,c.minimum_disparity,"stream S");for(int d=0;d<3;++d){vector_equal(expected.directions[d],got.directions[d],N,D,x0,c.minimum_disparity,"stream Lr dir="+std::to_string(d));for(size_t p=0;p<size_t(a.rows)*N;++p){int m=*std::min_element(expected.directions[d].begin()+p*D,expected.directions[d].begin()+(p+1)*D);if(m!=got.minima[d*size_t(a.rows)*N+p])throw std::runtime_error("stream minimum dir="+std::to_string(d)+" pixel="+std::to_string(p));++checked;}}equal(cd.wta,gd.wta,"stream raw argmin");equal(cd.unique,gd.unique,"stream uniqueness/subpixel");equal(selected,sel,"stream pre-speckle");equal(cpu,actual,"stream speckle Q4/mask");std::cout<<"case="<<index<<" H="<<a.rows<<" W="<<a.cols<<" D="<<D<<" minD="<<c.minimum_disparity<<" streaming_tile="<<g.streaming_tile<<" exact_intermediate_and_Q4=1 mismatches=0\n"<<std::flush;return;}
 // Small: all structures, WTA layouts and narrow/wide arithmetic. Real: alternating
 // full and tiled scans over all pixels, all path states, not sampled locations.
 int variants=small?4:1;
 for(int variant=0;variant<variants;++variant){auto g=c;g.kernel=std::getenv("SGBM_CORRECTNESS_GPU_FEATURES")?SgmKernel::OpenClSgmWtaGpuFeatures:SgmKernel::OpenClSgmWta;g.cl_layout=4;g.cl_sgm_wg=std::getenv("SGBM_SGM_WG")?std::stoi(std::getenv("SGBM_SGM_WG")):(small?(variant%2?32:64):128);g.cl_sgm_tile=small?(variant>=2?5:0):(index%2?32:0);g.cl_wta_layout=small?variant%2:index%2;
 cv::Mat actual,sel;SgmDebug got;SgmDiagnostics gd;CustomSgbm(g).compute(a,b,actual,nullptr,&got,&sel,&gd);
 vector_equal(expected.cost,got.cost,N,D,x0,c.minimum_disparity,"Block/narrowed input");vector_equal(expected.sum,got.sum,N,D,x0,c.minimum_disparity,"S");
 for(int dir=0;dir<3;++dir){vector_equal(expected.directions[dir],got.directions[dir],N,D,x0,c.minimum_disparity,"Lr dir="+std::to_string(dir));for(size_t p=0;p<size_t(a.rows)*N;++p){int m=*std::min_element(expected.directions[dir].begin()+p*D,expected.directions[dir].begin()+(p+1)*D);if(m!=got.minima[dir*size_t(a.rows)*N+p])throw std::runtime_error("minimum path dir="+std::to_string(dir)+" pixel="+std::to_string(p));++checked;}}
 equal(cd.wta,gd.wta,"argmin/tie");equal(cd.unique,gd.unique,"uniqueness/subpixel");equal(selected,sel,"pre-speckle");equal(cpu,actual,"speckle Q4/mask");
 }
 if(small){auto g=c;g.kernel=SgmKernel::OpenClSgm;g.cl_sgm_tile=5;cv::Mat actual;CustomSgbm(g).compute(a,b,actual);equal(cpu,actual,"clsgm CPU WTA");}
 std::cout<<"case="<<index<<" H="<<a.rows<<" W="<<a.cols<<" D="<<D<<" minD="<<c.minimum_disparity<<" K="<<c.block_size<<" P2="<<c.p2<<" exact_elements="<<checked<<" mismatches=0\n"<<std::flush;
}
int main(int argc,char**argv)try{
 cv::setNumThreads(1);cv::RNG rng(314159);int id=0;
 for(int pattern=0;pattern<10;++pattern)for(int mind:{0,-16,3}){CustomSgbmConfig c;c.disparities=16;c.minimum_disparity=mind;c.speckle_size=5;cv::Mat a(13,43,CV_8U),b(a.size(),a.type());rng.fill(a,cv::RNG::UNIFORM,0,256);rng.fill(b,cv::RNG::UNIFORM,0,256);
 if(pattern==0){a.setTo(0);b.setTo(255);}if(pattern==1){a.setTo(73);b.setTo(73);}if(pattern==2)for(int y=0;y<a.rows;++y)for(int x=0;x<a.cols;++x)a.at<uchar>(y,x)=((x+y)%2)*255;
 if(pattern==3){a.setTo(0);b.setTo(0);a.col(0).setTo(255);b.col(b.cols-1).setTo(255);}if(pattern==4)c.prefilter_cap=1;if(pattern==5){c.disparities=7;c.block_size=3;}if(pattern==6){c.p1=10000;c.p2=100000;c.uniqueness=100;}if(pattern==7){c.disparities=2;c.uniqueness=0;c.p1=0;c.p2=0;}
 if(pattern==8)c.p2=6197;if(pattern==9)c.p2=6198;test(a,b,c,true,id++);}
 for(int mind:{0,-256}){CustomSgbmConfig c;c.minimum_disparity=mind;c.disparities=256;c.block_size=15;c.p1=1800;c.p2=7200;cv::Mat a(5,300,CV_8U),b(a.size(),a.type());rng.fill(a,cv::RNG::UNIFORM,0,256);rng.fill(b,cv::RNG::UNIFORM,0,256);test(a,b,c,true,id++);}
 // D=128 coverage across narrow (int16) and wide (int32) branches, odd/even/minimal N, and tile boundaries.
 for(bool wide:{false,true})for(int cols:{129,130,171})for(int mind:{0,-128}){
  CustomSgbmConfig c;c.disparities=128;c.minimum_disparity=mind;c.block_size=5;c.speckle_size=5;
  c.p1=wide?1800:200;c.p2=wide?40000:800;
  cv::Mat a(9,cols,CV_8U),b(a.size(),a.type());rng.fill(a,cv::RNG::UNIFORM,0,256);rng.fill(b,cv::RNG::UNIFORM,0,256);
  test(a,b,c,true,id++);
 }
 std::cout<<"PASS synthetic cases="<<id<<"\n";
 if(argc<2)return 0;std::string root=argv[1];std::ifstream pairs(root+"/pairs.txt");if(!pairs)throw std::runtime_error("pairs missing");std::string file;int frames=0;
 while(std::getline(pairs,file)){auto a=cv::imread(root+"/left/"+file,0),b=cv::imread(root+"/right/"+file,0);if(a.empty()||b.empty())throw std::runtime_error("image missing");for(int side=0;side<2;++side){CustomSgbmConfig c;c.minimum_disparity=side?-128:0;test(side?b:a,side?a:b,c,false,id++);}++frames;}
 if(frames!=35)throw std::runtime_error("expected35");std::cout<<"PASS hover35 both sides exact_elements="<<checked<<"\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
