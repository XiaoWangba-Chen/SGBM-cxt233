#include <cstdlib>
#include "opencl_sgm.hpp"
#include "ai1_cl_faults.hpp"
#include <iostream>
using namespace ace_unav::sensor;
static void require(bool b,const char* s){if(!b)throw std::runtime_error(s);}
static void equal(const cv::Mat&a,const cv::Mat&b){require(a.size()==b.size()&&a.type()==b.type()&&cv::countNonZero(a!=b)==0,"Q4 differs");}
int main(int argc,char**argv)try{
 require(argc==2,"usage: ai1_gpu_safety CASE");
 std::string test=argv[1];cv::setNumThreads(1);
 cv::RNG rng(786);cv::Mat a(15,176,CV_8U),b(a.size(),a.type());
 rng.fill(a,cv::RNG::UNIFORM,0,256);rng.fill(b,cv::RNG::UNIFORM,0,256);
 CustomSgbmConfig c;c.kernel=SgmKernel::OpenClSgmStreaming;c.disparities=128;
 c.streaming_tile=3;c.streaming_ring=true;c.cl_work_group=16;c.cl_sgm_wg=16;c.cl_layout=4;
 c.gpu_feature_frame_token=1;c.speckle_size=5;
 if(test.find("wide")!=std::string::npos)c.p2=40000;
 if(test=="feature-read2"||test=="feature-wait"||test=="debug-features-read2"||test=="debug-wta-wait"){
  OpenClSgm g;std::vector<uint8_t> x,y;
  if(test=="debug-features-read2")g.prepare_device_features(a.data,b.data,a.cols,a.rows,63);
  ai1_fault::reset();
  if(test=="feature-read2"||test=="debug-features-read2")ai1_fault::fail_read=2;
  else ai1_fault::fail_wait=1;
  bool caught=false;
  try{
   if(test=="debug-features-read2")g.debug_read_features(x,y,a.cols,a.rows);
   else if(test=="debug-wta-wait"){std::vector<int32_t> scores(128*8,9);cv::Mat best;g.debug_wta(scores,128,0,10,true,0,best);}
   else g.run_feature_generation(a.data,b.data,a.cols,a.rows,63,x,y);
  }catch(const std::exception&e){caught=true;std::cout<<"caught "<<e.what()<<'\n';}
  require(caught&&ai1_fault::injections==1&&ai1_fault::finishes>=2,"diagnostic did not drain");
  ai1_fault::reset();g.run_feature_generation(a.data,b.data,a.cols,a.rows,63,x,y);
  require(x.size()==a.total()*6&&y.size()==x.size(),"feature recovery missing");
 }else if(test=="shape-cache"){
  CustomSgbm matcher(c);
  for(int i=0;i<8;++i){
   cv::Mat l(9+i%3,176+i%2,CV_8U),r(l.size(),l.type()),out,expected;
   rng.fill(l,cv::RNG::UNIFORM,0,256);rng.fill(r,cv::RNG::UNIFORM,0,256);
   matcher.compute(l,r,out);reference_sgm(l,r,c,expected);equal(out,expected);
  }
 }else{
  bool debug=test!="upload2"&&test!="fast-wait"&&test!="flush"&&test!="fatal-drain"&&test!="profile";
  if(test=="nonstream-wait2"||test=="nonstream-paths-wide"){c.streaming_tile=0;c.kernel=SgmKernel::OpenClSgmWtaGpuFeatures;}
  if(test=="host-wait2"||test=="host-paths-wide")c.kernel=SgmKernel::OpenClSgmWta;
  CustomSgbm matcher(c);cv::Mat out,expected;SgmDebug dbg;
  ai1_fault::reset();
  if(test=="upload2")ai1_fault::fail_write=2;
  else if(test=="read2"||test=="read2-wide")ai1_fault::fail_read=2;
  else if(test=="flush")ai1_fault::fail_flush=1;
  else if(test=="profile")ai1_fault::fail_profile=3; // After an earlier event has been released.
  else if(test=="nonstream-paths-wide"||test=="host-paths-wide")ai1_fault::fail_wait=4;
  else if(test=="nonstream-wait2"||test=="host-wait2")ai1_fault::fail_wait=2;
  else ai1_fault::fail_wait=1;
  if(test=="fatal-drain")ai1_fault::fail_finish=true;
  bool caught=false;
  try{matcher.compute(a,b,out,nullptr,debug?&dbg:nullptr);}catch(const std::exception&e){caught=true;std::cout<<"caught "<<e.what()<<'\n';}
  require(test!="fatal-drain","fatal drain returned to caller");
  require(caught&&ai1_fault::injections==1&&ai1_fault::finishes>=2,"error did not drain");
  std::cout<<"drains="<<ai1_fault::finishes<<" reads="<<ai1_fault::reads<<" writes="<<ai1_fault::writes<<'\n';
  ai1_fault::reset();
  // Different input, same addresses/token: cache must be invalidated on failure.
  rng.fill(a,cv::RNG::UNIFORM,0,256);rng.fill(b,cv::RNG::UNIFORM,0,256);
  matcher.compute(a,b,out);reference_sgm(a,b,c,expected);equal(out,expected);
 }
 std::cout<<"PASS "<<test<<" real OpenCL + executable-only injection; recovery exact where applicable\n";
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}
