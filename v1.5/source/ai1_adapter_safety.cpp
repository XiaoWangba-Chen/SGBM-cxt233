#include <cstdlib>
#include "ai1_cl_faults.hpp"
#include "ace_unav/sensor/stereo_depth_adapter.hpp"
#include "uav_nav/framework/application/uav_application.hpp"
#include "calibration.hpp"
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <fstream>
#include <future>
#include <cstring>
#include <opencv2/imgproc.hpp>
namespace navigation=ace_unav::navigation;
using namespace ace_unav::sensor;
static std::promise<void>* post_started=nullptr;
static std::shared_future<void> post_release;
namespace ace_unav::sensor {
static bool fail_right_post=false;
void ai1_before_right_post(){
 if(fail_right_post){fail_right_post=false;throw std::runtime_error("AI1 injected right post");}
}
void ai1_worker_before_take(){}
void ai1_worker_stopping(){}
void ai1_before_left_post(){
 ++ai1_fault::posts;
 if(post_started){post_started->set_value();post_release.wait();}
 if(ai1_fault::fail_post){ai1_fault::fail_post=false;throw std::runtime_error("AI1 injected left worker");}
}
}
namespace ace_unav::sensor {void ai1_after_left_post(){++ai1_fault::post_ends;}}
static void require(bool b,const char*s){if(!b)throw std::runtime_error(s);}
static ImmutableImage image(const cv::Mat&m){ImmutableImage r;r.width=m.cols;r.height=m.rows;r.row_stride=m.cols;r.pixels=std::make_shared<const std::vector<uint8_t>>(m.data,m.data+m.total());return r;}
int main(int argc,char**argv)try{
 require(argc==3,"usage: ai1_adapter_safety CASE DATA");std::string test=argv[1],dir=argv[2];
 cv::setNumThreads(4);std::ifstream f(dir+"/pairs.txt");std::string file;std::getline(f,file);
 auto a=cv::imread(dir+"/left/"+file,0),b=cv::imread(dir+"/right/"+file,0);
 require(!a.empty()&&!b.empty(),"missing hover35");
 const bool overlap=std::getenv("V24_CPU_GPU_OVERLAP")&&std::string(std::getenv("V24_CPU_GPU_OVERLAP"))=="1";
 require(overlap,"adapter safety requires explicit overlap=1");
 for(int cycle=0;cycle<(test=="lifecycle"?3:1);++cycle){
  uav_nav::MockClock clock{uav_nav::TimePoint::from_nanoseconds(1000000000)};
  uav_nav::framework::UavApplication app{clock};
  navigation::DepthFrame output;
  StereoDepthAdapterConfig cfg;cfg.backend=StereoDepthBackend::CustomSgbm;cfg.custom_kernel=7;
  cfg.custom_stream_tile=32;cfg.custom_stream_ring=true;cfg.cl_work_group=16;cfg.cl_sgm_wg=16;cfg.cl_layout=4;cfg.retain_debug_images=true;
  if(cycle==1)cfg.minimum_disparity=16;
  auto calib=calibration(cycle==2?0.5:1.0);
  cv::Mat l=a,r=b;
  if(cycle==2){cv::resize(a,l,{408,304},0,0,cv::INTER_AREA);cv::resize(b,r,{408,304},0,0,cv::INTER_AREA);cfg.block_size=3;cfg.number_of_disparities=64;}
  auto& adapter=app.add<StereoDepthAdapter>(navigation::kModuleStereoDepthAdapter,clock,calib,cfg,
   [&app](uav_nav::TaskId id){return app.trigger(id);},[&](navigation::DepthFrame out){output=std::move(out);return true;});
  require(app.start(),"app.start failed");
  cv::Mat good_left,good_right,good_lr;navigation::DepthFrame good_depth;
  for(int frame=1;frame<=4;++frame){
   StereoImagePair pair;pair.camera0=image(l);pair.camera1=image(r);
   pair.calibration_version=calib.version;pair.frame_sequence=pair.camera0_image_sequence=pair.camera1_image_sequence=frame;
   pair.camera0_exposure_time=pair.camera1_exposure_time=clock.now();
   ai1_fault::reset();
   std::promise<void> began,release;
   auto began_future=began.get_future();
   bool fault=frame==2&&test!="lifecycle";
   if(fault){
    if(test=="left")ai1_fault::fail_write=2;
    if(test=="right"){
     ai1_fault::fail_read=2;post_started=&began;post_release=release.get_future().share();
     static std::future<void>* started_ptr;static std::promise<void>* release_ptr;
     started_ptr=&began_future;release_ptr=&release;
     ai1_fault::on_read_failure=[] {started_ptr->wait();release_ptr->set_value();};
    } // Left final read completed; right final read fails.
    if(test=="rightpost")fail_right_post=true;
    if(test=="worker")ai1_fault::fail_post=true;
   }
   auto accepted=adapter.submit(pair);require(accepted.accepted()&&accepted.task_scheduled,"submit failed");
   require(app.scheduler().notify_clock_changed_and_wait(std::chrono::seconds(30)).completed(),"scheduler timeout");
   post_started=nullptr;post_release={};
   auto stats=adapter.stats();
   if(fault){
    require(stats.processing_failures==1&&output.frame_sequence==1,"failed frame was published or lost failure");
    if(test=="left")require(ai1_fault::injections==1&&ai1_fault::posts==0,"left failed after post submit");
    if(test=="right")require(ai1_fault::injections==1&&(!overlap||(ai1_fault::posts==1&&ai1_fault::post_ends==1)),"right failure missed submitted left post");
    if(test=="worker")require(ai1_fault::posts==1,"worker hook not reached");
    require(ai1_fault::finishes>=1,"queue drain missing");
    if(test=="rightpost")require(!fail_right_post && ai1_fault::post_ends==1,"post join failed");
    std::cout<<"fault="<<test<<" posts="<<ai1_fault::posts<<" finishes="<<ai1_fault::finishes<<" failures="<<stats.processing_failures<<'\n';
   }else{
    require(output.frame_sequence==unsigned(frame),"next frame missing");
    const auto&p=adapter.last_profile();
    require(p.disparity.data!=p.right_disparity.data,"left/right Mat alias");
    if(frame==1){good_left=p.disparity.clone();good_right=p.right_disparity.clone();good_lr=p.lr_decisions.clone();good_depth=output;}
    else {
     require(output.sampled_pixels==good_depth.sampled_pixels&&output.matched_pixels==good_depth.matched_pixels&&output.valid_returns==good_depth.valid_returns&&output.hit_points_c0.size()==good_depth.hit_points_c0.size(),"recovery depth counts differ");
     for(size_t k=0;k<output.hit_points_c0.size();++k)require(std::memcmp(output.hit_points_c0[k].data(),good_depth.hit_points_c0[k].data(),3*sizeof(float))==0,"recovery depth floats differ");
     require(cv::countNonZero(good_lr!=p.lr_decisions)==0,"recovery LR differs");
     require(cv::countNonZero(good_left!=p.disparity)==0&&cv::countNonZero(good_right!=p.right_disparity)==0,"recovery Q4 differs");
    }
   }
  }
  // Calibration fixes the image shape: reject, then process next legal frame.
  StereoImagePair wrong;wrong.camera0=image(a);wrong.camera1=image(b);wrong.camera0.width-=1;
  wrong.calibration_version=calib.version;wrong.frame_sequence=wrong.camera0_image_sequence=wrong.camera1_image_sequence=99;
  auto status=adapter.submit(wrong);require(!status.accepted(),"shape accepted");
  std::cout<<"cycle="<<cycle<<" shape rejection="<<stereo_depth_submit_status_name(status.status)<<'\n';
  app.stop();app.join();app.stop();require(!app.start(),"framework unexpectedly restarted stopped application"); // Rebuild for next cycle.
 }
 std::cout<<"PASS adapter "<<test<<" real GPU, drain/propagation/recovery/lifecycle\n";
}catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}
