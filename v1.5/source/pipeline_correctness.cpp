#include "single_frame_pipeline.hpp"
#include "custom_sgbm.hpp"
#include <future>
#include <iostream>
#include <atomic>
using namespace ace_unav::sensor;
static void require(bool value,const char* message) { if(!value) throw std::runtime_error(message); }
int main() try {
    cv::setNumThreads(1);
    FixedWorker worker;
    // Force overlap without scheduler-sensitive sleeps: right must run while left post waits.
    {
        std::promise<void> post_started,right_started;
        auto post_ready=post_started.get_future(),right_ready=right_started.get_future();
        bool left_matched=false,right_finished=false,post_finished=false;
        auto timing=run_single_frame_pipeline(worker,[&]{left_matched=true;},[&]{
            post_ready.wait();right_started.set_value();right_finished=true;
        },[&]{require(left_matched,"post before readback");post_started.set_value();right_ready.wait();post_finished=true;},
        [&]{require(right_finished&&post_finished,"LR/right post before left join");});
        require(timing.host_overlap_ms>=0,"negative overlap");
    }
    {
        std::promise<void> started,release;
        auto ready=started.get_future(),go=release.get_future();
        auto t=run_single_frame_pipeline(worker,[]{},[&]{ready.wait();},
            [&]{started.set_value();go.wait();},[&]{release.set_value();},true);
        require(t.post_tail_ms>=t.worker_wait_ms,"parallel tail");
    }
    // Right failure still drains the captured left task, preserving frame lifetime.
    {
        std::promise<void> start;auto ready=start.get_future();std::atomic<bool> drained{false};
        bool caught=false;
        try {run_single_frame_pipeline(worker,[]{},[&]{ready.wait();throw std::runtime_error("right");},
            [&]{start.set_value();drained=true;},[]{throw std::runtime_error("post must not run");});}
        catch(const std::runtime_error& e){caught=std::string(e.what())=="right";}
        require(caught&&drained,"right error lost or worker not drained");
    }
    // Worker error propagates, and the same worker can run a later frame.
    bool caught=false;
    try {run_single_frame_pipeline(worker,[]{},[]{},[]{throw std::runtime_error("left post");},[]{});}
    catch(const std::runtime_error&e){caught=std::string(e.what())=="left post";}
    require(caught,"worker exception lost");
    int jobs=0;run_single_frame_pipeline(worker,[]{},[]{},[&]{++jobs;},[&]{++jobs;});require(jobs==2,"worker recovery failed");
    // Destructor must drain even a task which has not started yet.
    std::atomic<int> shutdown_jobs{0};{FixedWorker last;last.submit([&]{++shutdown_jobs;});}
    require(shutdown_jobs==1,"shutdown discarded pending task");
    // Exercise the exact post pipeline with real CPU matcher output and independent reference.
    // This tests lifecycle/output semantics; it is not OpenCL acceptance.
    detail::SpeckleWorkspace workspace;
    cv::RNG rng(54321);
    for(int i=0;i<80;++i){
        CustomSgbmConfig c;c.disparities=16;c.minimum_disparity=i%2?-16:0;
        c.speckle_size=i%3?5:0;c.block_size=i%2?3:5;
        cv::Mat a(5+i%9,33+i%11,CV_8U),b(a.size(),a.type());rng.fill(a,cv::RNG::UNIFORM,0,256);rng.fill(b,cv::RNG::UNIFORM,0,256);
        cv::Mat left,right,expected_left,expected_right;
        reference_sgm(a,b,c,expected_left);auto r=c;r.minimum_disparity=-c.minimum_disparity-c.disparities;
        reference_sgm(b,a,r,expected_right);c.defer_speckle=r.defer_speckle=true;
        CustomSgbm lm(c),rm(r);bool opt=i%2;
        auto post=[&](cv::Mat& d,const CustomSgbmConfig& cfg){workspace.prepare(d.total(),opt);workspace.apply(d,short((cfg.minimum_disparity-1)*16),cfg.speckle_size,cfg.speckle_range,opt);};
        run_single_frame_pipeline(worker,[&]{lm.compute(a,b,left);},[&]{rm.compute(b,a,right);},[&]{post(left,c);},[&]{post(right,r);});
        require(cv::countNonZero(left!=expected_left)==0,"left pipeline Q4 differs");
        require(cv::countNonZero(right!=expected_right)==0,"right pipeline Q4 differs");
    }
    std::cout<<"PASS pipeline ordering, drain, exceptions, shutdown, reuse; 80 CPU/reference stereo pairs exact (GPU untested)\n";
} catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
