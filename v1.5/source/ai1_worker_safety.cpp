#include "single_frame_pipeline.hpp"
#include <future>
#include <atomic>
#include <iostream>
using namespace ace_unav::sensor;
static std::shared_future<void> gate;
static std::promise<void>* stopping=nullptr;
void ace_unav::sensor::ai1_worker_stopping(){if(stopping)stopping->set_value();}
void ace_unav::sensor::ai1_worker_before_take(){if(gate.valid())gate.wait();}
static void require(bool b,const char* s){if(!b)throw std::runtime_error(s);}
int main()try{
 // Worker is gated before it can take the pending job. Destroy on another
 // thread, release gate after destructor started, and verify pending work ran.
 std::promise<void> release,destructing;gate=release.get_future().share();
 std::atomic<int> jobs{0};
 auto w=std::make_unique<FixedWorker>();w->submit([&]{++jobs;});
 stopping=&destructing;
 auto done=std::async(std::launch::async,[w=std::move(w),&destructing]()mutable{w.reset();});
 destructing.get_future().wait();release.set_value();done.get();stopping=nullptr;require(jobs==1,"pending dropped");
 gate={};
 // Running job owns borrowed frame until destructor's join completes.
 std::promise<void> running,finish;auto can_finish=finish.get_future();
 w=std::make_unique<FixedWorker>();w->submit([&]{running.set_value();can_finish.wait();++jobs;});
 running.get_future().wait();
 auto drained=std::async(std::launch::async,[w=std::move(w)]()mutable{w.reset();});
 require(drained.wait_for(std::chrono::milliseconds(20))==std::future_status::timeout,"destructor did not join");
 finish.set_value();drained.get();require(jobs==2,"running not drained");
 FixedWorker worker;int posts=0;bool caught=false;
 try{run_single_frame_pipeline(worker,[]{throw std::runtime_error("left");},[]{},[&]{++posts;},[&]{++posts;});}
 catch(const std::runtime_error&e){caught=std::string(e.what())=="left";}
 require(caught&&posts==0,"left error submitted post");
 std::cout<<"PASS deterministic pending/running destruction, left-before-submit failure (CPU scheduling only)\n";
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
