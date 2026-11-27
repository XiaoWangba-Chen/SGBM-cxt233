#pragma once
#include "custom_sgbm.hpp"
#include <limits>
namespace ace_unav::sensor {
class OpenClRuntime;
// Persistent full-volume prototype; no intermediate readbacks in full WTA mode.
class OpenClSgm {
public:
 OpenClSgm(); ~OpenClSgm();
 ClMetrics run(const uint8_t*,const uint8_t*,int,int,const CustomSgbmConfig&,bool,cv::Mat&,SgmDebug*,SgmDiagnostics*);
 ClMetrics run_feature_generation(const uint8_t*,const uint8_t*,int,int,int,
                                 std::vector<uint8_t>&,std::vector<uint8_t>&);
 ClMetrics prepare_device_features(const uint8_t*,const uint8_t*,int,int,int);
 ClMetrics run_with_gpu_features(const uint8_t*,const uint8_t*,int,int,const CustomSgbmConfig&,bool,cv::Mat&,SgmDebug*,SgmDiagnostics*);
 void debug_read_features(std::vector<uint8_t>&,std::vector<uint8_t>&,int,int,const uint8_t* left=nullptr,const uint8_t* right=nullptr);
 cv::Mat debug_wta(const std::vector<int32_t>&,int,int,int,bool,int,cv::Mat&);
 const std::vector<int16_t>& sum16()const{return host16_;}
 const std::vector<int32_t>& sum32()const{return host32_;}
private:
 std::shared_ptr<OpenClRuntime> runtime_;cl_device_id device_{};cl_context ctx_{};cl_command_queue queue_{};cl_program program_{};
 cl_kernel bt_{},bh_{},bv_{},path16_{},path32_{},pathRed16_{},pathRed32_{},pathWiScalar16_{},pathWiScalar32_{},pathWiVec16_{},pathWiVec32_{};
 cl_kernel pathSub4_16_{},pathSub8_16_{},pathSub16_16_{},pathSub32_16_{},pathSub4_32_{},pathSub8_32_{},pathSub16_32_{},pathSub32_32_{},pathBidirH16_{},pathBidirH32_{};
 cl_kernel wta16_{},wta32_{},wtaTile16_{},wtaTile32_{},bhStream_{},feature_center_{},feature_bounds_{};
 cl_mem a_{},b_{},feature_a_{},feature_b_{},bt_scratch_{},raw_{},horizontal_{},cost_{},sum_{},rolling_{},rolling_min_{},haloRing_{},out_{},dbgL_{},dbgMin_{},dbgWta_{};
 std::vector<int16_t>host16_;std::vector<int32_t>host32_;
 std::vector<std::pair<cl_event,int>>events_;
 size_t bytes_{};std::string key_;ClMetrics metrics_;
 bool resident_features_{false};
 const uint8_t *host_left_{},*host_right_{};
 int last_feature_min_d_{std::numeric_limits<int>::min()};
 std::uint64_t last_feature_frame_token_{};
 void clear();void buffer(cl_mem&,size_t);void launch(cl_kernel,size_t,size_t,int);
 void dispatch_sgm_direction(bool narrow,cl_mem cost_buf,cl_mem sum_buf,cl_mem rolling_buf,int N,int rows_h,int D,int dir,int start,int stop,int p1,int p2,bool debug,bool carry,bool save_rolling,int default_wg);
 void read(cl_mem,void*,size_t,bool=true);void wait();void profile();
};
}
