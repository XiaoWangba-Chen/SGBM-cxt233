#pragma once
#include "custom_sgbm.hpp"
namespace ace_unav::sensor {
// Persistent full-volume prototype; no intermediate readbacks in full WTA mode.
class OpenClSgm {
public:
 OpenClSgm(); ~OpenClSgm();
 ClMetrics run(const uint8_t*,const uint8_t*,int,int,const CustomSgbmConfig&,bool,cv::Mat&,SgmDebug*,SgmDiagnostics*);
 cv::Mat debug_wta(const std::vector<int32_t>&,int,int,int,bool,int,cv::Mat&);
 const std::vector<int16_t>& sum16()const{return host16_;}
 const std::vector<int32_t>& sum32()const{return host32_;}
private:
 cl_device_id device_{};cl_context ctx_{};cl_command_queue queue_{};cl_program program_{};
 cl_kernel bt_{},bh_{},bv_{},path16_{},path32_{},wta16_{},wta32_{};
 cl_mem a_{},b_{},raw_{},horizontal_{},cost_{},sum_{},rolling_{},out_{},dbgL_{},dbgMin_{},dbgWta_{};
 std::vector<int16_t>host16_;std::vector<int32_t>host32_;
 std::vector<std::pair<cl_event,int>>events_;
 size_t bytes_{};std::string key_;ClMetrics metrics_;
 void clear();void buffer(cl_mem&,size_t);void launch(cl_kernel,size_t,size_t,int);
 void read(cl_mem,void*,size_t,bool=true);void wait();void profile();
};
}
