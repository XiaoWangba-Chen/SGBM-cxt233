#pragma once
#include "custom_sgbm.hpp"
#include <limits>
#include <exception>
namespace ace_unav::sensor {
class OpenClRuntime;
// Persistent full-volume and streaming OpenCL SGM/WTA pipeline (V2.3 integrated).
class OpenClSgm {
public:
 struct SgmEnvPlan {
  int host_opt{},light_events{},profile{},omit_bt_scratch{};
  int bidir_h{},bidir_h_v27{},bidir_h_v28_h5{},coal_cfg{},prefetch_c{},exp_trans_c{},fuse_wta{},ud_neighbor_local{},want_rmin{},min_wgs_per_cu{6};
  int mode_d[3]{},wg_d[3]{},sub_d[3]{},wg_bidir{};
  bool sub_v_explicit{false};
  int ai1_bt_vec4{},ai1_block_vec4{},ai1_wta_top4{},ai1_bt_h_fused{},ai1_bt_local8{};
  int ai1_bt_reg_x{1},ai1_slide_x{1},ai1_slide_y{1},ai1_wta_coop{0},box_v_vec4{0};
 };
 struct KernelResInfo {
  size_t max_wg{256},pref_multiple{8};
  cl_ulong local_mem{},private_mem{};
 };
 OpenClSgm(); ~OpenClSgm();
 // Successful drain permits reuse after cache invalidation. Failure is fail-stop
 // (exit 86): host pointer completion cannot be established on a failed device.
 void drain_after_error() noexcept;
private:
 // Declare AFTER the innermost owner of each borrowed target.
 struct ErrorDrain {
  OpenClSgm& owner;
  int exceptions{std::uncaught_exceptions()};
  explicit ErrorDrain(OpenClSgm& o) noexcept : owner(o) {}
  ~ErrorDrain() noexcept { if(std::uncaught_exceptions()>exceptions) owner.drain_after_error(); }
 };
public:
 // Serialized use only: no concurrent calls or concurrent reconfiguration.
 ClMetrics run(const uint8_t*,const uint8_t*,int,int,const CustomSgbmConfig&,bool,cv::Mat&,SgmDebug*,SgmDiagnostics*);
 ClMetrics run_feature_generation(const uint8_t*,const uint8_t*,int,int,int,
                                 std::vector<uint8_t>&,std::vector<uint8_t>&);
 ClMetrics prepare_device_features(const uint8_t*,const uint8_t*,int,int,int);
 ClMetrics run_with_gpu_features(const uint8_t*,const uint8_t*,int,int,const CustomSgbmConfig&,bool,cv::Mat&,SgmDebug*,SgmDiagnostics*,PairOutput* = nullptr);
 void debug_read_features(std::vector<uint8_t>&,std::vector<uint8_t>&,int,int,const uint8_t* left=nullptr,const uint8_t* right=nullptr);
 cv::Mat debug_wta(const std::vector<int32_t>&,int,int,int,bool,int,cv::Mat&);
 struct BidirHDebugOut {
  std::vector<int16_t> sum, dir0, dir1;
  std::vector<int32_t> min0, min1;
  std::string eff_kernel;
  int flags{}, wg{}, calls{}, dir1_early_returns{};
  cl_ulong local_mem{}, private_mem{};
 };
 BidirHDebugOut debug_bidir_h(const std::vector<int16_t>& cost,int N,int rows_h,int p1,int p2,bool debug,int wg_h0,int prefetch_c,int v27_mode,bool reuse_same_buf=false);
 const std::vector<int16_t>& sum16()const{return host16_;}
 const std::vector<int32_t>& sum32()const{return host32_;}
private:
 std::shared_ptr<OpenClRuntime> runtime_;cl_device_id device_{};cl_context ctx_{};cl_command_queue queue_{},queue_fast_{},active_q_{};cl_program program_{};
 cl_ulong dev_local_mem_{32768};cl_uint dev_cu_{1};
 KernelResInfo kinfo_wta8_16_{},kinfo_wta8_16_n_{},kinfo_wta16_16_{},kinfo_wta8_32_{},kinfo_grp8_16_{},kinfo_grp16_16_{},kinfo_grp8_32_{};
 cl_event last_sync_event_{};
 cl_mem segments_{},columns_{};
 int segment_count_{},column_count_{};
 cl_kernel slide_h_{},slide_v_{};
 cl_mem pair_counts_{},right_cost_{},right_sum_{},right_dbgL_{},right_dbgMin_{},right_roll_{},right_min_{},right_out_{},right_halo_{};
 cl_kernel gather_{},patch_{},control_h_{},control_v_{};
 ClMetrics right_metrics_{};
 cl_kernel v2_kernel_{};
 cl_kernel experimental_kernel(const char* option,const char* name);
 bool use_v2_{};
 int fused_calls_{};
 bool track_events_{true},omit_inorder_wait_{false};
 struct BidirArgCache { cl_kernel k{}; cl_mem cost{},sum{},dbgL{},dbgMin{}; int N{-1},rows_h{-1},p1{-1},p2{-1},debug{-1},flags{-1}; } bidir_cache_{};
 struct SubArgCache { cl_kernel k{}; cl_mem cost{},sum{},roll{},rmin{},dbgL{},dbgMin{}; int N{-1},rows_h{-1},dir{-1},start{-1},stop{-1},p1{-1},p2{-1},debug{-1},carry{-1},save_roll{-1},lines{-1},use_rmin{-1},flags{-1}; } sub_cache_{};
 struct UdWtaArgCache { cl_kernel k{}; cl_mem cost{},sum{},roll{},rmin{},out{},rawOut{},dbgL{},dbgMin{}; int W{-1},N{-1},rows_h{-1},x0{-1},mind{-99999},uniq{-1},rowBase{-1},start{-1},stop{-1},p1{-1},p2{-1},debug{-1},diag_wta{-1},carry{-1},save_roll{-1},use_rmin{-1},flags{-1}; } udwta_cache_{};
 struct UdGrpArgCache { cl_kernel k{}; cl_mem cost{},sum{},roll{},rmin{},grp{},dbgL{},dbgMin{}; int N{-1},rows_h{-1},start{-1},stop{-1},p1{-1},p2{-1},debug{-1},carry{-1},save_roll{-1},use_rmin{-1},flags{-1}; } udgrp_cache_{};
 struct WtaSlimArgCache { cl_kernel k{}; cl_mem grp{},out{},rawOut{}; int W{-1},N{-1},x0{-1},mind{-99999},uniq{-1},tileRows{-1},rowBase{-1},diag_wta{-1},grp_lanes{-1}; } wtaslim_cache_{};
 // AI1 BT / Block / standalone WTA kernels + baseline kernels
 cl_kernel bt_{},btVec4_{},btHfused_{},btHlocal_{},btHregister_{};
 cl_kernel bh_{},bhVec4_{},bhStream_{},bhStreamVec4_{},bhStreamSlide_{};
 cl_kernel bv_{},bvStreamSlide_{},bvStreamSlideVec4_{};
 cl_kernel feature_center_{},feature_bounds_{};
 cl_kernel wta16_{},wta32_{},wtaTop4_16_{},wtaTop4_32_{};
 cl_kernel wtaTile16_{},wtaTile32_{},wtaTileTop4_16_{},wtaTileTop4_32_{},wtaTileCoop16_{},wtaTileCoop32_{};
 // AI2 SGM / Fused SGM+WTA / Slim WTA kernels + baseline path kernels
 cl_kernel path16_{},path32_{},pathRed16_{},pathRed32_{},pathWiScalar16_{},pathWiScalar32_{},pathWiVec16_{},pathWiVec32_{};
 cl_kernel pathSub4_16_{},pathSub8_16_{},pathSub16_16_{},pathSub32_16_{},pathSub4_32_{},pathSub8_32_{},pathSub16_32_{},pathSub32_32_{},pathBidirH16_{},pathBidirH32_{};
 cl_kernel transposeCost16_{},transposeCost32_{},pathSub8Coal16_{},pathSub8Coal32_{},pathBidirCoalH16_{},pathBidirCoalH32_{};
 cl_kernel pathBidirCoalH16_h3_{},pathBidirCoalH16_h12_{},pathBidirCoalH16_h12_dual_{};
 struct HorizTrace {
  std::string req_kernel{"none"}, eff_kernel{"none"}, reject_reason{"none"};
  int flags{-1}, wg{0}, rows_per_wg{0}, first_tile_rows{0}, last_tile_rows{0}, calls{0}, dir1_early_returns{0};
  int h5_merged_calls{0}, h5_tail_calls{0};
  cl_ulong local_mem{0}, private_mem{0};
 } horiz_trace_{}, right_horiz_trace_{};
 cl_kernel pathUdWta8_16_{},pathUdWta8_16_n_{},pathUdWta16_16_{},pathUdWta8_32_{};
 cl_kernel pathUdGrp8_16_{},pathUdGrp16_16_{},pathUdGrp8_32_{},wtaSlim16_{},wtaSlim32_{};
 cl_mem a_{},b_{},feature_a_{},feature_b_{},bt_scratch_{},raw_{},horizontal_{},cost_{},cost_t_{},sum_{},rolling_{},rolling_min_{},haloRing_{},out_{},dbgL_{},dbgMin_{},dbgWta_{};
 std::vector<int16_t>host16_;std::vector<int32_t>host32_;
 std::vector<std::pair<cl_event,int>>events_;
 size_t bytes_{};std::string key_,last_cfg_trace_;ClMetrics metrics_;
 bool resident_features_{false};
 const uint8_t *host_left_{},*host_right_{};
 int last_feature_min_d_{std::numeric_limits<int>::min()};
 std::uint64_t last_feature_frame_token_{};
 void clear();void reset_arg_caches();void buffer(cl_mem&,size_t);void launch(cl_kernel,size_t,size_t,int);
 SgmEnvPlan make_sgm_plan(int default_wg)const;
 int resolve_fusion_strategy(const SgmEnvPlan& plan,bool full,bool narrow,int D,int K,int p2,int paths,bool can_grp,int& out_sub_wg)const;
 void dispatch_sgm_direction(const SgmEnvPlan& plan,bool narrow,cl_mem cost_buf,cl_mem sum_buf,cl_mem rolling_buf,int N,int rows_h,int D,int dir,int start,int stop,int p1,int p2,bool debug,bool carry,bool save_rolling);
 void dispatch_sgm_ud_wta(const SgmEnvPlan& plan,bool narrow,int sub_wg_sel,bool inline_border,cl_mem cost_buf,cl_mem sum_buf,cl_mem rolling_buf,int W,int N,int rows_h,int x0,int mind,int uniqueness,int rowBase,int start,int stop,int p1,int p2,bool debug,bool diag_wta,bool carry,bool save_rolling);
 void dispatch_sgm_ud_grp(const SgmEnvPlan& plan,bool narrow,int sub_wg_sel,cl_mem cost_buf,cl_mem sum_buf,cl_mem rolling_buf,cl_mem grp_buf,int N,int rows_h,int start,int stop,int p1,int p2,bool debug,bool carry,bool save_rolling);
 void dispatch_wta_slim(const SgmEnvPlan& plan,bool narrow,int grp_lanes,cl_mem grp_buf,int W,int N,int x0,int mind,int uniqueness,int tileRows,int rowBase,bool diag_wta,int wta_wg);
 void fill_wta_borders(size_t pixels,int mind,bool diag_wta);
 void read(cl_mem,void*,size_t,bool=true);void wait();void profile();
};
}
