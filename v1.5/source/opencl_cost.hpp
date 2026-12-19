#pragma once
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <array>
#include <cstdint>
#include <string>
#include <vector>
namespace ace_unav::sensor {
struct ClMetrics {
 double h2d_ms{}, feature_ms{}, bt_ms{}, block_ms{}, bt_block_fused_ms{}, d2h_ms{}, wait_ms{}, enqueue_ms{};
 double gather_ms{},patch_ms{};
 double box_h_ms{}, box_v_ms{}, device_copy_ms{};
 double path0_ms{}, path1_ms{}, path2_ms{}, wta_ms{};
 double all_event_sum_ms{}, kern_event_sum_ms{}, transfer_copy_ms{}, gpu_span_ms{}, gpu_gap_ms{};
 std::uint64_t profiled_events{}, min_event_start_ns{}, max_event_end_ns{};
 bool has_event_span{false};
 std::uint64_t device_bytes{}, launches{}, bt_rows{}, horizontal_rows{}, halo_repeat_rows{}, device_copy_bytes{}, device_copies{};
 std::uint64_t h2d_bytes{}, d2h_bytes{}; int reads{}, waits{}, writes{};
 bool events_profiled{false}, bt_scratch_allocated{true}, fast_queue_active{false};
 int active_fmode{0}, active_fuse_sub_wg{0}, active_bt_fusion_x{1}, active_slide_x{1}, active_slide_y{1}, active_wta_coop{0};
 int active_bidir_h{0}, active_mode_h0{0}, active_mode_h1{0}, active_mode_v{0}, active_ring{0};
};
// A persistent, explicitly selected OpenCL 1.2 cost producer. No CPU fallback.
class OpenClCost {
 public:
 OpenClCost(); ~OpenClCost();
 OpenClCost(const OpenClCost&)=delete; OpenClCost& operator=(const OpenClCost&)=delete;
 void begin(const std::uint8_t* source,const std::uint8_t* reversed_target,
            int w,int h,int mind,int disparities,int block,bool gpu_block,
            int tile_rows=32,int layout=1,int work_group=128,bool prefetch=true,bool readout=true,bool compact=false);
 // Consume rows in increasing order; repeated clamped edge rows are allowed.
 const std::uint8_t* bt_row(int y);
 const std::int32_t* block_row(int y);
 ClMetrics finish();
 const ClMetrics& metrics() const { return metrics_; }
 std::size_t device_bytes() const {return device_bytes_;}
 std::string device_name;
 // Resident feature buffers, real completed kernel events, optionally no download.
 ClMetrics resident_trial(int repeats,bool download);
 private:
 struct Slot {cl_mem raw{},horizontal{},output{};cl_event ready{};int y=-1,rows=0;std::vector<std::uint8_t> bt;std::vector<std::int32_t> block;std::vector<std::uint16_t> compact;};
 struct Event {cl_event handle{};int kind=0;};
 cl_device_id device_{};cl_context context_{};cl_command_queue queue_{};cl_program program_{};
 cl_kernel bt_{},btVec4_{},horizontal_{},horizontalVec4_{},vertical_{};cl_mem source_{},target_{};
 std::array<Slot,2> slots_{};std::vector<Event> events_;
 int w_=0,h_=0,n_=0,d_=0,k_=0,min_=0,x0_=0,tile_=0,layout_=1,wg_=128,next_=0;
 bool block_=false,prefetch_=true,compact_=false;std::size_t device_bytes_=0;ClMetrics metrics_{};
 void allocate(int w,int h,int mind,int d,int k,bool block,int tile,bool compact);
 void enqueue(int slot,int y,bool read=true);Slot& row_slot(int y);void clear_buffers();
 void launch(cl_kernel kernel,std::size_t count,int kind);
};
}
