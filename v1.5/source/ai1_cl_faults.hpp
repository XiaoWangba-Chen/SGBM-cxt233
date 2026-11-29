#pragma once
#include <cstdlib>
#include <CL/cl.h>
#include <atomic>
namespace ai1_fault {
inline std::atomic<int> reads{0}, writes{0}, flushes{0}, waits{0}, finishes{0}, posts{0}, post_ends{0}, injections{0};
inline void (*on_read_failure)()=nullptr;
inline int fail_read=0, fail_write=0, fail_flush=0, fail_wait=0, fail_profile=0;
inline bool fail_finish=false, fail_post=false;
inline std::atomic<void*> borrowed[64]{};
inline void clear(){for(auto& p:borrowed)p=nullptr;}
inline void record(void* p){for(auto& slot:borrowed){void* empty=nullptr;if(slot.compare_exchange_strong(empty,p))return;}std::abort();}
inline void reset(){clear();reads=0;writes=0;flushes=0;waits=0;finishes=0;posts=0;post_ends=0;injections=0;on_read_failure=nullptr;
 fail_read=fail_write=fail_flush=fail_wait=fail_profile=0;fail_finish=fail_post=false;}
}
