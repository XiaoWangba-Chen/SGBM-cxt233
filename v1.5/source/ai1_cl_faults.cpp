// GNU link wrappers: successful commands reach the real ICD. Injection is in
// the test executable, never an environment switch in production.
#include <cstdlib>
#include <cstdio>
#include <new>
#include "ai1_cl_faults.hpp"
using namespace ai1_fault;
void operator delete(void* p) noexcept {
 if(p)for(auto& slot:borrowed)if(slot.load()==p){std::fprintf(stderr,"FAIL borrowed vector freed before completion %p\n",p);std::abort();}
 std::free(p);
}
void operator delete(void* p,std::size_t) noexcept {::operator delete(p);}
extern "C" {
cl_int __real_clEnqueueReadBuffer(cl_command_queue,cl_mem,cl_bool,size_t,size_t,void*,cl_uint,const cl_event*,cl_event*);
cl_int __wrap_clEnqueueReadBuffer(cl_command_queue q,cl_mem b,cl_bool block,size_t off,size_t n,void*p,cl_uint c,const cl_event*w,cl_event*e){
 int k=++reads;if(k==fail_read){++injections;if(on_read_failure)on_read_failure();std::fprintf(stderr,"INJECT read %d after %d writes\n",k,int(writes));return CL_OUT_OF_RESOURCES;}
 auto rc=__real_clEnqueueReadBuffer(q,b,block,off,n,p,c,w,e);if(rc==CL_SUCCESS&&!block)record(p);return rc;
}
cl_int __real_clEnqueueWriteBuffer(cl_command_queue,cl_mem,cl_bool,size_t,size_t,const void*,cl_uint,const cl_event*,cl_event*);
cl_int __wrap_clEnqueueWriteBuffer(cl_command_queue q,cl_mem b,cl_bool block,size_t off,size_t n,const void*p,cl_uint c,const cl_event*w,cl_event*e){
 int k=++writes;if(k==fail_write){++injections;std::fprintf(stderr,"INJECT write %d\n",k);return CL_OUT_OF_RESOURCES;}
 auto rc=__real_clEnqueueWriteBuffer(q,b,block,off,n,p,c,w,e);if(rc==CL_SUCCESS&&!block)record(const_cast<void*>(p));return rc;
}
cl_int __real_clFlush(cl_command_queue);
cl_int __wrap_clFlush(cl_command_queue q){int k=++flushes;if(k==fail_flush){++injections;std::fprintf(stderr,"INJECT flush %d writes=%d reads=%d\n",k,int(writes),int(reads));return CL_OUT_OF_RESOURCES;}return __real_clFlush(q);}
cl_int __real_clWaitForEvents(cl_uint,const cl_event*);
cl_int __wrap_clWaitForEvents(cl_uint n,const cl_event*e){int k=++waits;if(k==fail_wait){++injections;std::fprintf(stderr,"INJECT wait %d reads=%d\n",k,int(reads));return CL_OUT_OF_RESOURCES;}
 auto rc=__real_clWaitForEvents(n,e);if(rc==CL_SUCCESS)clear();return rc;}
cl_int __real_clFinish(cl_command_queue);
cl_int __wrap_clFinish(cl_command_queue q){++finishes;auto rc=__real_clFinish(q);if(rc==CL_SUCCESS)clear();
 std::fprintf(stderr,"BARRIER finish=%d real_rc=%d synthetic_failure=%d\n",int(finishes),rc,fail_finish);
 return fail_finish?CL_OUT_OF_RESOURCES:rc;
}
cl_int __real_clGetEventProfilingInfo(cl_event,cl_profiling_info,size_t,void*,size_t*);
cl_int __wrap_clGetEventProfilingInfo(cl_event e,cl_profiling_info k,size_t n,void*p,size_t*s){
 if(fail_profile>0&&--fail_profile==0){++injections;std::fprintf(stderr,"INJECT profile\n");return CL_PROFILING_INFO_NOT_AVAILABLE;}
 return __real_clGetEventProfilingInfo(e,k,n,p,s);
}
}
