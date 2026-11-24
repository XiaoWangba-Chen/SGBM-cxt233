// Benchmark-only TU includes the production implementation to exercise its exact internal loops.
#include "custom_sgbm.cpp"
#include "fixed_worker.hpp"
#include <iostream>
#include <ctime>
using namespace ace_unav::sensor;
volatile long long sink;
template<class F> void bench(const char *name, bool neon, int D, int n, F f) {
    for (int i=0;i<100;++i) f();
    auto t=std::chrono::steady_clock::now();
    for (int i=0;i<n;++i) { f(); asm volatile("" ::: "memory"); }
    double ns=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-t).count()/n;
    std::cout<<name<<','<<neon<<','<<D<<','<<ns<<'\n';
}
int main() {
    std::cout<<"stage,neon,D,ns_per_call\n";
    cv::RNG rng(142);
    for (int D : {64,96,128}) for (bool neon : {false,true}) {
        if (neon && !CustomSgbm::neon_available()) continue;
        std::vector<uint8_t> bytes(6*D);
        rng.fill(bytes,cv::RNG::UNIFORM,0,128);
        const uint8_t *target[6]; for(int k=0;k<6;++k)target[k]=bytes.data()+k*D;
        int first[6]={63,0,127,63,0,127};
        std::vector<int> out(D), vertical(D,100), ring(D,50), horizontal(D,80), left(D,20), right(D,20);
        bench("bt",neon,D,100000,[&]{
            int done=0;
#if defined(__aarch64__)
            if(neon)done=detail::neon_bt8_row(out.data(),target,first,D);
#endif
            bt_row(out.data()+done,target[0]+done,target[1]+done,target[2]+done,target[3]+done,target[4]+done,target[5]+done,first[0],first[1],first[2],first[3],first[4],first[5],D-done);
            sink=out[0];
        });
        bench("window",neon,D,100000,[&]{update_window(vertical.data(),ring.data(),horizontal.data(),left.data(),right.data(),D,neon,false); sink=vertical[0];});
        std::vector<int16_t> cost(D),prev(D),state(D),sum(D);
        for(int i=0;i<D;++i){cost[i]=rng.uniform(0,4726);prev[i]=rng.uniform(0,5526);sum[i]=100;}
        int m=*std::min_element(prev.begin(),prev.end());
        bench("path16",neon,D,100000,[&]{detail::path_step(cost.data(),prev.data(),state.data(),sum.data(),D,200,800,neon,m,true); sink=state[0];});
        bench("wta",neon,D,100000,[&]{auto b=detail::argmin(cost.data(),D,neon);int c=INT32_MAX;if(b.second>1)c=detail::competitor_min(cost.data(),b.second-1,neon);if(b.second+2<D)c=std::min(c,detail::competitor_min(cost.data()+b.second+2,D-b.second-2,neon));sink=b.first+b.second+c;});
        bench("narrow32to16",neon,D,100000,[&]{std::copy(out.begin(),out.end(),cost.begin());sink=cost[0];});
    }
    for (int D : {64,96,128}) for (bool neon : {false,true}) {
        if (neon && !CustomSgbm::neon_available()) continue;
        int N=816-D+1;
        CustomSgbmConfig c; c.disparities=D; c.kernel=neon?SgmKernel::Neon:SgmKernel::Scalar;
        detail::StateBuffer<int16_t> prev(N*D,300),curr(N*D),h(2*D);
        std::vector<int16_t> cost(N*D,100),sum(N*D);
        std::vector<int> pm(N,300),cm(N),keys(N);
        bench("aggregate_row16",neon,D,500,[&]{
            aggregate_row(cost.data(),sum.data(),prev,curr,h.data(),pm,cm,N,D,1,c,nullptr,keys.data()); sink=sum[0];
        });
    }
    FixedWorker worker;
    bench("worker_roundtrip",false,0,10000,[&]{worker.submit([]{});worker.wait();});
}
