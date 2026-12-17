#include "opencl_sgm.hpp"
#include <cstdlib>
#include <iostream>
using namespace ace_unav::sensor;
static void check(const SgmDebug& got,const SgmDebug& ref,const cv::Mat& q,const cv::Mat& expected,int side){
    int n=q.cols-127-side;
    auto compare=[&](const auto& a,const auto& b,const char* stage){
        if(a.size()!=b.size())throw std::runtime_error("volume length");
        for(size_t i=0;i<a.size();i++)if(a[i]!=b[i]){
            std::cerr<<stage<<" side="<<side<<" x="<<i/128%n+(side?0:127)<<" y="<<i/128/n
                     <<" label="<<i%128<<" expected="<<b[i]<<" actual="<<a[i]<<'\n';
            throw std::runtime_error("volume mismatch");
        }
    };
    compare(got.cost,ref.cost,"C");
    for(int d=0;d<3;d++)compare(got.directions.at(d),ref.directions.at(d),"path");
    compare(got.sum,ref.sum,"S");
    for(int y=0;y<q.rows;y++)for(int x=0;x<q.cols;x++)
        if(q.at<short>(y,x)!=expected.at<short>(y,x)){
            std::cerr<<"Q4 side="<<side<<" x="<<x<<" y="<<y<<" expected="<<expected.at<short>(y,x)
                     <<" actual="<<q.at<short>(y,x)<<'\n';
            throw std::runtime_error("Q4 mismatch");
        }
}
static void crafted(){
    OpenClSgm gpu;
    for(int mind:{0,-128}){
        std::vector<int32_t> scores;
        for(int best:{0,7,8,63,64,127})for(int sign:{-1,1})for(int far:{90,99,100,101}){
            std::vector<int> c(128,200);
            c[best]=90;c[(best+32)%128]=far;
            if(best>0 && best<127){c[best-1]=94+3*sign;c[best+1]=94-3*sign;}
            scores.insert(scores.end(),c.begin(),c.end());
        }
        scores.insert(scores.end(),128,0); // Odd column count exercises inactive lanes.
        cv::Mat ref,got;
        auto a=gpu.debug_wta(scores,128,mind,10,true,0,ref);
        auto b=gpu.debug_wta(scores,128,mind,10,true,2,got);
        if(cv::countNonZero(a!=b) || cv::countNonZero(ref!=got))throw std::runtime_error("crafted V2");
    }
    std::cout<<"PASS V2 crafted raw best and Q4, 98 columns\n";
}
int main()try{
    crafted();
    cv::RNG rng(20261215);
    CustomSgbmConfig c;
    c.kernel=SgmKernel::OpenClSgmStreaming;c.streaming_tile=5;c.streaming_ring=true;
    c.cl_work_group=16;c.cl_layout=4;c.defer_speckle=true;c.speckle_size=0;
    c.gpu_feature_frame_token=42;
    CustomSgbm matcher(c);
    cv::Mat l(12,267,CV_8U),r(l.size(),l.type()),out[2],expected[2];
    for(int f=0;f<7;f++){
        if(f==5){l.create(3,256,CV_8U);r.create(l.size(),l.type());}
        rng.fill(l,cv::RNG::UNIFORM,0,256);rng.fill(r,cv::RNG::UNIFORM,0,256);
        if(f==1){l.setTo(80);r.setTo(80);}
        if(f==2||f==3)for(int y=0;y<l.rows;y++)for(int x=0;x<l.cols;x++){
            l.at<uchar>(y,x)=f==2?(x>130)*255:(x%4)*70;
            r.at<uchar>(y,x)=f==2?(x>3)*255:((x+1)%4)*70;
        }
        if(f==4){l.setTo(0);r.setTo(0);l.at<uchar>(5,128)=255;r.at<uchar>(5,0)=255;}
        SgmDebug ref[2],got[2];ClMetrics g[2];
        for(int side:{0,1}){
            auto cfg=c;cfg.minimum_disparity=-128*side;
            reference_sgm(side?r:l,side?l:r,cfg,expected[side],&ref[side]);
        }
        for(int mode:{0,2,1,9,11,3,4,9,1}){
            setenv("SGBM_PAIR_PATCH_V2",mode&8?"1":"0",1);
            setenv("SGBM_PAIR_AUDIT",mode&8?"1":"0",1);
            setenv("SGBM_PAIR_COST_REUSE",mode&1?"1":"0",1);
            setenv("SGBM_UD_WTA_V2",mode&2?"1":"0",1);
            setenv("SGBM_PAIR_CONTROL",mode==4?"1":"0",1);
            if(mode&1 || mode==4){
                PairOutput right{out[1],g[1],&got[1]};
                matcher.compute_pair(l,r,out[0],g[0],right,&got[0]);
            }else{
                matcher.compute_debug(l,r,out[0],got[0]);
                auto cfg=c;cfg.minimum_disparity=-128;
                CustomSgbm(cfg).compute_debug(r,l,out[1],got[1]);
            }
            for(int side:{0,1})check(got[side],ref[side],out[side],expected[side],side);
        }
        std::cout<<"PASS frame="<<f<<" size="<<l.size()<<" both C, paths, S, Q4\n";
    }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
