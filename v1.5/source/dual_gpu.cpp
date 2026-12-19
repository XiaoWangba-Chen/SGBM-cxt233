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
        for(int best:{0,1,7,8,63,64,126,127})for(int sign:{-1,1})for(int far:{90,99,100,101}){
            std::vector<int> c(128,200);
            c[best]=90;c[(best+32)%128]=far;
            if(best>0 && best<127){c[best-1]=94+3*sign;c[best+1]=94-3*sign;}
            scores.insert(scores.end(),c.begin(),c.end());
        }
        // Tie cases: smallest disparity must win even across subgroup lanes.
        for(int best:{0,7,8,63,64,120}){
            std::vector<int> c(128,200);
            c[best]=90;c[best+1]=90;c[(best+17)%128]=90;
            scores.insert(scores.end(),c.begin(),c.end());
        }
        scores.insert(scores.end(),128,0); // Odd column count exercises inactive lanes.
        cv::Mat ref,got,got_n;
        auto a=gpu.debug_wta(scores,128,mind,10,true,0,ref);
        auto n=gpu.debug_wta(scores,128,mind,10,true,3,got_n);
        if(cv::countNonZero(a!=n) || cv::countNonZero(ref!=got_n))throw std::runtime_error("crafted G1 N");
        if(!std::getenv("SGBM_SKIP_V2_TEST")){
            auto b=gpu.debug_wta(scores,128,mind,10,true,2,got);
            if(cv::countNonZero(a!=b) || cv::countNonZero(ref!=got))throw std::runtime_error("crafted V2");
        }
    }
    std::cout<<"PASS G1(N) crafted raw best, ties, uniqueness and Q4\n";
}
static void check_g1_streaming_and_guard(CustomSgbm& matcher, const CustomSgbmConfig& c){
    cv::RNG rng(20261219);
    setenv("SGBM_PROFILE","1",1);
    setenv("SGBM_UD_NEIGHBOR_LOCAL","1",1);
    setenv("SGBM_SGM_WG_V","16",1);
    for(auto sz:{cv::Size(267,12),cv::Size(256,3)}){
        cv::Mat l(sz,CV_8U),r(sz,CV_8U),out,expected;
        rng.fill(l,cv::RNG::UNIFORM,0,256);rng.fill(r,cv::RNG::UNIFORM,0,256);
        SgmDebug ref,got;SgmTiming timing;
        reference_sgm(l,r,c,expected,&ref);
        matcher.compute(l,r,out,&timing,&got);
        check(got,ref,out,expected,0);
        const auto& g=timing.gpu;
        const double stage_sum=g.feature_ms+g.bt_ms+g.block_ms+g.bt_block_fused_ms+g.path0_ms+g.path1_ms+g.path2_ms+g.wta_ms+g.gather_ms+g.patch_ms+g.h2d_ms+g.d2h_ms+g.device_copy_ms;
        if(g.profiled_events==0 || std::abs(g.all_event_sum_ms-(g.kern_event_sum_ms+g.transfer_copy_ms))>1e-4 || std::abs(g.all_event_sum_ms-stage_sum)>1e-4)
            throw std::runtime_error("G1 event metric cross-check failed");
    }
    // Verify explicit rejection when wg_v > 16 with G1 enabled.
    setenv("SGBM_SGM_WG_V","32",1);
    bool rejected=false;
    try{
        cv::Mat l(6,256,CV_8U,cv::Scalar(42)),r(6,256,CV_8U,cv::Scalar(42)),out;
        matcher.compute(l,r,out);
    }catch(const std::invalid_argument&){rejected=true;}
    setenv("SGBM_SGM_WG_V","16",1);
    setenv("SGBM_UD_NEIGHBOR_LOCAL","0",1);
    setenv("SGBM_PROFILE","0",1);
    if(!rejected)throw std::runtime_error("G1 failed to reject wg_v=32");
    std::cout<<"PASS G1(N) streaming C/paths/S/Q4, event metric cross-check, and wg_v>16 rejection\n";
}
static void check_g2_box_v_vec4(CustomSgbm& matcher, const CustomSgbmConfig& c){
    cv::RNG rng(20261220);
    setenv("SGBM_PROFILE","1",1);
    setenv("SGBM_UD_NEIGHBOR_LOCAL","1",1);
    setenv("SGBM_CL_BOX_V_VEC4","1",1);
    setenv("AI1_BLOCK_SLIDE_Y","4",1);
    setenv("SGBM_SGM_WG_V","16",1);
    for(auto sz:{cv::Size(267,12),cv::Size(256,3),cv::Size(261,1)}){
        cv::Mat l(sz,CV_8U),r(sz,CV_8U),out,expected;
        rng.fill(l,cv::RNG::UNIFORM,0,256);rng.fill(r,cv::RNG::UNIFORM,0,256);
        SgmDebug ref,got;SgmTiming timing;
        reference_sgm(l,r,c,expected,&ref);
        matcher.compute(l,r,out,&timing,&got);
        check(got,ref,out,expected,0);
        const auto& g=timing.gpu;
        const double stage_sum=g.feature_ms+g.bt_ms+g.block_ms+g.bt_block_fused_ms+g.path0_ms+g.path1_ms+g.path2_ms+g.wta_ms+g.gather_ms+g.patch_ms+g.h2d_ms+g.d2h_ms+g.device_copy_ms;
        if(g.profiled_events==0 || std::abs(g.all_event_sum_ms-(g.kern_event_sum_ms+g.transfer_copy_ms))>1e-4 || std::abs(g.all_event_sum_ms-stage_sum)>1e-4)
            throw std::runtime_error("G2 event metric cross-check failed");
    }
    // Verify explicit rejection when slide_y <= 1 with G2 enabled.
    setenv("AI1_BLOCK_SLIDE_Y","1",1);
    bool rejected_slide=false;
    try{
        cv::Mat l(6,256,CV_8U,cv::Scalar(42)),r(6,256,CV_8U,cv::Scalar(42)),out;
        matcher.compute(l,r,out);
    }catch(const std::invalid_argument&){rejected_slide=true;}
    setenv("AI1_BLOCK_SLIDE_Y","4",1);
    // Verify explicit rejection when K != 5 (radius != 2) with G2 enabled.
    bool rejected_k=false;
    try{
        auto c3=c; c3.block_size=3;
        CustomSgbm m3(c3);
        cv::Mat l(6,256,CV_8U,cv::Scalar(42)),r(6,256,CV_8U,cv::Scalar(42)),out;
        m3.compute(l,r,out);
    }catch(const std::invalid_argument&){rejected_k=true;}
    setenv("SGBM_CL_BOX_V_VEC4","0",1);
    setenv("SGBM_UD_NEIGHBOR_LOCAL","0",1);
    setenv("SGBM_PROFILE","0",1);
    if(!rejected_slide || !rejected_k)throw std::runtime_error("G2 failed explicit guard rejection");
    std::cout<<"PASS G2(box_v_stream_slide_vec4) streaming C/paths/S/Q4, event metric cross-check, and guard rejections\n";
}
int main()try{
    crafted();
    cv::RNG rng(20261215);
    CustomSgbmConfig c;
    c.kernel=SgmKernel::OpenClSgmStreaming;c.streaming_tile=5;c.streaming_ring=true;
    c.cl_work_group=16;c.cl_layout=4;c.defer_speckle=true;c.speckle_size=0;
    c.gpu_feature_frame_token=42;
    CustomSgbm matcher(c);
    check_g1_streaming_and_guard(matcher, c);
    check_g2_box_v_vec4(matcher, c);
    if(std::getenv("SGBM_G1_ONLY"))return 0;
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
