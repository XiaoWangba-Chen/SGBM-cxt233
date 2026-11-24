// Untimed native qualitative export. Uses the exact candidate static library and OpenCV on board.
#include "custom_sgbm.hpp"
#include "fixed_worker.hpp"
#include "calibration.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <Eigen/Core>
#include <filesystem>
#include <fstream>
#include <iostream>
using namespace ace_unav::sensor;
cv::Mat mat3(const Eigen::Matrix3d &a) {cv::Mat m(3,3,CV_64F);for(int y=0;y<3;++y)for(int x=0;x<3;++x)m.at<double>(y,x)=a(y,x);return m;}
int main(int argc,char **argv) {
    if(argc!=5)return 2;
    std::string dir=argv[1],out=argv[2];double scale=std::stod(argv[3]);int D=std::stoi(argv[4]);
    std::filesystem::create_directories(out);cv::setNumThreads(4);
    auto c=calibration(scale);auto k=[](const auto &v)->cv::Mat{return (cv::Mat_<double>(3,3)<<v.fx,0,v.cx,0,v.fy,v.cy,0,0,1);};
    auto dist=[](const auto &v)->cv::Mat{return (cv::Mat_<double>(1,4)<<v.distortion[0],v.distortion[1],v.distortion[2],v.distortion[3]);};
    cv::Size size(c.camera0.image_width,c.camera0.image_height);cv::Mat r0,r1,p0,p1,q,m0x,m0y,m1x,m1y;
    Eigen::Matrix3d re=c.R_BC1.transpose()*c.R_BC0;Eigen::Vector3d te=c.R_BC1.transpose()*(c.p_BC0-c.p_BC1);
    cv::Mat t=(cv::Mat_<double>(3,1)<<te.x(),te.y(),te.z());cv::Rect roi0,roi1;
    cv::stereoRectify(k(c.camera0),dist(c.camera0),k(c.camera1),dist(c.camera1),size,mat3(re),t,r0,r1,p0,p1,q,cv::CALIB_ZERO_DISPARITY,0,size,&roi0,&roi1);
    cv::initUndistortRectifyMap(k(c.camera0),dist(c.camera0),r0,p0,size,CV_32FC1,m0x,m0y);
    cv::initUndistortRectifyMap(k(c.camera1),dist(c.camera1),r1,p1,size,CV_32FC1,m1x,m1y);
    double fb=std::abs(p1.at<double>(0,3));std::ofstream geometry(out+"/geometry.txt");geometry<<"fx "<<p0.at<double>(0,0)<<"\nfB "<<fb<<"\nnear "<<fb/(D-1)<<"\n";
    CustomSgbmConfig sc;sc.kernel=SgmKernel::Neon;sc.disparities=D;sc.block_size=scale==.5?3:5;sc.p1=8*sc.block_size*sc.block_size;sc.p2=32*sc.block_size*sc.block_size;sc.speckle_size=std::lround(100*scale*scale);sc.speckle_range=std::max(1,int(std::lround(2*scale)));
    CustomSgbm left(sc);sc.minimum_disparity=-D;CustomSgbm right(sc);FixedWorker worker;
    auto cvleft=cv::StereoSGBM::create(0,D,sc.block_size,sc.p1,sc.p2,1,63,10,sc.speckle_size,sc.speckle_range,cv::StereoSGBM::MODE_SGBM_3WAY);
    auto cvright=cv::StereoSGBM::create(-D,D,sc.block_size,sc.p1,sc.p2,1,63,10,sc.speckle_size,sc.speckle_range,cv::StereoSGBM::MODE_SGBM_3WAY);
    std::ifstream pairs(dir+"/pairs.txt");std::string name;int i=0;
    while(std::getline(pairs,name)) {
        int index=i++;if(index!=0&&index!=8&&index!=17&&index!=26&&index!=34)continue;
        cv::Mat a=cv::imread(dir+"/left/"+name,0),b=cv::imread(dir+"/right/"+name,0),l,r;
        if(scale!=1){cv::resize(a,a,size,0,0,cv::INTER_AREA);cv::resize(b,b,size,0,0,cv::INTER_AREA);}
        cv::remap(a,l,m0x,m0y,cv::INTER_LINEAR,cv::BORDER_CONSTANT);cv::remap(b,r,m1x,m1y,cv::INTER_LINEAR,cv::BORDER_CONSTANT);
        cv::imwrite(out+"/"+std::to_string(index)+"-left.png",l);cv::imwrite(out+"/"+std::to_string(index)+"-right.png",r);
        for(auto backend : {"opencv","custom"}) {
            cv::Mat dl,dr;
            if(std::string(backend)=="custom")run_pair(&worker,nullptr,[&]{left.compute(l,r,dl);},[&]{right.compute(r,l,dr);});
            else{cvleft->compute(l,r,dl);cvright->compute(r,l,dr);}
            cv::Mat encoded;dl.convertTo(encoded,CV_16U,1,32768);cv::imwrite(out+"/"+std::to_string(index)+"-"+backend+"-disparity.png",encoded);
            dr.convertTo(encoded,CV_16U,1,32768);cv::imwrite(out+"/"+std::to_string(index)+"-"+backend+"-right-disparity.png",encoded);
            cv::Mat mask(size,CV_8U,cv::Scalar(0));cv::Rect roi=roi0&roi1;
            for(int y=roi.y;y<roi.y+roi.height;++y)for(int x=roi.x;x<roi.x+roi.width;++x) {
                double d=dl.at<short>(y,x)/16.;if(d<=0)continue;int xr=std::lround(x-d);
                if(xr<roi.x||xr>=roi.x+roi.width)continue;
                if(std::abs(d+dr.at<short>(y,xr)/16.)>1.5*scale)continue;
                double z=fb/d;if(z<.4||z>8)continue;mask.at<unsigned char>(y,x)=255;
            }
            cv::imwrite(out+"/"+std::to_string(index)+"-"+backend+"-valid.png",mask);
        }
    }
}
