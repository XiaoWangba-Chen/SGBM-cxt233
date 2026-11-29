#include "speckle_filter.hpp"
#include <array>
#include <iostream>
#include <stdexcept>
using namespace ace_unav::sensor;
static void original(cv::Mat& disp, short invalid, int size, int range) {
    const int W=disp.cols,H=disp.rows;
    std::vector<int> labels(disp.total(),0),queue;
    queue.reserve(disp.total());
    if (size)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                int origin = y * W + x;
                if (labels[origin] || disp.ptr<short>(y)[x] == invalid)
                    continue;
                queue.clear();
                queue.push_back(origin);
                labels[origin] = 1;
                for (std::size_t i = 0; i < queue.size(); ++i) {
                    int p = queue[i], py = p / W, px = p % W;
                    short v = disp.ptr<short>(py)[px];
                    for (auto delta :
                         std::array<std::pair<int, int>, 4>{{{-1, 0}, {1, 0}, {0, -1}, {0, 1}}}) {
                        int nx = px + delta.first, ny = py + delta.second;
                        if (nx < 0 || nx >= W || ny < 0 || ny >= H)
                            continue;
                        int n = ny * W + nx;
                        short z = disp.ptr<short>(ny)[nx];
                        if (!labels[n] && z != invalid &&
                            std::abs(int(v) - z) <= range * 16) {
                            labels[n] = 1;
                            queue.push_back(n);
                        }
                    }
                }
                if (queue.size() <= std::size_t(size))
                    for (int p : queue)
                        disp.ptr<short>(p / W)[p % W] = invalid;
            }
}
int main() try {
 cv::RNG rng(73723); std::vector<uint8_t> seen; std::vector<int> queue;
 uint64_t pixels=0; int cases=0;
 detail::SpeckleWorkspace base_workspace,opt_workspace;
 for(int k=0;k<2200;++k) {
  const int W=1+rng.uniform(0,100),H=1+rng.uniform(0,90);
  const int mind=std::array<int,5>{-256,-128,0,3,256}[k%5];
  const short invalid=short((mind-1)*16);
  const int size=std::array<int,8>{0,1,2,5,100,1000,W*H,W*H+1}[k%8];
  const int range=std::array<int,5>{0,1,2,16,256}[k%5];
  cv::Mat store(H+2,W+4,CV_16S,cv::Scalar(12345));
  cv::Mat input=store(cv::Rect(1,1,W,H));
  for(int y=0;y<H;++y)for(int x=0;x<W;++x) {
   int v=0;
   switch(k%9) {
    case 0: v=invalid;break;
    case 1: v=mind*16;break;
    case 2: v=((x+y)%2)?invalid:mind*16;break;
    case 3: v=mind*16+(x%3)*range*16;break;
    case 4: v=mind*16+(x%3)*(range*16+1);break;
    case 5: v=(x==0||y==0||x==W-1||y==H-1)?mind*16:invalid;break;
    default:v=rng.uniform(-32768,32768);if(rng.uniform(0,4)==0)v=invalid;
   }
   input.at<short>(y,x)=short(v);
  }
  auto baseline=input.clone(),candidate=input.clone();
  base_workspace.prepare(input.total(),false);
  base_workspace.apply(baseline,invalid,size,range,false);
  opt_workspace.prepare(input.total(),true);
  opt_workspace.apply(candidate,invalid,size,range,true);
  auto expected=input.clone(); original(expected,invalid,size,range);
  if(cv::countNonZero(baseline!=expected)||cv::countNonZero(candidate!=expected)) throw std::runtime_error("workspace differs");
  // Alternate contiguous maps and non-contiguous ROIs; workspace persists
  // across shape/minD/range changes and enabled/disabled filtering.
  auto packed=input.clone();cv::Mat actual=k%2?input:packed;
  detail::speckle_equivalent(actual,invalid,size,range,seen,queue);
  if(cv::countNonZero(actual!=expected))throw std::runtime_error("mismatch case="+std::to_string(k));
  if(store.at<short>(0,0)!=12345||store.at<short>(H+1,W+3)!=12345)throw std::runtime_error("ROI guard modified");
  pixels+=input.total();++cases;
 }
 std::cout<<"PASS speckle equivalence cases="<<cases<<" pixels="<<pixels<<" mismatches=0\n";
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
