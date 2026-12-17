#pragma once
#include <algorithm>
#include <array>
#include <vector>
namespace ace_unav::sensor {
struct PatchPlan {
    std::vector<std::array<int,2>> segments; // first packed column, length
    std::vector<int> columns;
    explicit PatchPlan(int n) {
        auto cut=[&](int j,int begin,int end) {
            for(int x=begin;x<end;x+=16){
                segments.push_back({x*128+j,std::min(16,end-x)});
                for(int u=x;u<std::min(end,x+16);++u) columns.push_back(u*128+j);
            }
        };
        for(int j=0;j<128;++j){
            // Intersection of both complete windows is [j+1,n-2) for j>0.
            if(!j || j+1>=n-2) cut(j,0,n);
            else { cut(j,0,j+1); cut(j,n-2,n); }
        }
        std::sort(segments.begin(),segments.end());
        std::sort(columns.begin(),columns.end());
    }
};
}
