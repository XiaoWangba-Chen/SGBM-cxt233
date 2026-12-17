#include <algorithm>
#include "patch_plan.hpp"
#include <array>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace std;
static void check(bool ok){if(!ok) throw runtime_error("dual reference mismatch");}
using Costs=array<int,128>;
static array<int,4> select_q4(const Costs& c,bool lanes,int mind){
 int best=min_element(c.begin(),c.end())-c.begin(), comp=32768;
 if(lanes){
  int key=1<<28;
  for(int s=0;s<8;s++){
   int local=1<<28;
   for(int i=0;i<16;i++){int d=s*8+i%8+64*(i/8);local=min(local,256*c[d]+d);}
   key=min(key,local);
   if(abs((local&255)-best)>1)comp=min(comp,local>>8);
   else for(int i=0;i<16;i++){int d=s*8+i%8+64*(i/8);if(abs(d-best)>1)comp=min(comp,c[d]);}
  }
  check((key&255)==best);
 }else for(int d=0;d<128;d++)if(abs(d-best)>1)comp=min(comp,c[d]);
 int q=0;
 if(best&&best<127){int a=c[best-1],b=c[best+1];q=clamp((a-b)*8/max(1,a+b-2*c[best]),-8,8);}
 return {best,comp,q,90*comp>=100*c[best]?(best+mind)*16+q:(mind-1)*16};
}
int main(){
 mt19937 rng(20261215);
 for(int W:{256,257,258,259,267,816,817}){
  int n=W-128,h=7,used=0;
  ace_unav::sensor::PatchPlan plan(n);
  vector<int> hits(n*128);
  for(auto [col,len]:plan.segments){
   check(len>0&&len<=16);
   for(int k=0;k<len;k++)check(++hits.at(col+k*128)==1);
  }
  for(int col:plan.columns)check(--hits.at(col)==0);
  for(int col:plan.columns)++hits.at(col);
  if(W==816)check(plan.segments.size()==745 && plan.columns.size()==9197);
  vector<int>a(W*h),b(W*h);
  for(auto v:{&a,&b})for(auto&x:*v)x=rng()%256;
  auto window=[&](bool right,int x,int y,int d){
   int sum=0;
   for(int j=-2;j<=2;j++)for(int k=-2;k<=2;k++){
    int p=clamp(y+j,0,h-1)*W+clamp(x+k,right?0:127,right?n-1:W-1);
    sum+=abs((right?b:a)[p]-(right?a:b)[p-d]);
   }
   return sum;
  };
  for(int x=0;x<n;x++)for(int j=0;j<128;j++){
   int d=128-j,l=x+d;
   check(hits[x*128+j]==!(d<128&&x>=2&&x<n-2&&l>=129&&l<W-2));
   if(d<128&&x>=2&&x<n-2&&l>=129&&l<W-2){
    used++;for(int y=0;y<h;y++)check(window(true,x,y,-d)==window(false,l,y,d));
   }
  }
  cout<<W<<" "<<used<<"/"<<n*128<<'\n';if(W==816)check(used==78867);
 }
 Costs c;
 for(int d:{0,7,8,63,64,127})for(int sign:{-1,1})for(int far:{99,100,101,90}){
  c.fill(150);c[d]=90;c[(d+32)%128]=far;
  if(d&&d<127){c[d-1]=94+sign*3;c[d+1]=94-sign*3;}
  for(int m:{0,-128}){
   auto t=select_q4(c,true,m);check(t==select_q4(c,false,m));
   if(far==100){check(t[3]!=(m-1)*16);if(d&&d<127)check(t[2]==sign*6);}
  }
 }
 for(int i=0;i<5000;i++){for(auto&v:c)v=rng()%128;check(select_q4(c,true,0)==select_q4(c,false,0));}
}
