// One independent scanline per work group. A: whole scan; B: scan-axis tiles.
// Only local barriers. Host event dependencies advance tiles and directions.
#define PATH_KERNEL(NAME,T) \
__kernel void NAME(__global const T* C,__global T* S,__global T* rolling, \
 __global T* debugL,__global int* debugMin,int N,int H,int D,int dir,int start,int stop,int p1,int p2,int debug,int carry) { \
 int lane=get_local_id(0), wg=get_local_size(0), line=get_group_id(0); \
 __local int prev[512]; __local int red[256]; \
 int side=0,other=256, m=0; \
 for(int d=lane;d<D;d+=wg)prev[d]=(start||(dir==2&&carry))?rolling[(size_t)line*D+d]:0; \
 int vmin=2147483647;for(int d=lane;d<D;d+=wg)vmin=min(vmin,prev[d]); \
 red[lane]=vmin;barrier(CLK_LOCAL_MEM_FENCE); \
 for(int s=wg/2;s;s/=2){if(lane<s)red[lane]=min(red[lane],red[lane+s]);barrier(CLK_LOCAL_MEM_FENCE);} \
 m=red[0];barrier(CLK_LOCAL_MEM_FENCE); \
 for(int pos=start;pos<stop;++pos){ \
 int x=dir==2?line:(dir==1?N-1-pos:pos), y=dir==2?pos:line;size_t base=((size_t)y*N+x)*D; \
 int rmin=2147483647; \
 for(int d=lane;d<D;d+=wg){ \
 int v=(int)C[base+d]; \
 if(pos||(dir==2&&carry)){int b=min(prev[side+d],m+p2);if(d)b=min(b,prev[side+d-1]+p1);if(d+1<D)b=min(b,prev[side+d+1]+p1);v+=b-m;} \
 prev[other+d]=v;rmin=min(rmin,v);S[base+d]=(T)(dir?(int)S[base+d]+v:v); \
 if(debug)debugL[((size_t)dir*H*N*D)+base+d]=(T)v; \
 } \
 red[lane]=rmin;barrier(CLK_LOCAL_MEM_FENCE); \
 for(int s=wg/2;s;s/=2){if(lane<s)red[lane]=min(red[lane],red[lane+s]);barrier(CLK_LOCAL_MEM_FENCE);} \
 m=red[0];if(debug&&lane==0)debugMin[(size_t)dir*H*N+(size_t)y*N+x]=m; \
 int tmp=side;side=other;other=tmp;barrier(CLK_LOCAL_MEM_FENCE); \
 } \
 for(int d=lane;d<D;d+=wg)rolling[(size_t)line*D+d]=(T)prev[side+d]; \
}
PATH_KERNEL(path16,short)
PATH_KERNEL(path32,int)

// layout0: one work-item/pixel. layout1: WG/pixel, stable (cost,index) reduction.
#define WTA_KERNEL(NAME,T) \
__kernel void NAME(__global const T*S,__global short*out,__global short*wta, \
 int W,int H,int N,int D,int x0,int mind,int uniqueness,int layout,int debug){ \
 int lane=layout?get_local_id(0):0,wg=layout?get_local_size(0):1; \
 size_t pix=layout?get_group_id(0):get_global_id(0); \
 __local int costs[256];__local int indices[256]; \
 if(pix>=(size_t)W*H)return;int x=pix%W,y=pix/W;short invalid=(short)((mind-1)*16); \
 if(x<x0||x>=x0+N){if(!lane){out[pix]=invalid;if(debug)wta[pix]=invalid;}return;} \
 size_t base=((size_t)y*N+x-x0)*D;int best=0,mc=2147483647; \
 for(int d=lane;d<D;d+=wg){int v=S[base+d];if(v<mc){mc=v;best=d;}} \
 if(layout){costs[lane]=mc;indices[lane]=best;barrier(CLK_LOCAL_MEM_FENCE); \
 for(int s=wg/2;s;s/=2){if(lane<s){int c=costs[lane+s],i=indices[lane+s];if(c<costs[lane]||(c==costs[lane]&&i<indices[lane])){costs[lane]=c;indices[lane]=i;}}barrier(CLK_LOCAL_MEM_FENCE);}mc=costs[0];best=indices[0];} \
 int competitor=2147483647;for(int d=lane;d<D;d+=wg)if(d<best-1||d>best+1)competitor=min(competitor,(int)S[base+d]); \
 if(layout){costs[lane]=competitor;barrier(CLK_LOCAL_MEM_FENCE);for(int s=wg/2;s;s/=2){if(lane<s)costs[lane]=min(costs[lane],costs[lane+s]);barrier(CLK_LOCAL_MEM_FENCE);}competitor=costs[0];} \
 if(!lane){if(debug)wta[pix]=(short)((best+mind)*16);short v=invalid; \
 if(competitor==2147483647||competitor*(100-uniqueness)>=mc*100){int q=0;if(best>0&&best+1<D){int a=S[base+best-1],b=S[base+best+1],den=max(1,a+b-2*(int)S[base+best]);q=clamp((a-b)*8/den,-8,8);}v=(short)((best+mind)*16+q);}out[pix]=v;} \
}
WTA_KERNEL(wta16,short)
WTA_KERNEL(wta32,int)

inline void wta_insert(int value,int index,private int* costs,private int* indices){
 for(int k=0;k<4;++k)if(value<costs[k]||(value==costs[k]&&index<indices[k])){
  for(int j=3;j>k;--j){costs[j]=costs[j-1];indices[j]=indices[j-1];}
  costs[k]=value;indices[k]=index;break;
 }
}
#define WTA_TOP4_KERNEL(NAME,T) \
__kernel void NAME(__global const T*S,__global short*out,__global short*wta, \
 int W,int H,int N,int D,int x0,int mind,int uniqueness,int layout,int debug){ \
 int lane=layout?get_local_id(0):0,wg=layout?get_local_size(0):1; \
 size_t pix=layout?get_group_id(0):get_global_id(0); \
 __local int costs[1024];__local int indices[1024]; \
 if(pix>=(size_t)W*H)return;int x=pix%W,y=pix/W;short invalid=(short)((mind-1)*16); \
 if(x<x0||x>=x0+N){if(!lane){out[pix]=invalid;if(debug)wta[pix]=invalid;}return;} \
 size_t base=((size_t)y*N+x-x0)*D;int tc[4]={2147483647,2147483647,2147483647,2147483647};int ti[4]={2147483647,2147483647,2147483647,2147483647}; \
 for(int d=lane;d<D;d+=wg)wta_insert((int)S[base+d],d,tc,ti); \
 if(layout){for(int k=0;k<4;++k){costs[4*lane+k]=tc[k];indices[4*lane+k]=ti[k];}barrier(CLK_LOCAL_MEM_FENCE); \
  for(int s=wg/2;s;s/=2){if(lane<s){int mc[4]={2147483647,2147483647,2147483647,2147483647};int mi[4]={2147483647,2147483647,2147483647,2147483647}; \
    for(int k=0;k<4;++k)wta_insert(costs[4*lane+k],indices[4*lane+k],mc,mi);for(int k=0;k<4;++k)wta_insert(costs[4*(lane+s)+k],indices[4*(lane+s)+k],mc,mi); \
    for(int k=0;k<4;++k){costs[4*lane+k]=mc[k];indices[4*lane+k]=mi[k];}}barrier(CLK_LOCAL_MEM_FENCE);} \
  for(int k=0;k<4;++k){tc[k]=costs[k];ti[k]=indices[k];}} \
 int best=ti[0],mc=tc[0],competitor=2147483647;for(int k=0;k<4;++k)if(ti[k]<D&&(ti[k]<best-1||ti[k]>best+1))competitor=min(competitor,tc[k]); \
 if(!lane){if(debug)wta[pix]=(short)((best+mind)*16);short v=invalid; \
  if(competitor==2147483647||competitor*(100-uniqueness)>=mc*100){int q=0;if(best>0&&best+1<D){int a=S[base+best-1],b=S[base+best+1],den=max(1,a+b-2*(int)S[base+best]);q=clamp((a-b)*8/den,-8,8);}v=(short)((best+mind)*16+q);}out[pix]=v;} \
}
WTA_TOP4_KERNEL(wta_top4_16,short)
WTA_TOP4_KERNEL(wta_top4_32,int)

// Streaming tile WTA: S is tile-local; output is addressed in the full image.
__kernel void wta_tile16(__global const short*S,__global short*out,__global short*rawOut,
 int W,int N,int D,int x0,int mind,int uniqueness,int tileRows,int rowBase,int debug){
 size_t p=get_global_id(0);if(p>=(size_t)tileRows*W)return;
 int y=(int)(p/W),x=(int)(p%W);short invalid=(short)((mind-1)*16),raw=invalid;
 short v=invalid;if(x>=x0&&x<x0+N){size_t base=((size_t)y*N+x-x0)*D;int best=0,mc=2147483647;
  for(int d=0;d<D;++d){int q=S[base+d];if(q<mc){mc=q;best=d;}}
  int competitor=2147483647;for(int d=0;d<D;++d)if(d<best-1||d>best+1)competitor=min(competitor,(int)S[base+d]);
  raw=(short)((best+mind)*16);if(competitor==2147483647||competitor*(100-uniqueness)>=mc*100){int sub=0;if(best>0&&best+1<D){int a=S[base+best-1],b=S[base+best+1],den=max(1,a+b-2*(int)S[base+best]);sub=clamp((a-b)*8/den,-8,8);}v=(short)((best+mind)*16+sub);}
 }
 out[(size_t)(rowBase+y)*W+x]=v;if(debug)rawOut[(size_t)(rowBase+y)*W+x]=raw;
}
__kernel void wta_tile32(__global const int*S,__global short*out,__global short*rawOut,
 int W,int N,int D,int x0,int mind,int uniqueness,int tileRows,int rowBase,int debug){
 size_t p=get_global_id(0);if(p>=(size_t)tileRows*W)return;
 int y=(int)(p/W),x=(int)(p%W);short invalid=(short)((mind-1)*16),raw=invalid;
 short v=invalid;if(x>=x0&&x<x0+N){size_t base=((size_t)y*N+x-x0)*D;int best=0,mc=2147483647;
  for(int d=0;d<D;++d){int q=S[base+d];if(q<mc){mc=q;best=d;}}
  int competitor=2147483647;for(int d=0;d<D;++d)if(d<best-1||d>best+1)competitor=min(competitor,S[base+d]);
  raw=(short)((best+mind)*16);if(competitor==2147483647||competitor*(100-uniqueness)>=mc*100){int sub=0;if(best>0&&best+1<D){int a=S[base+best-1],b=S[base+best+1],den=max(1,a+b-2*S[base+best]);sub=clamp((a-b)*8/den,-8,8);}v=(short)((best+mind)*16+sub);}
 }
 out[(size_t)(rowBase+y)*W+x]=v;if(debug)rawOut[(size_t)(rowBase+y)*W+x]=raw;
}

// Cooperative streaming WTA. Each work-group handles WG/lanes pixels; each
// pixel's lanes scan contiguous disparity stripes, then reduce a (cost,index)
// pair with the original lowest-index tie rule. A second scan finds the
// minimum legal uniqueness competitor after best is known.
#define WTA_TILE_COOP(NAME,T) \
__kernel void NAME(__global const T*S,__global short*out,__global short*rawOut, \
 int W,int N,int D,int x0,int mind,int uniqueness,int tileRows,int rowBase,int debug,int lanes){ \
 int lid=(int)get_local_id(0),wg=(int)get_local_size(0),lane=lid%lanes,ppg=wg/lanes; \
 size_t pix=(size_t)get_group_id(0)*ppg+lid/lanes,total=(size_t)tileRows*W; \
 __local int costs[16];__local int indices[16];__local int competitors[16]; \
 int valid=pix<total,x=valid?(int)(pix%W):0,y=valid?(int)(pix/W):0; \
 int eligible=valid&&x>=x0&&x<x0+N;short invalid=(short)((mind-1)*16); \
 size_t base=eligible?((size_t)y*N+x-x0)*D:0;int mc=2147483647,best=2147483647; \
 if(eligible)for(int d=lane;d<D;d+=lanes){int v=(int)S[base+d];if(v<mc){mc=v;best=d;}} \
 costs[lid]=mc;indices[lid]=best;barrier(CLK_LOCAL_MEM_FENCE); \
 int lead=lid-lane;for(int step=lanes/2;step;step>>=1){if(lane<step){int c=costs[lid+step],i=indices[lid+step];if(c<costs[lid]||(c==costs[lid]&&i<indices[lid])){costs[lid]=c;indices[lid]=i;}}barrier(CLK_LOCAL_MEM_FENCE);} \
 mc=costs[lead];best=indices[lead];int competitor=2147483647; \
 if(eligible)for(int d=lane;d<D;d+=lanes)if(d<best-1||d>best+1)competitor=min(competitor,(int)S[base+d]); \
 competitors[lid]=competitor;barrier(CLK_LOCAL_MEM_FENCE); \
 for(int step=lanes/2;step;step>>=1){if(lane<step)competitors[lid]=min(competitors[lid],competitors[lid+step]);barrier(CLK_LOCAL_MEM_FENCE);} \
 if(valid&&lane==0){short raw=invalid,v=invalid;if(eligible){raw=(short)((best+mind)*16);if(competitors[lead]==2147483647||competitors[lead]*(100-uniqueness)>=mc*100){int sub=0;if(best>0&&best+1<D){int a=(int)S[base+best-1],b=(int)S[base+best+1],den=max(1,a+b-2*mc);sub=clamp((a-b)*8/den,-8,8);}v=(short)((best+mind)*16+sub);}} \
  out[(size_t)(rowBase+y)*W+x]=v;if(debug)rawOut[(size_t)(rowBase+y)*W+x]=raw;} \
}
WTA_TILE_COOP(wta_tile_coop16,short)
WTA_TILE_COOP(wta_tile_coop32,int)

#define WTA_TILE_TOP4(NAME,T) \
__kernel void NAME(__global const T*S,__global short*out,__global short*rawOut, \
 int W,int N,int D,int x0,int mind,int uniqueness,int tileRows,int rowBase,int debug){ \
 size_t p=get_global_id(0);if(p>=(size_t)tileRows*W)return;int y=(int)(p/W),x=(int)(p%W);short invalid=(short)((mind-1)*16),raw=invalid,v=invalid; \
 if(x>=x0&&x<x0+N){size_t base=((size_t)y*N+x-x0)*D;int tc[4]={2147483647,2147483647,2147483647,2147483647};int ti[4]={2147483647,2147483647,2147483647,2147483647}; \
  for(int d=0;d<D;++d)wta_insert((int)S[base+d],d,tc,ti);int best=ti[0],mc=tc[0],competitor=2147483647; \
  for(int k=0;k<4;++k)if(ti[k]<D&&(ti[k]<best-1||ti[k]>best+1))competitor=min(competitor,tc[k]);raw=(short)((best+mind)*16); \
  if(competitor==2147483647||competitor*(100-uniqueness)>=mc*100){int sub=0;if(best>0&&best+1<D){int a=S[base+best-1],b=S[base+best+1],den=max(1,a+b-2*(int)S[base+best]);sub=clamp((a-b)*8/den,-8,8);}v=(short)((best+mind)*16+sub);} \
 }out[(size_t)(rowBase+y)*W+x]=v;if(debug)rawOut[(size_t)(rowBase+y)*W+x]=raw; \
}
WTA_TILE_TOP4(wta_tile_top4_16,short)
WTA_TILE_TOP4(wta_tile_top4_32,int)
