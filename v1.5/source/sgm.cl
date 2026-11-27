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

// Mode 1 (Experiment C): compact typed local state, double-buffered reduction
// (1 barrier/pixel for WG<=16, 2 barriers/pixel for WG>=32), skip redundant
// entry/exit reductions and dead horizontal rolling writes.
#define PATH_RED_KERNEL(NAME,T,TMAX) \
__kernel void NAME(__global const T* C,__global T* S,__global T* rolling, \
 __global T* debugL,__global int* debugMin,int N,int H,int D,int dir,int start,int stop,int p1,int p2,int debug,int carry,int save_rolling) { \
 int lane=get_local_id(0), wg=get_local_size(0), line=get_group_id(0); \
 __local T prev[512]; __local T red[2][256]; __local T red2[2][16]; \
 int side=0, other=256, slot=0, m=0; \
 int has_pred=(start!=0)||(dir==2&&carry!=0); \
 if(has_pred){ \
  T vmin=(T)(TMAX); size_t rbase=(size_t)line*D; \
  for(int d=lane;d<D;d+=wg){T rv=rolling[rbase+d];prev[d]=rv;vmin=min(vmin,rv);} \
  if(wg==1){m=(int)vmin;} \
  else if(wg<=16){ \
   red[0][lane]=vmin;barrier(CLK_LOCAL_MEM_FENCE); \
   T acc=red[0][0];for(int i=1;i<wg;++i)acc=min(acc,red[0][i]); \
   m=(int)acc; \
  }else{ \
   red[0][lane]=vmin;barrier(CLK_LOCAL_MEM_FENCE); \
   int groups=wg>>4; \
   if(lane<groups){int b16=lane<<4;T acc=red[0][b16];for(int i=1;i<16;++i)acc=min(acc,red[0][b16+i]);red2[0][lane]=acc;} \
   barrier(CLK_LOCAL_MEM_FENCE); \
   T acc=red2[0][0];for(int i=1;i<groups;++i)acc=min(acc,red2[0][i]); \
   m=(int)acc; \
  } \
  slot=1; \
 } \
 for(int pos=start;pos<stop;++pos){ \
  int x=dir==2?line:(dir==1?N-1-pos:pos), y=dir==2?pos:line; size_t base=((size_t)y*N+x)*D; \
  T rmin=(T)(TMAX); int use_pred=(pos!=0)||(dir==2&&carry!=0); \
  for(int d=lane;d<D;d+=wg){ \
   int v=(int)C[base+d]; \
   if(use_pred){int b=min((int)prev[side+d],m+p2);if(d)b=min(b,(int)prev[side+d-1]+p1);if(d+1<D)b=min(b,(int)prev[side+d+1]+p1);v+=b-m;} \
   prev[other+d]=(T)v; rmin=min(rmin,(T)v); S[base+d]=(T)(dir?(int)S[base+d]+v:v); \
   if(debug)debugL[((size_t)dir*H*N*D)+base+d]=(T)v; \
  } \
  if((pos+1<stop)||debug){ \
   if(wg==1){m=(int)rmin;} \
   else if(wg<=16){ \
    red[slot][lane]=rmin;barrier(CLK_LOCAL_MEM_FENCE); \
    T acc=red[slot][0];for(int i=1;i<wg;++i)acc=min(acc,red[slot][i]); \
    m=(int)acc; \
   }else{ \
    red[slot][lane]=rmin;barrier(CLK_LOCAL_MEM_FENCE); \
    int groups=wg>>4; \
    if(lane<groups){int b16=lane<<4;T acc=red[slot][b16];for(int i=1;i<16;++i)acc=min(acc,red[slot][b16+i]);red2[slot][lane]=acc;} \
    barrier(CLK_LOCAL_MEM_FENCE); \
    T acc=red2[slot][0];for(int i=1;i<groups;++i)acc=min(acc,red2[slot][i]); \
    m=(int)acc; \
   } \
   if(debug&&lane==0)debugMin[(size_t)dir*H*N+(size_t)y*N+x]=m; \
   slot^=1; \
  } \
  int tmp=side;side=other;other=tmp; \
 } \
 if(save_rolling){size_t rbase=(size_t)line*D;for(int d=lane;d<D;d+=wg)rolling[rbase+d]=prev[side+d];} \
}
PATH_RED_KERNEL(path_red16,short,32767)
PATH_RED_KERNEL(path_red32,int,2147483647)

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
