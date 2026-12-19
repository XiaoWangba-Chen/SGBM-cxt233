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

// Mode 2 (Experiment B2): one work-item independently processes one complete scanline
// using a private scalar ping-pong state array. Zero local memory, zero barriers.
#define PATH_WI_SCALAR_KERNEL(NAME,T,TMAX) \
__kernel void NAME(__global const T* C,__global T* S,__global T* rolling, \
 __global T* debugL,__global int* debugMin,int N,int H,int D,int dir,int start,int stop,int p1,int p2,int debug,int carry,int save_rolling,int lines) { \
 int line=(int)get_global_id(0); if(line>=lines)return; \
 T prev[512]; int side=0, other=256, m=0; \
 int has_pred=(start!=0)||(dir==2&&carry!=0); \
 if(has_pred){ \
  T vmin=(T)(TMAX); size_t rbase=(size_t)line*D; \
  for(int d=0;d<D;++d){T rv=rolling[rbase+d];prev[d]=rv;vmin=min(vmin,rv);} \
  m=(int)vmin; \
 } \
 for(int pos=start;pos<stop;++pos){ \
  int x=dir==2?line:(dir==1?N-1-pos:pos), y=dir==2?pos:line; size_t base=((size_t)y*N+x)*D; \
  T rmin=(T)(TMAX); int use_pred=(pos!=0)||(dir==2&&carry!=0); \
  if(!use_pred){ \
   for(int d=0;d<D;++d){ \
    T v=C[base+d]; prev[other+d]=v; rmin=min(rmin,v); \
    S[base+d]=dir?(T)(S[base+d]+v):v; \
    if(debug)debugL[((size_t)dir*H*N*D)+base+d]=v; \
   } \
  }else{ \
   int mp2=m+p2; \
   {int d=0; int b=min((int)prev[side],mp2); if(1<D)b=min(b,(int)prev[side+1]+p1); T v=(T)((int)C[base]+b-m); prev[other]=v; rmin=min(rmin,v); S[base]=dir?(T)(S[base]+v):v; if(debug)debugL[((size_t)dir*H*N*D)+base]=v;} \
   for(int d=1;d<D-1;++d){ \
    int b=min(min((int)prev[side+d],mp2),min((int)prev[side+d-1]+p1,(int)prev[side+d+1]+p1)); \
    T v=(T)((int)C[base+d]+b-m); prev[other+d]=v; rmin=min(rmin,v); \
    S[base+d]=dir?(T)(S[base+d]+v):v; \
    if(debug)debugL[((size_t)dir*H*N*D)+base+d]=v; \
   } \
   if(D>1){int d=D-1; int b=min(min((int)prev[side+d],mp2),(int)prev[side+d-1]+p1); T v=(T)((int)C[base+d]+b-m); prev[other+d]=v; rmin=min(rmin,v); S[base+d]=dir?(T)(S[base+d]+v):v; if(debug)debugL[((size_t)dir*H*N*D)+base+d]=v;} \
  } \
  m=(int)rmin; \
  if(debug)debugMin[(size_t)dir*H*N+(size_t)y*N+x]=m; \
  int tmp=side;side=other;other=tmp; \
 } \
 if(save_rolling){size_t rbase=(size_t)line*D;for(int d=0;d<D;++d)rolling[rbase+d]=prev[side+d];} \
}
PATH_WI_SCALAR_KERNEL(path_wi_scalar16,short,32767)
PATH_WI_SCALAR_KERNEL(path_wi_scalar32,int,2147483647)

// Mode 3 (Experiment B3): one work-item independently processes one complete scanline
// with explicit SSA short8/int4 vector registers for D=128 (zero local mem, zero barriers).
inline short hmin_s8(short8 v){short4 a=min(v.lo,v.hi);short2 b=min(a.lo,a.hi);return min(b.x,b.y);}
inline int hmin_i4(int4 v){int2 a=min(v.lo,v.hi);return min(a.x,a.y);}

#define SGM_WI_STEP_S8(K,PK,RIGHT_SCALAR) \
 {short next_c=PK.s7; \
  short8 pm1=(short8)(carry_l,PK.s0,PK.s1,PK.s2,PK.s3,PK.s4,PK.s5,PK.s6); \
  short8 pp1=(short8)(PK.s1,PK.s2,PK.s3,PK.s4,PK.s5,PK.s6,PK.s7,(RIGHT_SCALAR)); \
  short8 best=min(min(PK,vp2),min(pm1+vp1,pp1+vp1)); \
  short8 cv=vload8(K,c_ptr)+(best-vm); \
  PK=cv; vmin8=min(vmin8,cv); carry_l=next_c; \
  if(dir)vstore8(vload8(K,s_ptr)+cv,K,s_ptr); else vstore8(cv,K,s_ptr); \
  if(debug)vstore8(cv,K,dbg_ptr);}

__kernel void path_wi_vec16(__global const short* C,__global short* S,__global short* rolling,
 __global short* debugL,__global int* debugMin,int N,int H,int D,int dir,int start,int stop,int p1,int p2,int debug,int carry,int save_rolling,int lines) {
 int line=(int)get_global_id(0); if(line>=lines||start>=stop)return;
 (void)D;
 short8 q0,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11,q12,q13,q14,q15;
 short m=0; int pos=start;
 ptrdiff_t step_elems=(dir==2)?((ptrdiff_t)N*128):(dir==1?-128:128);
 int x0_pos=dir==2?line:(dir==1?N-1-pos:pos), y0_pos=dir==2?pos:line;
 size_t base0=((size_t)y0_pos*N+x0_pos)*128;
 __global const short* c_ptr=C+base0; __global short* s_ptr=S+base0;
 __global short* dbg_ptr=debug?(debugL+((size_t)dir*H*N*128)+base0):S;
 int has_pred=(start!=0)||(dir==2&&carry!=0);
 if(has_pred){
  __global const short* r_ptr=rolling+(size_t)line*128;
  q0=vload8(0,r_ptr);q1=vload8(1,r_ptr);q2=vload8(2,r_ptr);q3=vload8(3,r_ptr);
  q4=vload8(4,r_ptr);q5=vload8(5,r_ptr);q6=vload8(6,r_ptr);q7=vload8(7,r_ptr);
  q8=vload8(8,r_ptr);q9=vload8(9,r_ptr);q10=vload8(10,r_ptr);q11=vload8(11,r_ptr);
  q12=vload8(12,r_ptr);q13=vload8(13,r_ptr);q14=vload8(14,r_ptr);q15=vload8(15,r_ptr);
  short8 vmin8=min(min(min(q0,q1),min(q2,q3)),min(min(q4,q5),min(q6,q7)));
  vmin8=min(vmin8,min(min(min(q8,q9),min(q10,q11)),min(min(q12,q13),min(q14,q15))));
  m=hmin_s8(vmin8);
 }else{
  q0=vload8(0,c_ptr);q1=vload8(1,c_ptr);q2=vload8(2,c_ptr);q3=vload8(3,c_ptr);
  q4=vload8(4,c_ptr);q5=vload8(5,c_ptr);q6=vload8(6,c_ptr);q7=vload8(7,c_ptr);
  q8=vload8(8,c_ptr);q9=vload8(9,c_ptr);q10=vload8(10,c_ptr);q11=vload8(11,c_ptr);
  q12=vload8(12,c_ptr);q13=vload8(13,c_ptr);q14=vload8(14,c_ptr);q15=vload8(15,c_ptr);
  if(dir){
   vstore8(vload8(0,s_ptr)+q0,0,s_ptr);vstore8(vload8(1,s_ptr)+q1,1,s_ptr);vstore8(vload8(2,s_ptr)+q2,2,s_ptr);vstore8(vload8(3,s_ptr)+q3,3,s_ptr);
   vstore8(vload8(4,s_ptr)+q4,4,s_ptr);vstore8(vload8(5,s_ptr)+q5,5,s_ptr);vstore8(vload8(6,s_ptr)+q6,6,s_ptr);vstore8(vload8(7,s_ptr)+q7,7,s_ptr);
   vstore8(vload8(8,s_ptr)+q8,8,s_ptr);vstore8(vload8(9,s_ptr)+q9,9,s_ptr);vstore8(vload8(10,s_ptr)+q10,10,s_ptr);vstore8(vload8(11,s_ptr)+q11,11,s_ptr);
   vstore8(vload8(12,s_ptr)+q12,12,s_ptr);vstore8(vload8(13,s_ptr)+q13,13,s_ptr);vstore8(vload8(14,s_ptr)+q14,14,s_ptr);vstore8(vload8(15,s_ptr)+q15,15,s_ptr);
  }else{
   vstore8(q0,0,s_ptr);vstore8(q1,1,s_ptr);vstore8(q2,2,s_ptr);vstore8(q3,3,s_ptr);
   vstore8(q4,4,s_ptr);vstore8(q5,5,s_ptr);vstore8(q6,6,s_ptr);vstore8(q7,7,s_ptr);
   vstore8(q8,8,s_ptr);vstore8(q9,9,s_ptr);vstore8(q10,10,s_ptr);vstore8(q11,11,s_ptr);
   vstore8(q12,12,s_ptr);vstore8(q13,13,s_ptr);vstore8(q14,14,s_ptr);vstore8(q15,15,s_ptr);
  }
  if(debug){
   vstore8(q0,0,dbg_ptr);vstore8(q1,1,dbg_ptr);vstore8(q2,2,dbg_ptr);vstore8(q3,3,dbg_ptr);
   vstore8(q4,4,dbg_ptr);vstore8(q5,5,dbg_ptr);vstore8(q6,6,dbg_ptr);vstore8(q7,7,dbg_ptr);
   vstore8(q8,8,dbg_ptr);vstore8(q9,9,dbg_ptr);vstore8(q10,10,dbg_ptr);vstore8(q11,11,dbg_ptr);
   vstore8(q12,12,dbg_ptr);vstore8(q13,13,dbg_ptr);vstore8(q14,14,dbg_ptr);vstore8(q15,15,dbg_ptr);
  }
  short8 vmin8=min(min(min(q0,q1),min(q2,q3)),min(min(q4,q5),min(q6,q7)));
  vmin8=min(vmin8,min(min(min(q8,q9),min(q10,q11)),min(min(q12,q13),min(q14,q15))));
  m=hmin_s8(vmin8);
  if(debug)debugMin[(size_t)dir*H*N+(size_t)y0_pos*N+x0_pos]=(int)m;
  ++pos; c_ptr+=step_elems; s_ptr+=step_elems; if(debug)dbg_ptr+=step_elems;
 }
 short vp1s=(short)p1, p2mp1=(short)(p2-p1), p2s=(short)p2;
 short8 vp1=(short8)(vp1s);
 for(;pos<stop;++pos){
  short sent=m+p2mp1; short carry_l=sent;
  short8 vm=(short8)(m), vp2=(short8)((short)(m+p2s)), vmin8=(short8)(32767);
  SGM_WI_STEP_S8(0,q0,q1.s0)   SGM_WI_STEP_S8(1,q1,q2.s0)   SGM_WI_STEP_S8(2,q2,q3.s0)   SGM_WI_STEP_S8(3,q3,q4.s0)
  SGM_WI_STEP_S8(4,q4,q5.s0)   SGM_WI_STEP_S8(5,q5,q6.s0)   SGM_WI_STEP_S8(6,q6,q7.s0)   SGM_WI_STEP_S8(7,q7,q8.s0)
  SGM_WI_STEP_S8(8,q8,q9.s0)   SGM_WI_STEP_S8(9,q9,q10.s0)  SGM_WI_STEP_S8(10,q10,q11.s0) SGM_WI_STEP_S8(11,q11,q12.s0)
  SGM_WI_STEP_S8(12,q12,q13.s0) SGM_WI_STEP_S8(13,q13,q14.s0) SGM_WI_STEP_S8(14,q14,q15.s0) SGM_WI_STEP_S8(15,q15,sent)
  m=hmin_s8(vmin8);
  if(debug){int x=dir==2?line:(dir==1?N-1-pos:pos),y=dir==2?pos:line;debugMin[(size_t)dir*H*N+(size_t)y*N+x]=(int)m;dbg_ptr+=step_elems;}
  c_ptr+=step_elems; s_ptr+=step_elems;
 }
 if(save_rolling){
  __global short* r_ptr=rolling+(size_t)line*128;
  vstore8(q0,0,r_ptr);vstore8(q1,1,r_ptr);vstore8(q2,2,r_ptr);vstore8(q3,3,r_ptr);
  vstore8(q4,4,r_ptr);vstore8(q5,5,r_ptr);vstore8(q6,6,r_ptr);vstore8(q7,7,r_ptr);
  vstore8(q8,8,r_ptr);vstore8(q9,9,r_ptr);vstore8(q10,10,r_ptr);vstore8(q11,11,r_ptr);
  vstore8(q12,12,r_ptr);vstore8(q13,13,r_ptr);vstore8(q14,14,r_ptr);vstore8(q15,15,r_ptr);
 }
}

#define SGM_WI_STEP_I4(K,PK,RIGHT_SCALAR) \
 {int next_c=PK.s3; \
  int4 pm1=(int4)(carry_l,PK.s0,PK.s1,PK.s2); \
  int4 pp1=(int4)(PK.s1,PK.s2,PK.s3,(RIGHT_SCALAR)); \
  int4 best=min(min(PK,vp2),min(pm1+vp1,pp1+vp1)); \
  int4 cv=vload4(K,c_ptr)+(best-vm); \
  PK=cv; vmin4=min(vmin4,cv); carry_l=next_c; \
  if(dir)vstore4(vload4(K,s_ptr)+cv,K,s_ptr); else vstore4(cv,K,s_ptr); \
  if(debug)vstore4(cv,K,dbg_ptr);}

__kernel void path_wi_vec32(__global const int* C,__global int* S,__global int* rolling,
 __global int* debugL,__global int* debugMin,int N,int H,int D,int dir,int start,int stop,int p1,int p2,int debug,int carry,int save_rolling,int lines) {
 int line=(int)get_global_id(0); if(line>=lines||start>=stop)return;
 (void)D;
 int4 q0,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,q11,q12,q13,q14,q15;
 int4 q16,q17,q18,q19,q20,q21,q22,q23,q24,q25,q26,q27,q28,q29,q30,q31;
 int m=0, pos=start;
 ptrdiff_t step_elems=(dir==2)?((ptrdiff_t)N*128):(dir==1?-128:128);
 int x0_pos=dir==2?line:(dir==1?N-1-pos:pos), y0_pos=dir==2?pos:line;
 size_t base0=((size_t)y0_pos*N+x0_pos)*128;
 __global const int* c_ptr=C+base0; __global int* s_ptr=S+base0;
 __global int* dbg_ptr=debug?(debugL+((size_t)dir*H*N*128)+base0):S;
 int has_pred=(start!=0)||(dir==2&&carry!=0);
 if(has_pred){
  __global const int* r_ptr=rolling+(size_t)line*128;
  q0=vload4(0,r_ptr);q1=vload4(1,r_ptr);q2=vload4(2,r_ptr);q3=vload4(3,r_ptr);q4=vload4(4,r_ptr);q5=vload4(5,r_ptr);q6=vload4(6,r_ptr);q7=vload4(7,r_ptr);
  q8=vload4(8,r_ptr);q9=vload4(9,r_ptr);q10=vload4(10,r_ptr);q11=vload4(11,r_ptr);q12=vload4(12,r_ptr);q13=vload4(13,r_ptr);q14=vload4(14,r_ptr);q15=vload4(15,r_ptr);
  q16=vload4(16,r_ptr);q17=vload4(17,r_ptr);q18=vload4(18,r_ptr);q19=vload4(19,r_ptr);q20=vload4(20,r_ptr);q21=vload4(21,r_ptr);q22=vload4(22,r_ptr);q23=vload4(23,r_ptr);
  q24=vload4(24,r_ptr);q25=vload4(25,r_ptr);q26=vload4(26,r_ptr);q27=vload4(27,r_ptr);q28=vload4(28,r_ptr);q29=vload4(29,r_ptr);q30=vload4(30,r_ptr);q31=vload4(31,r_ptr);
  int4 a=min(min(min(q0,q1),min(q2,q3)),min(min(q4,q5),min(q6,q7)));
  int4 b=min(min(min(q8,q9),min(q10,q11)),min(min(q12,q13),min(q14,q15)));
  int4 c=min(min(min(q16,q17),min(q18,q19)),min(min(q20,q21),min(q22,q23)));
  int4 d=min(min(min(q24,q25),min(q26,q27)),min(min(q28,q29),min(q30,q31)));
  m=hmin_i4(min(min(a,b),min(c,d)));
 }else{
  q0=vload4(0,c_ptr);q1=vload4(1,c_ptr);q2=vload4(2,c_ptr);q3=vload4(3,c_ptr);q4=vload4(4,c_ptr);q5=vload4(5,c_ptr);q6=vload4(6,c_ptr);q7=vload4(7,c_ptr);
  q8=vload4(8,c_ptr);q9=vload4(9,c_ptr);q10=vload4(10,c_ptr);q11=vload4(11,c_ptr);q12=vload4(12,c_ptr);q13=vload4(13,c_ptr);q14=vload4(14,c_ptr);q15=vload4(15,c_ptr);
  q16=vload4(16,c_ptr);q17=vload4(17,c_ptr);q18=vload4(18,c_ptr);q19=vload4(19,c_ptr);q20=vload4(20,c_ptr);q21=vload4(21,c_ptr);q22=vload4(22,c_ptr);q23=vload4(23,c_ptr);
  q24=vload4(24,c_ptr);q25=vload4(25,c_ptr);q26=vload4(26,c_ptr);q27=vload4(27,c_ptr);q28=vload4(28,c_ptr);q29=vload4(29,c_ptr);q30=vload4(30,c_ptr);q31=vload4(31,c_ptr);
  #define SGM_INIT_STORE_I4(K,PK) if(dir)vstore4(vload4(K,s_ptr)+PK,K,s_ptr);else vstore4(PK,K,s_ptr); if(debug)vstore4(PK,K,dbg_ptr);
  SGM_INIT_STORE_I4(0,q0) SGM_INIT_STORE_I4(1,q1) SGM_INIT_STORE_I4(2,q2) SGM_INIT_STORE_I4(3,q3) SGM_INIT_STORE_I4(4,q4) SGM_INIT_STORE_I4(5,q5) SGM_INIT_STORE_I4(6,q6) SGM_INIT_STORE_I4(7,q7)
  SGM_INIT_STORE_I4(8,q8) SGM_INIT_STORE_I4(9,q9) SGM_INIT_STORE_I4(10,q10) SGM_INIT_STORE_I4(11,q11) SGM_INIT_STORE_I4(12,q12) SGM_INIT_STORE_I4(13,q13) SGM_INIT_STORE_I4(14,q14) SGM_INIT_STORE_I4(15,q15)
  SGM_INIT_STORE_I4(16,q16) SGM_INIT_STORE_I4(17,q17) SGM_INIT_STORE_I4(18,q18) SGM_INIT_STORE_I4(19,q19) SGM_INIT_STORE_I4(20,q20) SGM_INIT_STORE_I4(21,q21) SGM_INIT_STORE_I4(22,q22) SGM_INIT_STORE_I4(23,q23)
  SGM_INIT_STORE_I4(24,q24) SGM_INIT_STORE_I4(25,q25) SGM_INIT_STORE_I4(26,q26) SGM_INIT_STORE_I4(27,q27) SGM_INIT_STORE_I4(28,q28) SGM_INIT_STORE_I4(29,q29) SGM_INIT_STORE_I4(30,q30) SGM_INIT_STORE_I4(31,q31)
  #undef SGM_INIT_STORE_I4
  int4 a=min(min(min(q0,q1),min(q2,q3)),min(min(q4,q5),min(q6,q7)));
  int4 b=min(min(min(q8,q9),min(q10,q11)),min(min(q12,q13),min(q14,q15)));
  int4 c=min(min(min(q16,q17),min(q18,q19)),min(min(q20,q21),min(q22,q23)));
  int4 d=min(min(min(q24,q25),min(q26,q27)),min(min(q28,q29),min(q30,q31)));
  m=hmin_i4(min(min(a,b),min(c,d)));
  if(debug)debugMin[(size_t)dir*H*N+(size_t)y0_pos*N+x0_pos]=m;
  ++pos; c_ptr+=step_elems; s_ptr+=step_elems; if(debug)dbg_ptr+=step_elems;
 }
 int4 vp1=(int4)(p1); int p2mp1=p2-p1;
 for(;pos<stop;++pos){
  int sent=m+p2mp1, carry_l=sent;
  int4 vm=(int4)(m), vp2=(int4)(m+p2), vmin4=(int4)(2147483647);
  SGM_WI_STEP_I4(0,q0,q1.s0)    SGM_WI_STEP_I4(1,q1,q2.s0)    SGM_WI_STEP_I4(2,q2,q3.s0)    SGM_WI_STEP_I4(3,q3,q4.s0)
  SGM_WI_STEP_I4(4,q4,q5.s0)    SGM_WI_STEP_I4(5,q5,q6.s0)    SGM_WI_STEP_I4(6,q6,q7.s0)    SGM_WI_STEP_I4(7,q7,q8.s0)
  SGM_WI_STEP_I4(8,q8,q9.s0)    SGM_WI_STEP_I4(9,q9,q10.s0)   SGM_WI_STEP_I4(10,q10,q11.s0) SGM_WI_STEP_I4(11,q11,q12.s0)
  SGM_WI_STEP_I4(12,q12,q13.s0) SGM_WI_STEP_I4(13,q13,q14.s0) SGM_WI_STEP_I4(14,q14,q15.s0) SGM_WI_STEP_I4(15,q15,q16.s0)
  SGM_WI_STEP_I4(16,q16,q17.s0) SGM_WI_STEP_I4(17,q17,q18.s0) SGM_WI_STEP_I4(18,q18,q19.s0) SGM_WI_STEP_I4(19,q19,q20.s0)
  SGM_WI_STEP_I4(20,q20,q21.s0) SGM_WI_STEP_I4(21,q21,q22.s0) SGM_WI_STEP_I4(22,q22,q23.s0) SGM_WI_STEP_I4(23,q23,q24.s0)
  SGM_WI_STEP_I4(24,q24,q25.s0) SGM_WI_STEP_I4(25,q25,q26.s0) SGM_WI_STEP_I4(26,q26,q27.s0) SGM_WI_STEP_I4(27,q27,q28.s0)
  SGM_WI_STEP_I4(28,q28,q29.s0) SGM_WI_STEP_I4(29,q29,q30.s0) SGM_WI_STEP_I4(30,q30,q31.s0) SGM_WI_STEP_I4(31,q31,sent)
  m=hmin_i4(vmin4);
  if(debug){int x=dir==2?line:(dir==1?N-1-pos:pos),y=dir==2?pos:line;debugMin[(size_t)dir*H*N+(size_t)y*N+x]=m;dbg_ptr+=step_elems;}
  c_ptr+=step_elems; s_ptr+=step_elems;
 }
 if(save_rolling){
  __global int* r_ptr=rolling+(size_t)line*128;
  vstore4(q0,0,r_ptr);vstore4(q1,1,r_ptr);vstore4(q2,2,r_ptr);vstore4(q3,3,r_ptr);vstore4(q4,4,r_ptr);vstore4(q5,5,r_ptr);vstore4(q6,6,r_ptr);vstore4(q7,7,r_ptr);
  vstore4(q8,8,r_ptr);vstore4(q9,9,r_ptr);vstore4(q10,10,r_ptr);vstore4(q11,11,r_ptr);vstore4(q12,12,r_ptr);vstore4(q13,13,r_ptr);vstore4(q14,14,r_ptr);vstore4(q15,15,r_ptr);
  vstore4(q16,16,r_ptr);vstore4(q17,17,r_ptr);vstore4(q18,18,r_ptr);vstore4(q19,19,r_ptr);vstore4(q20,20,r_ptr);vstore4(q21,21,r_ptr);vstore4(q22,22,r_ptr);vstore4(q23,23,r_ptr);
  vstore4(q24,24,r_ptr);vstore4(q25,25,r_ptr);vstore4(q26,26,r_ptr);vstore4(q27,27,r_ptr);vstore4(q28,28,r_ptr);vstore4(q29,29,r_ptr);vstore4(q30,30,r_ptr);vstore4(q31,31,r_ptr);
 }
}
#undef SGM_WI_STEP_S8
#undef SGM_WI_STEP_I4

// Mode 4 (Experiments A, B4, E): Contiguous vectorized register-state sub-WG kernels
// for D=128. SUB_WG lanes (4, 8, 16, or 32) collaborate on one scanline, and each WG
// packs (wg / SUB_WG) independent scanlines (uniform barriers across active/inactive sub-groups).
// Predecessor state stays 100% in registers; only boundary halos + lane rmin cross 1 barrier/pixel.
inline short hmin_s4(short4 v){short2 a=min(v.lo,v.hi);return min(a.x,a.y);}
inline short red_sub_s16(__local const short* p,int sub_wg){
 if(sub_wg==4)return hmin_s4(vload4(0,p));
 if(sub_wg==8)return hmin_s8(vload8(0,p));
 if(sub_wg==16)return hmin_s8(min(vload8(0,p),vload8(1,p)));
 return hmin_s8(min(min(vload8(0,p),vload8(1,p)),min(vload8(2,p),vload8(3,p))));
}
inline int red_sub_i32(__local const int* p,int sub_wg){
 if(sub_wg==4)return hmin_i4(vload4(0,p));
 if(sub_wg==8)return hmin_i4(min(vload4(0,p),vload4(1,p)));
 if(sub_wg==16)return hmin_i4(min(min(vload4(0,p),vload4(1,p)),min(vload4(2,p),vload4(3,p))));
 int4 a=min(min(vload4(0,p),vload4(1,p)),min(vload4(2,p),vload4(3,p)));
 int4 b=min(min(vload4(4,p),vload4(5,p)),min(vload4(6,p),vload4(7,p)));
 return hmin_i4(min(a,b));
}

#define SGM_VEC_STEP_S8(IDX,QV,LVAL,RVAL) \
 {short next_c=QV.s7; \
  short8 pm1=(short8)((LVAL),QV.s0,QV.s1,QV.s2,QV.s3,QV.s4,QV.s5,QV.s6); \
  short8 pp1=(short8)(QV.s1,QV.s2,QV.s3,QV.s4,QV.s5,QV.s6,QV.s7,(RVAL)); \
  short8 best=min(min(QV,vp2),min(pm1+vp1,pp1+vp1)); \
  short8 cv=vload8((IDX),c_ptr)+(best-vm); \
  QV=cv; vmin8=min(vmin8,cv); carry_l=next_c; \
  if(dir)vstore8(vload8((IDX),s_ptr)+cv,(IDX),s_ptr); else vstore8(cv,(IDX),s_ptr); \
  if(debug)vstore8(cv,(IDX),dbg_ptr);}

#define SGM_VEC_STEP_I4(IDX,QV,LVAL,RVAL) \
 {int next_c=QV.s3; \
  int4 pm1=(int4)((LVAL),QV.s0,QV.s1,QV.s2); \
  int4 pp1=(int4)(QV.s1,QV.s2,QV.s3,(RVAL)); \
  int4 best=min(min(QV,vp2),min(pm1+vp1,pp1+vp1)); \
  int4 cv=vload4((IDX),c_ptr)+(best-vm); \
  QV=cv; vmin4=min(vmin4,cv); carry_l=next_c; \
  if(dir)vstore4(vload4((IDX),s_ptr)+cv,(IDX),s_ptr); else vstore4(cv,(IDX),s_ptr); \
  if(debug)vstore4(cv,(IDX),dbg_ptr);}

#define DEFINE_SUBWG_S16(NAME,SUB_WG,DECL_Q,LOAD_ROLL,LOAD_ROLL_HALO,LOAD_INIT,REDUCE_Q,FIRST_Q,LAST_Q,STEP_Q,STORE_ROLL) \
__kernel void NAME(__global const short* C,__global short* S,__global short* rolling,__global int* rollingMin, \
 __global short* debugL,__global int* debugMin,int N,int H,int dir,int start,int stop,int p1,int p2,int debug,int carry,int save_rolling,int lines,int use_rmin) { \
 if(start>=stop)return; \
 int lid=(int)get_local_id(0), wg=(int)get_local_size(0); \
 int sl=lid&(SUB_WG-1), sg_base=lid-sl; \
 int line=(int)get_group_id(0)*(wg/SUB_WG)+(lid/SUB_WG); \
 int active=(line<lines); \
 __local short halo_L[2][128]; __local short halo_R[2][128]; __local short red[2][128]; \
 DECL_Q \
 short m=0, left_h=0, right_h=0, rmin=0; \
 short vp1s=(short)p1, p2mp1=(short)(p2-p1), p2s=(short)p2; \
 short8 vp1=(short8)(vp1s); \
 int slot=0, pos=start; \
 int need_save_min=(save_rolling&&use_rmin); \
 ptrdiff_t step_elems=(dir==2)?((ptrdiff_t)N*128):(dir==1?-128:128); \
 int safe_line=active?line:0; \
 int x0_pos=dir==2?safe_line:(dir==1?N-1-pos:pos), y0_pos=dir==2?pos:safe_line; \
 size_t base0=((size_t)y0_pos*N+x0_pos)*128; \
 __global const short* c_ptr=C+base0; __global short* s_ptr=S+base0; \
 __global short* dbg_ptr=debug?(debugL+((size_t)dir*H*N*128)+base0):S; \
 int has_pred=(start!=0)||(dir==2&&carry!=0); \
 if(has_pred){ \
  if(use_rmin&&dir==2&&carry!=0&&start==0){ \
   if(active){ \
    __global const short* r_ptr=rolling+(size_t)line*128; \
    LOAD_ROLL \
    m=(short)rollingMin[line]; \
    short sent=m+p2mp1; \
    LOAD_ROLL_HALO \
   } \
  }else{ \
   if(active){__global const short* r_ptr=rolling+(size_t)line*128; LOAD_ROLL REDUCE_Q} \
   halo_L[0][lid]=FIRST_Q; halo_R[0][lid]=LAST_Q; red[0][lid]=rmin; \
   barrier(CLK_LOCAL_MEM_FENCE); \
   m=red_sub_s16(&red[0][sg_base],SUB_WG); \
   short sent=m+p2mp1; \
   left_h=(sl>0)?halo_R[0][lid-1]:sent; right_h=(sl+1<SUB_WG)?halo_L[0][lid+1]:sent; \
   slot=1; \
  } \
 }else{ \
  if(active){LOAD_INIT REDUCE_Q} \
  if((pos+1<stop)||debug||need_save_min){ \
   halo_L[0][lid]=FIRST_Q; halo_R[0][lid]=LAST_Q; red[0][lid]=rmin; \
   barrier(CLK_LOCAL_MEM_FENCE); \
   m=red_sub_s16(&red[0][sg_base],SUB_WG); \
   short sent=m+p2mp1; \
   left_h=(sl>0)?halo_R[0][lid-1]:sent; right_h=(sl+1<SUB_WG)?halo_L[0][lid+1]:sent; \
   if(debug&&active&&sl==0)debugMin[(size_t)dir*H*N+(size_t)y0_pos*N+x0_pos]=(int)m; \
   slot=1; \
  } \
  ++pos; c_ptr+=step_elems; s_ptr+=step_elems; if(debug)dbg_ptr+=step_elems; \
 } \
 for(;pos<stop;++pos){ \
  if(active){ \
   short carry_l=left_h; short8 vm=(short8)(m), vp2=(short8)((short)(m+p2s)), vmin8=(short8)(32767); \
   (void)carry_l;(void)vmin8; \
   STEP_Q \
   REDUCE_Q \
  } \
  if((pos+1<stop)||debug||need_save_min){ \
   halo_L[slot][lid]=FIRST_Q; halo_R[slot][lid]=LAST_Q; red[slot][lid]=rmin; \
   barrier(CLK_LOCAL_MEM_FENCE); \
   m=red_sub_s16(&red[slot][sg_base],SUB_WG); \
   short sent=m+p2mp1; \
   left_h=(sl>0)?halo_R[slot][lid-1]:sent; right_h=(sl+1<SUB_WG)?halo_L[slot][lid+1]:sent; \
   if(debug&&active&&sl==0){int x=dir==2?line:(dir==1?N-1-pos:pos),y=dir==2?pos:line;debugMin[(size_t)dir*H*N+(size_t)y*N+x]=(int)m;} \
   slot^=1; \
  } \
  c_ptr+=step_elems; s_ptr+=step_elems; if(debug)dbg_ptr+=step_elems; \
 } \
 if(save_rolling&&active){ \
  __global short* r_ptr=rolling+(size_t)line*128; STORE_ROLL \
  if(use_rmin&&sl==0)rollingMin[line]=(int)m; \
 } \
}

// SUB_WG = 4 (32 disparities = 4 x short8 per lane)
DEFINE_SUBWG_S16(path_sub4_16, 4,
 short8 q0=(short8)(0); short8 q1=(short8)(0); short8 q2=(short8)(0); short8 q3=(short8)(0);,
 {int b=sl*4;q0=vload8(b,r_ptr);q1=vload8(b+1,r_ptr);q2=vload8(b+2,r_ptr);q3=vload8(b+3,r_ptr);},
 {int d0=sl*32; left_h=(sl>0)?r_ptr[d0-1]:sent; right_h=(sl+1<4)?r_ptr[d0+32]:sent;},
 {int b=sl*4;q0=vload8(b,c_ptr);q1=vload8(b+1,c_ptr);q2=vload8(b+2,c_ptr);q3=vload8(b+3,c_ptr);
  if(dir){vstore8(vload8(b,s_ptr)+q0,b,s_ptr);vstore8(vload8(b+1,s_ptr)+q1,b+1,s_ptr);vstore8(vload8(b+2,s_ptr)+q2,b+2,s_ptr);vstore8(vload8(b+3,s_ptr)+q3,b+3,s_ptr);}
  else{vstore8(q0,b,s_ptr);vstore8(q1,b+1,s_ptr);vstore8(q2,b+2,s_ptr);vstore8(q3,b+3,s_ptr);}
  if(debug){vstore8(q0,b,dbg_ptr);vstore8(q1,b+1,dbg_ptr);vstore8(q2,b+2,dbg_ptr);vstore8(q3,b+3,dbg_ptr);}},
 {rmin=hmin_s8(min(min(q0,q1),min(q2,q3)));},
 q0.s0, q3.s7,
 {int b=sl*4; SGM_VEC_STEP_S8(b,q0,carry_l,q1.s0) SGM_VEC_STEP_S8(b+1,q1,carry_l,q2.s0) SGM_VEC_STEP_S8(b+2,q2,carry_l,q3.s0) SGM_VEC_STEP_S8(b+3,q3,carry_l,right_h)},
 {int b=sl*4;vstore8(q0,b,r_ptr);vstore8(q1,b+1,r_ptr);vstore8(q2,b+2,r_ptr);vstore8(q3,b+3,r_ptr);})

// SUB_WG = 8 (16 disparities = 2 x short8 per lane — exact Mali preferred_multiple=8)
DEFINE_SUBWG_S16(path_sub8_16, 8,
 short8 q0=(short8)(0); short8 q1=(short8)(0);,
 {int b=sl*2;q0=vload8(b,r_ptr);q1=vload8(b+1,r_ptr);},
 {int d0=sl*16; left_h=(sl>0)?r_ptr[d0-1]:sent; right_h=(sl+1<8)?r_ptr[d0+16]:sent;},
 {int b=sl*2;q0=vload8(b,c_ptr);q1=vload8(b+1,c_ptr);
  if(dir){vstore8(vload8(b,s_ptr)+q0,b,s_ptr);vstore8(vload8(b+1,s_ptr)+q1,b+1,s_ptr);}
  else{vstore8(q0,b,s_ptr);vstore8(q1,b+1,s_ptr);}
  if(debug){vstore8(q0,b,dbg_ptr);vstore8(q1,b+1,dbg_ptr);}},
 {rmin=hmin_s8(min(q0,q1));},
 q0.s0, q1.s7,
 {int b=sl*2; SGM_VEC_STEP_S8(b,q0,carry_l,q1.s0) SGM_VEC_STEP_S8(b+1,q1,carry_l,right_h)},
 {int b=sl*2;vstore8(q0,b,r_ptr);vstore8(q1,b+1,r_ptr);})

// SUB_WG = 16 (8 disparities = 1 x short8 per lane)
DEFINE_SUBWG_S16(path_sub16_16, 16,
 short8 q0=(short8)(0);,
 {q0=vload8(sl,r_ptr);},
 {int d0=sl*8; left_h=(sl>0)?r_ptr[d0-1]:sent; right_h=(sl+1<16)?r_ptr[d0+8]:sent;},
 {q0=vload8(sl,c_ptr);
  if(dir)vstore8(vload8(sl,s_ptr)+q0,sl,s_ptr); else vstore8(q0,sl,s_ptr);
  if(debug)vstore8(q0,sl,dbg_ptr);},
 {rmin=hmin_s8(q0);},
 q0.s0, q0.s7,
 {SGM_VEC_STEP_S8(sl,q0,left_h,right_h)},
 {vstore8(q0,sl,r_ptr);})

// SUB_WG = 32 (4 disparities = 1 x short4 per lane)
__kernel void path_sub32_16(__global const short* C,__global short* S,__global short* rolling,__global int* rollingMin,
 __global short* debugL,__global int* debugMin,int N,int H,int dir,int start,int stop,int p1,int p2,int debug,int carry,int save_rolling,int lines,int use_rmin) {
 if(start>=stop)return;
 int lid=(int)get_local_id(0), wg=(int)get_local_size(0);
 int sl=lid&31, sg_base=lid-sl;
 int line=(int)get_group_id(0)*(wg/32)+(lid/32);
 int active=(line<lines);
 int need_save_min=(save_rolling&&use_rmin);
 __local short halo_L[2][128]; __local short halo_R[2][128]; __local short red[2][128];
 short4 q0=(short4)(0);
 short m=0, left_h=0, right_h=0, rmin=0;
 short vp1s=(short)p1, p2mp1=(short)(p2-p1), p2s=(short)p2;
 short4 vp1=(short4)(vp1s);
 int slot=0, pos=start;
 ptrdiff_t step_elems=(dir==2)?((ptrdiff_t)N*128):(dir==1?-128:128);
 int safe_line=active?line:0;
 int x0_pos=dir==2?safe_line:(dir==1?N-1-pos:pos), y0_pos=dir==2?pos:safe_line;
 size_t base0=((size_t)y0_pos*N+x0_pos)*128;
 __global const short* c_ptr=C+base0; __global short* s_ptr=S+base0;
 __global short* dbg_ptr=debug?(debugL+((size_t)dir*H*N*128)+base0):S;
 int has_pred=(start!=0)||(dir==2&&carry!=0);
 if(has_pred){
  if(use_rmin&&dir==2&&carry!=0&&start==0){
   if(active){
    __global const short* r_ptr=rolling+(size_t)line*128;
    q0=vload4(sl,r_ptr); m=(short)rollingMin[line];
    short sent=m+p2mp1; int d0=sl*4;
    left_h=(sl>0)?r_ptr[d0-1]:sent; right_h=(sl+1<32)?r_ptr[d0+4]:sent;
   }
  }else{
   if(active){q0=vload4(sl,rolling+(size_t)line*128);rmin=hmin_s4(q0);}
   halo_L[0][lid]=q0.s0; halo_R[0][lid]=q0.s3; red[0][lid]=rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m=red_sub_s16(&red[0][sg_base],32);
   short sent=m+p2mp1;
   left_h=(sl>0)?halo_R[0][lid-1]:sent; right_h=(sl+1<32)?halo_L[0][lid+1]:sent;
   slot=1;
  }
 }else{
  if(active){
   q0=vload4(sl,c_ptr);
   if(dir)vstore4(vload4(sl,s_ptr)+q0,sl,s_ptr); else vstore4(q0,sl,s_ptr);
   if(debug)vstore4(q0,sl,dbg_ptr);
   rmin=hmin_s4(q0);
  }
  if((pos+1<stop)||debug||need_save_min){
   halo_L[0][lid]=q0.s0; halo_R[0][lid]=q0.s3; red[0][lid]=rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m=red_sub_s16(&red[0][sg_base],32);
   short sent=m+p2mp1;
   left_h=(sl>0)?halo_R[0][lid-1]:sent; right_h=(sl+1<32)?halo_L[0][lid+1]:sent;
   if(debug&&active&&sl==0)debugMin[(size_t)dir*H*N+(size_t)y0_pos*N+x0_pos]=(int)m;
   slot=1;
  }
  ++pos; c_ptr+=step_elems; s_ptr+=step_elems; if(debug)dbg_ptr+=step_elems;
 }
 for(;pos<stop;++pos){
  if(active){
   short4 vm=(short4)(m), vp2=(short4)((short)(m+p2s));
   short4 pm1=(short4)(left_h,q0.s0,q0.s1,q0.s2), pp1=(short4)(q0.s1,q0.s2,q0.s3,right_h);
   short4 best=min(min(q0,vp2),min(pm1+vp1,pp1+vp1));
   short4 cv=vload4(sl,c_ptr)+(best-vm);
   q0=cv; rmin=hmin_s4(cv);
   if(dir)vstore4(vload4(sl,s_ptr)+cv,sl,s_ptr); else vstore4(cv,sl,s_ptr);
   if(debug)vstore4(cv,sl,dbg_ptr);
  }
  if((pos+1<stop)||debug||need_save_min){
   halo_L[slot][lid]=q0.s0; halo_R[slot][lid]=q0.s3; red[slot][lid]=rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m=red_sub_s16(&red[slot][sg_base],32);
   short sent=m+p2mp1;
   left_h=(sl>0)?halo_R[slot][lid-1]:sent; right_h=(sl+1<32)?halo_L[slot][lid+1]:sent;
   if(debug&&active&&sl==0){int x=dir==2?line:(dir==1?N-1-pos:pos),y=dir==2?pos:line;debugMin[(size_t)dir*H*N+(size_t)y*N+x]=(int)m;}
   slot^=1;
  }
  c_ptr+=step_elems; s_ptr+=step_elems; if(debug)dbg_ptr+=step_elems;
 }
 if(save_rolling&&active){
  vstore4(q0,sl,rolling+(size_t)line*128);
  if(use_rmin&&sl==0)rollingMin[line]=(int)m;
 }
}

#define DEFINE_SUBWG_I32(NAME,SUB_WG,DECL_Q,LOAD_ROLL,LOAD_ROLL_HALO,LOAD_INIT,REDUCE_Q,FIRST_Q,LAST_Q,STEP_Q,STORE_ROLL) \
__kernel void NAME(__global const int* C,__global int* S,__global int* rolling,__global int* rollingMin, \
 __global int* debugL,__global int* debugMin,int N,int H,int dir,int start,int stop,int p1,int p2,int debug,int carry,int save_rolling,int lines,int use_rmin) { \
 if(start>=stop)return; \
 int lid=(int)get_local_id(0), wg=(int)get_local_size(0); \
 int sl=lid&(SUB_WG-1), sg_base=lid-sl; \
 int line=(int)get_group_id(0)*(wg/SUB_WG)+(lid/SUB_WG); \
 int active=(line<lines); \
 int need_save_min=(save_rolling&&use_rmin); \
 __local int halo_L[2][128]; __local int halo_R[2][128]; __local int red[2][128]; \
 DECL_Q \
 int m=0, left_h=0, right_h=0, rmin=0, p2mp1=p2-p1; \
 int4 vp1=(int4)(p1); \
 int slot=0, pos=start; \
 ptrdiff_t step_elems=(dir==2)?((ptrdiff_t)N*128):(dir==1?-128:128); \
 int safe_line=active?line:0; \
 int x0_pos=dir==2?safe_line:(dir==1?N-1-pos:pos), y0_pos=dir==2?pos:safe_line; \
 size_t base0=((size_t)y0_pos*N+x0_pos)*128; \
 __global const int* c_ptr=C+base0; __global int* s_ptr=S+base0; \
 __global int* dbg_ptr=debug?(debugL+((size_t)dir*H*N*128)+base0):S; \
 int has_pred=(start!=0)||(dir==2&&carry!=0); \
 if(has_pred){ \
  if(use_rmin&&dir==2&&carry!=0&&start==0){ \
   if(active){ \
    __global const int* r_ptr=rolling+(size_t)line*128; \
    LOAD_ROLL \
    m=rollingMin[line]; \
    int sent=m+p2mp1; \
    LOAD_ROLL_HALO \
   } \
  }else{ \
   if(active){__global const int* r_ptr=rolling+(size_t)line*128; LOAD_ROLL REDUCE_Q} \
   halo_L[0][lid]=FIRST_Q; halo_R[0][lid]=LAST_Q; red[0][lid]=rmin; \
   barrier(CLK_LOCAL_MEM_FENCE); \
   m=red_sub_i32(&red[0][sg_base],SUB_WG); \
   int sent=m+p2mp1; \
   left_h=(sl>0)?halo_R[0][lid-1]:sent; right_h=(sl+1<SUB_WG)?halo_L[0][lid+1]:sent; \
   slot=1; \
  } \
 }else{ \
  if(active){LOAD_INIT REDUCE_Q} \
  if((pos+1<stop)||debug||need_save_min){ \
   halo_L[0][lid]=FIRST_Q; halo_R[0][lid]=LAST_Q; red[0][lid]=rmin; \
   barrier(CLK_LOCAL_MEM_FENCE); \
   m=red_sub_i32(&red[0][sg_base],SUB_WG); \
   int sent=m+p2mp1; \
   left_h=(sl>0)?halo_R[0][lid-1]:sent; right_h=(sl+1<SUB_WG)?halo_L[0][lid+1]:sent; \
   if(debug&&active&&sl==0)debugMin[(size_t)dir*H*N+(size_t)y0_pos*N+x0_pos]=m; \
   slot=1; \
  } \
  ++pos; c_ptr+=step_elems; s_ptr+=step_elems; if(debug)dbg_ptr+=step_elems; \
 } \
 for(;pos<stop;++pos){ \
  if(active){ \
   int carry_l=left_h; int4 vm=(int4)(m), vp2=(int4)(m+p2), vmin4=(int4)(2147483647); \
   (void)carry_l;(void)vmin4; \
   STEP_Q \
   REDUCE_Q \
  } \
  if((pos+1<stop)||debug||need_save_min){ \
   halo_L[slot][lid]=FIRST_Q; halo_R[slot][lid]=LAST_Q; red[slot][lid]=rmin; \
   barrier(CLK_LOCAL_MEM_FENCE); \
   m=red_sub_i32(&red[slot][sg_base],SUB_WG); \
   int sent=m+p2mp1; \
   left_h=(sl>0)?halo_R[slot][lid-1]:sent; right_h=(sl+1<SUB_WG)?halo_L[slot][lid+1]:sent; \
   if(debug&&active&&sl==0){int x=dir==2?line:(dir==1?N-1-pos:pos),y=dir==2?pos:line;debugMin[(size_t)dir*H*N+(size_t)y*N+x]=m;} \
   slot^=1; \
  } \
  c_ptr+=step_elems; s_ptr+=step_elems; if(debug)dbg_ptr+=step_elems; \
 } \
 if(save_rolling&&active){ \
  __global int* r_ptr=rolling+(size_t)line*128; STORE_ROLL \
  if(use_rmin&&sl==0)rollingMin[line]=m; \
 } \
}

#define SGM_SUB_INIT_I4(O,Q) if(dir)vstore4(vload4(b+(O),s_ptr)+(Q),b+(O),s_ptr);else vstore4((Q),b+(O),s_ptr); if(debug)vstore4((Q),b+(O),dbg_ptr);

// SUB_WG = 4 (32 disparities = 8 x int4 per lane)
DEFINE_SUBWG_I32(path_sub4_32, 4,
 int4 q0=(int4)(0); int4 q1=(int4)(0); int4 q2=(int4)(0); int4 q3=(int4)(0); int4 q4=(int4)(0); int4 q5=(int4)(0); int4 q6=(int4)(0); int4 q7=(int4)(0);,
 {int b=sl*8;q0=vload4(b,r_ptr);q1=vload4(b+1,r_ptr);q2=vload4(b+2,r_ptr);q3=vload4(b+3,r_ptr);q4=vload4(b+4,r_ptr);q5=vload4(b+5,r_ptr);q6=vload4(b+6,r_ptr);q7=vload4(b+7,r_ptr);},
 {int d0=sl*32; left_h=(sl>0)?r_ptr[d0-1]:sent; right_h=(sl+1<4)?r_ptr[d0+32]:sent;},
 {int b=sl*8;q0=vload4(b,c_ptr);q1=vload4(b+1,c_ptr);q2=vload4(b+2,c_ptr);q3=vload4(b+3,c_ptr);q4=vload4(b+4,c_ptr);q5=vload4(b+5,c_ptr);q6=vload4(b+6,c_ptr);q7=vload4(b+7,c_ptr);
  SGM_SUB_INIT_I4(0,q0) SGM_SUB_INIT_I4(1,q1) SGM_SUB_INIT_I4(2,q2) SGM_SUB_INIT_I4(3,q3) SGM_SUB_INIT_I4(4,q4) SGM_SUB_INIT_I4(5,q5) SGM_SUB_INIT_I4(6,q6) SGM_SUB_INIT_I4(7,q7)},
 {rmin=hmin_i4(min(min(min(q0,q1),min(q2,q3)),min(min(q4,q5),min(q6,q7))));},
 q0.s0, q7.s3,
 {int b=sl*8; SGM_VEC_STEP_I4(b,q0,carry_l,q1.s0) SGM_VEC_STEP_I4(b+1,q1,carry_l,q2.s0) SGM_VEC_STEP_I4(b+2,q2,carry_l,q3.s0) SGM_VEC_STEP_I4(b+3,q3,carry_l,q4.s0) SGM_VEC_STEP_I4(b+4,q4,carry_l,q5.s0) SGM_VEC_STEP_I4(b+5,q5,carry_l,q6.s0) SGM_VEC_STEP_I4(b+6,q6,carry_l,q7.s0) SGM_VEC_STEP_I4(b+7,q7,carry_l,right_h)},
 {int b=sl*8;vstore4(q0,b,r_ptr);vstore4(q1,b+1,r_ptr);vstore4(q2,b+2,r_ptr);vstore4(q3,b+3,r_ptr);vstore4(q4,b+4,r_ptr);vstore4(q5,b+5,r_ptr);vstore4(q6,b+6,r_ptr);vstore4(q7,b+7,r_ptr);})

// SUB_WG = 8 (16 disparities = 4 x int4 per lane)
DEFINE_SUBWG_I32(path_sub8_32, 8,
 int4 q0=(int4)(0); int4 q1=(int4)(0); int4 q2=(int4)(0); int4 q3=(int4)(0);,
 {int b=sl*4;q0=vload4(b,r_ptr);q1=vload4(b+1,r_ptr);q2=vload4(b+2,r_ptr);q3=vload4(b+3,r_ptr);},
 {int d0=sl*16; left_h=(sl>0)?r_ptr[d0-1]:sent; right_h=(sl+1<8)?r_ptr[d0+16]:sent;},
 {int b=sl*4;q0=vload4(b,c_ptr);q1=vload4(b+1,c_ptr);q2=vload4(b+2,c_ptr);q3=vload4(b+3,c_ptr);
  SGM_SUB_INIT_I4(0,q0) SGM_SUB_INIT_I4(1,q1) SGM_SUB_INIT_I4(2,q2) SGM_SUB_INIT_I4(3,q3)},
 {rmin=hmin_i4(min(min(q0,q1),min(q2,q3)));},
 q0.s0, q3.s3,
 {int b=sl*4; SGM_VEC_STEP_I4(b,q0,carry_l,q1.s0) SGM_VEC_STEP_I4(b+1,q1,carry_l,q2.s0) SGM_VEC_STEP_I4(b+2,q2,carry_l,q3.s0) SGM_VEC_STEP_I4(b+3,q3,carry_l,right_h)},
 {int b=sl*4;vstore4(q0,b,r_ptr);vstore4(q1,b+1,r_ptr);vstore4(q2,b+2,r_ptr);vstore4(q3,b+3,r_ptr);})

// SUB_WG = 16 (8 disparities = 2 x int4 per lane)
DEFINE_SUBWG_I32(path_sub16_32, 16,
 int4 q0=(int4)(0); int4 q1=(int4)(0);,
 {int b=sl*2;q0=vload4(b,r_ptr);q1=vload4(b+1,r_ptr);},
 {int d0=sl*8; left_h=(sl>0)?r_ptr[d0-1]:sent; right_h=(sl+1<16)?r_ptr[d0+8]:sent;},
 {int b=sl*2;q0=vload4(b,c_ptr);q1=vload4(b+1,c_ptr);
  if(dir){vstore4(vload4(b,s_ptr)+q0,b,s_ptr);vstore4(vload4(b+1,s_ptr)+q1,b+1,s_ptr);}
  else{vstore4(q0,b,s_ptr);vstore4(q1,b+1,s_ptr);}
  if(debug){vstore4(q0,b,dbg_ptr);vstore4(q1,b+1,dbg_ptr);}},
 {rmin=hmin_i4(min(q0,q1));},
 q0.s0, q1.s3,
 {int b=sl*2; SGM_VEC_STEP_I4(b,q0,carry_l,q1.s0) SGM_VEC_STEP_I4(b+1,q1,carry_l,right_h)},
 {int b=sl*2;vstore4(q0,b,r_ptr);vstore4(q1,b+1,r_ptr);})

#undef SGM_SUB_INIT_I4

// SUB_WG = 32 (4 disparities = 1 x int4 per lane)
DEFINE_SUBWG_I32(path_sub32_32, 32,
 int4 q0=(int4)(0);,
 {q0=vload4(sl,r_ptr);},
 {int d0=sl*4; left_h=(sl>0)?r_ptr[d0-1]:sent; right_h=(sl+1<32)?r_ptr[d0+4]:sent;},
 {q0=vload4(sl,c_ptr);
  if(dir)vstore4(vload4(sl,s_ptr)+q0,sl,s_ptr); else vstore4(q0,sl,s_ptr);
  if(debug)vstore4(q0,sl,dbg_ptr);},
 {rmin=hmin_i4(q0);},
 q0.s0, q0.s3,
 {SGM_VEC_STEP_I4(sl,q0,left_h,right_h)},
 {vstore4(q0,sl,r_ptr);})

#undef SGM_VEC_STEP_S8
#undef SGM_VEC_STEP_I4
#undef DEFINE_SUBWG_S16
#undef DEFINE_SUBWG_I32

// Intra-WG Bidirectional Horizontal Meet-in-the-Middle Kernels (Experiment D + E):
// 16 lanes per row: lanes [0..7] execute L->R (dir=0), lanes [8..15] execute R->L (dir=1).
// Phase 1 (pos < N/2): disjoint x, write-only S (zero S reads!).
// Midpoint (odd N) + intra-WG CLK_GLOBAL_MEM_FENCE: race-free handover with zero extra buffers.
// Phase 2 (pos >= (N+1)/2): disjoint x, accumulate S += Lr.
__kernel void path_bidir_h16(__global const short* C,__global short* S,
 __global short* debugL,__global int* debugMin,int N,int H,int p1,int p2,int debug,int rows_h) {
 if(N<=0)return;
 int lid=(int)get_local_id(0), wg=(int)get_local_size(0);
 int sl=lid&7, dir_half=(lid>>3)&1, row_in_wg=lid>>4, sg_base=lid-sl;
 int line=(int)get_group_id(0)*(wg>>4)+row_in_wg;
 int active=(line<rows_h);
 __local short halo_L[2][64]; __local short halo_R[2][64]; __local short red[2][64];
 __local short mid_buf[4][128];
 short8 q0=(short8)(0), q1=(short8)(0);
 short m=0, left_h=0, right_h=0, rmin=0;
 short vp1s=(short)p1, p2mp1=(short)(p2-p1), p2s=(short)p2;
 short8 vp1=(short8)(vp1s);
 int slot=0, mid=N>>1, odd=N&1, b=sl*2;
 int safe_line=active?line:0;
 ptrdiff_t step_elems=dir_half?-128:128;
 int x_start=dir_half?(N-1):0;
 size_t base0=((size_t)safe_line*N+x_start)*128;
 __global const short* c_ptr=C+base0; __global short* s_ptr=S+base0;
 __global short* dbg_ptr=debug?(debugL+((size_t)dir_half*H*N*128)+base0):S;

 for(int pos=0;pos<mid;++pos){
  if(active){
   if(pos==0){q0=vload8(b,c_ptr); q1=vload8(b+1,c_ptr);}
   else{
    short8 vm=(short8)(m), vp2=(short8)((short)(m+p2s));
    short c0=q0.s7;
    short8 pm0=(short8)(left_h,q0.s0,q0.s1,q0.s2,q0.s3,q0.s4,q0.s5,q0.s6);
    short8 pp0=(short8)(q0.s1,q0.s2,q0.s3,q0.s4,q0.s5,q0.s6,q0.s7,q1.s0);
    q0=vload8(b,c_ptr)+(min(min(q0,vp2),min(pm0+vp1,pp0+vp1))-vm);
    short8 pm1=(short8)(c0,q1.s0,q1.s1,q1.s2,q1.s3,q1.s4,q1.s5,q1.s6);
    short8 pp1=(short8)(q1.s1,q1.s2,q1.s3,q1.s4,q1.s5,q1.s6,q1.s7,right_h);
    q1=vload8(b+1,c_ptr)+(min(min(q1,vp2),min(pm1+vp1,pp1+vp1))-vm);
   }
   vstore8(q0,b,s_ptr); vstore8(q1,b+1,s_ptr);
   if(debug){vstore8(q0,b,dbg_ptr); vstore8(q1,b+1,dbg_ptr);}
   rmin=hmin_s8(min(q0,q1));
  }
  halo_L[slot][lid]=q0.s0; halo_R[slot][lid]=q1.s7; red[slot][lid]=rmin;
  if(!odd&&pos+1==mid)barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);
  else barrier(CLK_LOCAL_MEM_FENCE);
  m=red_sub_s16(&red[slot][sg_base],8);
  short sent=m+p2mp1;
  left_h=(sl>0)?halo_R[slot][lid-1]:sent; right_h=(sl+1<8)?halo_L[slot][lid+1]:sent;
  if(debug&&active&&sl==0){int x=dir_half?(N-1-pos):pos;debugMin[(size_t)dir_half*H*N+(size_t)line*N+x]=(int)m;}
  slot^=1; c_ptr+=step_elems; s_ptr+=step_elems; if(debug)dbg_ptr+=step_elems;
 }
 if(odd){
  int pos=mid;
  if(active){
   if(pos==0){q0=vload8(b,c_ptr); q1=vload8(b+1,c_ptr);}
   else{
    short8 vm=(short8)(m), vp2=(short8)((short)(m+p2s));
    short c0=q0.s7;
    short8 pm0=(short8)(left_h,q0.s0,q0.s1,q0.s2,q0.s3,q0.s4,q0.s5,q0.s6);
    short8 pp0=(short8)(q0.s1,q0.s2,q0.s3,q0.s4,q0.s5,q0.s6,q0.s7,q1.s0);
    q0=vload8(b,c_ptr)+(min(min(q0,vp2),min(pm0+vp1,pp0+vp1))-vm);
    short8 pm1=(short8)(c0,q1.s0,q1.s1,q1.s2,q1.s3,q1.s4,q1.s5,q1.s6);
    short8 pp1=(short8)(q1.s1,q1.s2,q1.s3,q1.s4,q1.s5,q1.s6,q1.s7,right_h);
    q1=vload8(b+1,c_ptr)+(min(min(q1,vp2),min(pm1+vp1,pp1+vp1))-vm);
   }
   if(debug){vstore8(q0,b,dbg_ptr); vstore8(q1,b+1,dbg_ptr);}
   if(dir_half==0){vstore8(q0,b,&mid_buf[row_in_wg][0]); vstore8(q1,b+1,&mid_buf[row_in_wg][0]);}
   rmin=hmin_s8(min(q0,q1));
  }
  halo_L[slot][lid]=q0.s0; halo_R[slot][lid]=q1.s7; red[slot][lid]=rmin;
  barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);
  if(active&&dir_half==1){
   vstore8(vload8(b,&mid_buf[row_in_wg][0])+q0,b,s_ptr);
   vstore8(vload8(b+1,&mid_buf[row_in_wg][0])+q1,b+1,s_ptr);
  }
  if((pos+1<N)||debug){
   m=red_sub_s16(&red[slot][sg_base],8);
   short sent=m+p2mp1;
   left_h=(sl>0)?halo_R[slot][lid-1]:sent; right_h=(sl+1<8)?halo_L[slot][lid+1]:sent;
   if(debug&&active&&sl==0)debugMin[(size_t)dir_half*H*N+(size_t)line*N+mid]=(int)m;
   slot^=1;
  }
  c_ptr+=step_elems; s_ptr+=step_elems; if(debug)dbg_ptr+=step_elems;
 }
 for(int pos=mid+odd;pos<N;++pos){
  if(active){
   short8 vm=(short8)(m), vp2=(short8)((short)(m+p2s));
   short c0=q0.s7;
   short8 pm0=(short8)(left_h,q0.s0,q0.s1,q0.s2,q0.s3,q0.s4,q0.s5,q0.s6);
   short8 pp0=(short8)(q0.s1,q0.s2,q0.s3,q0.s4,q0.s5,q0.s6,q0.s7,q1.s0);
   q0=vload8(b,c_ptr)+(min(min(q0,vp2),min(pm0+vp1,pp0+vp1))-vm);
   short8 pm1=(short8)(c0,q1.s0,q1.s1,q1.s2,q1.s3,q1.s4,q1.s5,q1.s6);
   short8 pp1=(short8)(q1.s1,q1.s2,q1.s3,q1.s4,q1.s5,q1.s6,q1.s7,right_h);
   q1=vload8(b+1,c_ptr)+(min(min(q1,vp2),min(pm1+vp1,pp1+vp1))-vm);
   vstore8(vload8(b,s_ptr)+q0,b,s_ptr); vstore8(vload8(b+1,s_ptr)+q1,b+1,s_ptr);
   if(debug){vstore8(q0,b,dbg_ptr); vstore8(q1,b+1,dbg_ptr);}
   rmin=hmin_s8(min(q0,q1));
  }
  if((pos+1<N)||debug){
   halo_L[slot][lid]=q0.s0; halo_R[slot][lid]=q1.s7; red[slot][lid]=rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m=red_sub_s16(&red[slot][sg_base],8);
   short sent=m+p2mp1;
   left_h=(sl>0)?halo_R[slot][lid-1]:sent; right_h=(sl+1<8)?halo_L[slot][lid+1]:sent;
   if(debug&&active&&sl==0){int x=dir_half?(N-1-pos):pos;debugMin[(size_t)dir_half*H*N+(size_t)line*N+x]=(int)m;}
   slot^=1;
  }
  c_ptr+=step_elems; s_ptr+=step_elems; if(debug)dbg_ptr+=step_elems;
 }
}

__kernel void path_bidir_h32(__global const int* C,__global int* S,
 __global int* debugL,__global int* debugMin,int N,int H,int p1,int p2,int debug,int rows_h) {
 if(N<=0)return;
 int lid=(int)get_local_id(0), wg=(int)get_local_size(0);
 int sl=lid&7, dir_half=(lid>>3)&1, row_in_wg=lid>>4, sg_base=lid-sl;
 int line=(int)get_group_id(0)*(wg>>4)+row_in_wg;
 int active=(line<rows_h);
 __local int halo_L[2][64]; __local int halo_R[2][64]; __local int red[2][64];
 __local int mid_buf[4][128];
 int4 q0=(int4)(0), q1=(int4)(0), q2=(int4)(0), q3=(int4)(0);
 int m=0, left_h=0, right_h=0, rmin=0, p2mp1=p2-p1;
 int4 vp1=(int4)(p1);
 int slot=0, mid=N>>1, odd=N&1, b=sl*4;
 int safe_line=active?line:0;
 ptrdiff_t step_elems=dir_half?-128:128;
 int x_start=dir_half?(N-1):0;
 size_t base0=((size_t)safe_line*N+x_start)*128;
 __global const int* c_ptr=C+base0; __global int* s_ptr=S+base0;
 __global int* dbg_ptr=debug?(debugL+((size_t)dir_half*H*N*128)+base0):S;
 #define BIDIR_STEP_I32 \
  int4 vm=(int4)(m), vp2=(int4)(m+p2); \
  int c0=q0.s3, c1=q1.s3, c2=q2.s3; \
  q0=vload4(b,c_ptr)+(min(min(q0,vp2),min((int4)(left_h,q0.s0,q0.s1,q0.s2)+vp1,(int4)(q0.s1,q0.s2,q0.s3,q1.s0)+vp1))-vm); \
  q1=vload4(b+1,c_ptr)+(min(min(q1,vp2),min((int4)(c0,q1.s0,q1.s1,q1.s2)+vp1,(int4)(q1.s1,q1.s2,q1.s3,q2.s0)+vp1))-vm); \
  q2=vload4(b+2,c_ptr)+(min(min(q2,vp2),min((int4)(c1,q2.s0,q2.s1,q2.s2)+vp1,(int4)(q2.s1,q2.s2,q2.s3,q3.s0)+vp1))-vm); \
  q3=vload4(b+3,c_ptr)+(min(min(q3,vp2),min((int4)(c2,q3.s0,q3.s1,q3.s2)+vp1,(int4)(q3.s1,q3.s2,q3.s3,right_h)+vp1))-vm);

 for(int pos=0;pos<mid;++pos){
  if(active){
   if(pos==0){q0=vload4(b,c_ptr);q1=vload4(b+1,c_ptr);q2=vload4(b+2,c_ptr);q3=vload4(b+3,c_ptr);}
   else{BIDIR_STEP_I32}
   vstore4(q0,b,s_ptr);vstore4(q1,b+1,s_ptr);vstore4(q2,b+2,s_ptr);vstore4(q3,b+3,s_ptr);
   if(debug){vstore4(q0,b,dbg_ptr);vstore4(q1,b+1,dbg_ptr);vstore4(q2,b+2,dbg_ptr);vstore4(q3,b+3,dbg_ptr);}
   rmin=hmin_i4(min(min(q0,q1),min(q2,q3)));
  }
  halo_L[slot][lid]=q0.s0; halo_R[slot][lid]=q3.s3; red[slot][lid]=rmin;
  if(!odd&&pos+1==mid)barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);
  else barrier(CLK_LOCAL_MEM_FENCE);
  m=red_sub_i32(&red[slot][sg_base],8);
  int sent=m+p2mp1;
  left_h=(sl>0)?halo_R[slot][lid-1]:sent; right_h=(sl+1<8)?halo_L[slot][lid+1]:sent;
  if(debug&&active&&sl==0){int x=dir_half?(N-1-pos):pos;debugMin[(size_t)dir_half*H*N+(size_t)line*N+x]=m;}
  slot^=1; c_ptr+=step_elems; s_ptr+=step_elems; if(debug)dbg_ptr+=step_elems;
 }
 if(odd){
  int pos=mid;
  if(active){
   if(pos==0){q0=vload4(b,c_ptr);q1=vload4(b+1,c_ptr);q2=vload4(b+2,c_ptr);q3=vload4(b+3,c_ptr);}
   else{BIDIR_STEP_I32}
   if(debug){vstore4(q0,b,dbg_ptr);vstore4(q1,b+1,dbg_ptr);vstore4(q2,b+2,dbg_ptr);vstore4(q3,b+3,dbg_ptr);}
   if(dir_half==0){vstore4(q0,b,&mid_buf[row_in_wg][0]);vstore4(q1,b+1,&mid_buf[row_in_wg][0]);vstore4(q2,b+2,&mid_buf[row_in_wg][0]);vstore4(q3,b+3,&mid_buf[row_in_wg][0]);}
   rmin=hmin_i4(min(min(q0,q1),min(q2,q3)));
  }
  halo_L[slot][lid]=q0.s0; halo_R[slot][lid]=q3.s3; red[slot][lid]=rmin;
  barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);
  if(active&&dir_half==1){
   vstore4(vload4(b,&mid_buf[row_in_wg][0])+q0,b,s_ptr);
   vstore4(vload4(b+1,&mid_buf[row_in_wg][0])+q1,b+1,s_ptr);
   vstore4(vload4(b+2,&mid_buf[row_in_wg][0])+q2,b+2,s_ptr);
   vstore4(vload4(b+3,&mid_buf[row_in_wg][0])+q3,b+3,s_ptr);
  }
  if((pos+1<N)||debug){
   m=red_sub_i32(&red[slot][sg_base],8);
   int sent=m+p2mp1;
   left_h=(sl>0)?halo_R[slot][lid-1]:sent; right_h=(sl+1<8)?halo_L[slot][lid+1]:sent;
   if(debug&&active&&sl==0)debugMin[(size_t)dir_half*H*N+(size_t)line*N+mid]=m;
   slot^=1;
  }
  c_ptr+=step_elems; s_ptr+=step_elems; if(debug)dbg_ptr+=step_elems;
 }
 for(int pos=mid+odd;pos<N;++pos){
  if(active){
   BIDIR_STEP_I32
   vstore4(vload4(b,s_ptr)+q0,b,s_ptr);vstore4(vload4(b+1,s_ptr)+q1,b+1,s_ptr);vstore4(vload4(b+2,s_ptr)+q2,b+2,s_ptr);vstore4(vload4(b+3,s_ptr)+q3,b+3,s_ptr);
   if(debug){vstore4(q0,b,dbg_ptr);vstore4(q1,b+1,dbg_ptr);vstore4(q2,b+2,dbg_ptr);vstore4(q3,b+3,dbg_ptr);}
   rmin=hmin_i4(min(min(q0,q1),min(q2,q3)));
  }
  if((pos+1<N)||debug){
   halo_L[slot][lid]=q0.s0; halo_R[slot][lid]=q3.s3; red[slot][lid]=rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m=red_sub_i32(&red[slot][sg_base],8);
   int sent=m+p2mp1;
   left_h=(sl>0)?halo_R[slot][lid-1]:sent; right_h=(sl+1<8)?halo_L[slot][lid+1]:sent;
   if(debug&&active&&sl==0){int x=dir_half?(N-1-pos):pos;debugMin[(size_t)dir_half*H*N+(size_t)line*N+x]=m;}
   slot^=1;
  }
  c_ptr+=step_elems; s_ptr+=step_elems; if(debug)dbg_ptr+=step_elems;
 }
 #undef BIDIR_STEP_I32
}

// V2.2 Experiment B: Isolated [y][x][d] -> [x][y][d] Cost Transpose Kernels
__kernel void transpose_cost16(__global const short* src, __global short* dst, int N, int H, int D) {
 size_t gid = get_global_id(0);
 int sl = (int)(gid & 7);
 size_t pix = gid >> 3;
 if (pix >= (size_t)N * H) return;
 int y = (int)(pix / (size_t)N), x = (int)(pix - (size_t)y * N);
 __global const short* s = src + ((size_t)y * N + x) * D;
 __global short* d = dst + ((size_t)x * H + y) * D;
 if (D == 128) {
  short8 q0 = vload8(sl, s), q1 = vload8(sl + 8, s);
  vstore8(q0, sl, d); vstore8(q1, sl + 8, d);
 } else {
  for (int i = sl; i < D; i += 8) d[i] = s[i];
 }
}

__kernel void transpose_cost32(__global const int* src, __global int* dst, int N, int H, int D) {
 size_t gid = get_global_id(0);
 int sl = (int)(gid & 7);
 size_t pix = gid >> 3;
 if (pix >= (size_t)N * H) return;
 int y = (int)(pix / (size_t)N), x = (int)(pix - (size_t)y * N);
 __global const int* s = src + ((size_t)y * N + x) * D;
 __global int* d = dst + ((size_t)x * H + y) * D;
 if (D == 128) {
  int4 q0 = vload4(sl, s), q1 = vload4(sl + 8, s), q2 = vload4(sl + 16, s), q3 = vload4(sl + 24, s);
  vstore4(q0, sl, d); vstore4(q1, sl + 8, d); vstore4(q2, sl + 16, d); vstore4(q3, sl + 24, d);
 } else {
  for (int i = sl; i < D; i += 8) d[i] = s[i];
 }
}

// V2.2 Experiment B: Striped 128B-Coalesced SUB_WG=8 Kernels
// Lane sl in [0..7] owns [8*sl..8*sl+7] (vload8(sl)) and [64+8*sl..64+8*sl+7] (vload8(sl+8)),
// eliminating 16B stride holes across C, S, and rolling accesses.
// flags bit0 (1): dir==2 reads transposed C [x][y][128]
// flags bit1 (2): OpenCL software prefetch of next pixel C
// flags bit2 (4): Register lookahead of next pixel C across intra-WG barrier
__kernel void path_sub8_coal16(__global const short* C, __global short* S, __global short* rolling, __global int* rollingMin,
 __global short* debugL, __global int* debugMin, int N, int H, int dir, int start, int stop, int p1, int p2, int debug, int carry, int save_rolling, int lines, int use_rmin, int flags) {
 if (start >= stop) return;
 int lid = (int)get_local_id(0), wg = (int)get_local_size(0);
 int sl = lid & 7, sg_id = lid >> 3, sg_base = sg_id << 3;
 int v0 = (sg_id << 4) + sl, v1 = v0 + 8;
 int line = (int)get_group_id(0) * (wg >> 3) + sg_id;
 int active = (line < lines);
 int need_save_min = (save_rolling && use_rmin);
 __local short halo_L[2][256]; __local short halo_R[2][256]; __local short red[2][128];
 short8 q0 = (short8)(0), q1 = (short8)(0), nc0 = (short8)(0), nc1 = (short8)(0);
 short m = 0, left_h0 = 0, right_h0 = 0, left_h1 = 0, right_h1 = 0, rmin = 0;
 short vp1s = (short)p1, p2mp1 = (short)(p2 - p1), p2s = (short)p2;
 short8 vp1 = (short8)(vp1s);
 int slot = 0, pos = start;
 int c_trans = (dir == 2) && ((flags & 1) != 0);
 ptrdiff_t s_step = (dir == 2) ? ((ptrdiff_t)N * 128) : (dir == 1 ? -128 : 128);
 ptrdiff_t c_step = c_trans ? 128 : s_step;
 int safe_line = active ? line : 0;
 int x0_pos = dir == 2 ? safe_line : (dir == 1 ? N - 1 - pos : pos), y0_pos = dir == 2 ? pos : safe_line;
 size_t s_base0 = ((size_t)y0_pos * N + x0_pos) * 128;
 size_t c_base0 = c_trans ? (((size_t)safe_line * H + y0_pos) * 128) : s_base0;
 __global const short* c_ptr = C + c_base0;
 __global short* s_ptr = S + s_base0;
 __global short* dbg_ptr = debug ? (debugL + ((size_t)dir * H * N * 128) + s_base0) : S;
 int has_pred = (start != 0) || (dir == 2 && carry != 0);
 if (has_pred) {
  if (use_rmin && dir == 2 && carry != 0 && start == 0) {
   if (active) {
    __global const short* r_ptr = rolling + (size_t)line * 128;
    q0 = vload8(sl, r_ptr); q1 = vload8(sl + 8, r_ptr);
    m = (short)rollingMin[line];
    short sent = m + p2mp1;
    int d0 = sl << 3, d1 = 64 + d0;
    left_h0 = (sl > 0) ? r_ptr[d0 - 1] : sent; right_h0 = r_ptr[d0 + 8];
    left_h1 = r_ptr[d1 - 1]; right_h1 = (sl + 1 < 8) ? r_ptr[d1 + 8] : sent;
   }
  } else {
   if (active) {
    __global const short* r_ptr = rolling + (size_t)line * 128;
    q0 = vload8(sl, r_ptr); q1 = vload8(sl + 8, r_ptr);
    rmin = hmin_s8(min(q0, q1));
   }
   halo_L[0][v0] = q0.s0; halo_R[0][v0] = q0.s7;
   halo_L[0][v1] = q1.s0; halo_R[0][v1] = q1.s7;
   red[0][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_s16(&red[0][sg_base], 8);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo_R[0][v0 - 1] : sent; right_h0 = halo_L[0][v0 + 1];
   left_h1 = halo_R[0][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[0][v1 + 1] : sent;
   slot = 1;
  }
 } else {
  if (active) {
   q0 = vload8(sl, c_ptr); q1 = vload8(sl + 8, c_ptr);
   if (dir) { vstore8(vload8(sl, s_ptr) + q0, sl, s_ptr); vstore8(vload8(sl + 8, s_ptr) + q1, sl + 8, s_ptr); }
   else { vstore8(q0, sl, s_ptr); vstore8(q1, sl + 8, s_ptr); }
   if (debug) { vstore8(q0, sl, dbg_ptr); vstore8(q1, sl + 8, dbg_ptr); }
   rmin = hmin_s8(min(q0, q1));
   if ((flags & 2) && (pos + 1 < stop) && sl == 0) prefetch(c_ptr + c_step, 128);
  }
  if ((pos + 1 < stop) || debug || need_save_min) {
   halo_L[0][v0] = q0.s0; halo_R[0][v0] = q0.s7;
   halo_L[0][v1] = q1.s0; halo_R[0][v1] = q1.s7;
   red[0][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_s16(&red[0][sg_base], 8);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo_R[0][v0 - 1] : sent; right_h0 = halo_L[0][v0 + 1];
   left_h1 = halo_R[0][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[0][v1 + 1] : sent;
   if (debug && active && sl == 0) debugMin[(size_t)dir * H * N + (size_t)y0_pos * N + x0_pos] = (int)m;
   slot = 1;
  }
  ++pos; c_ptr += c_step; s_ptr += s_step; if (debug) dbg_ptr += s_step;
 }
 if ((flags & 4) && active && pos < stop) {
  nc0 = vload8(sl, c_ptr); nc1 = vload8(sl + 8, c_ptr);
 }
 for (; pos < stop; ++pos) {
  if (active) {
   short8 c0_in = (flags & 4) ? nc0 : vload8(sl, c_ptr);
   short8 c1_in = (flags & 4) ? nc1 : vload8(sl + 8, c_ptr);
   short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
   short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
   short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
   q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
   short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
   short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
   q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
   if (dir) { vstore8(vload8(sl, s_ptr) + q0, sl, s_ptr); vstore8(vload8(sl + 8, s_ptr) + q1, sl + 8, s_ptr); }
   else { vstore8(q0, sl, s_ptr); vstore8(q1, sl + 8, s_ptr); }
   if (debug) { vstore8(q0, sl, dbg_ptr); vstore8(q1, sl + 8, dbg_ptr); }
   rmin = hmin_s8(min(q0, q1));
   if ((flags & 4) && (pos + 1 < stop)) { nc0 = vload8(sl, c_ptr + c_step); nc1 = vload8(sl + 8, c_ptr + c_step); }
   if ((flags & 2) && (pos + 1 < stop) && sl == 0) prefetch(c_ptr + c_step, 128);
  }
  if ((pos + 1 < stop) || debug || need_save_min) {
   halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s7;
   halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s7;
   red[slot][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_s16(&red[slot][sg_base], 8);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; right_h0 = halo_L[slot][v0 + 1];
   left_h1 = halo_R[slot][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[slot][v1 + 1] : sent;
   if (debug && active && sl == 0) { int x = dir == 2 ? line : (dir == 1 ? N - 1 - pos : pos), y = dir == 2 ? pos : line; debugMin[(size_t)dir * H * N + (size_t)y * N + x] = (int)m; }
   slot ^= 1;
  }
  c_ptr += c_step; s_ptr += s_step; if (debug) dbg_ptr += s_step;
 }
 if (save_rolling && active) {
  __global short* r_ptr = rolling + (size_t)line * 128;
  vstore8(q0, sl, r_ptr); vstore8(q1, sl + 8, r_ptr);
  if (use_rmin && sl == 0) rollingMin[line] = (int)m;
 }
}

__kernel void path_sub8_coal32(__global const int* C, __global int* S, __global int* rolling, __global int* rollingMin,
 __global int* debugL, __global int* debugMin, int N, int H, int dir, int start, int stop, int p1, int p2, int debug, int carry, int save_rolling, int lines, int use_rmin, int flags) {
 if (start >= stop) return;
 int lid = (int)get_local_id(0), wg = (int)get_local_size(0);
 int sl = lid & 7, sg_id = lid >> 3, sg_base = sg_id << 3;
 int v0 = (sg_id << 5) + sl, v1 = v0 + 8, v2 = v0 + 16, v3 = v0 + 24;
 int line = (int)get_group_id(0) * (wg >> 3) + sg_id;
 int active = (line < lines);
 int need_save_min = (save_rolling && use_rmin);
 __local int halo_L[2][512]; __local int halo_R[2][512]; __local int red[2][128];
 int4 q0 = (int4)(0), q1 = (int4)(0), q2 = (int4)(0), q3 = (int4)(0);
 int m = 0, lh0 = 0, rh0 = 0, lh1 = 0, rh1 = 0, lh2 = 0, rh2 = 0, lh3 = 0, rh3 = 0, rmin = 0, p2mp1 = p2 - p1;
 int4 vp1 = (int4)(p1);
 int slot = 0, pos = start;
 int c_trans = (dir == 2) && ((flags & 1) != 0);
 ptrdiff_t s_step = (dir == 2) ? ((ptrdiff_t)N * 128) : (dir == 1 ? -128 : 128);
 ptrdiff_t c_step = c_trans ? 128 : s_step;
 int safe_line = active ? line : 0;
 int x0_pos = dir == 2 ? safe_line : (dir == 1 ? N - 1 - pos : pos), y0_pos = dir == 2 ? pos : safe_line;
 size_t s_base0 = ((size_t)y0_pos * N + x0_pos) * 128;
 size_t c_base0 = c_trans ? (((size_t)safe_line * H + y0_pos) * 128) : s_base0;
 __global const int* c_ptr = C + c_base0;
 __global int* s_ptr = S + s_base0;
 __global int* dbg_ptr = debug ? (debugL + ((size_t)dir * H * N * 128) + s_base0) : S;
 int has_pred = (start != 0) || (dir == 2 && carry != 0);
 if (has_pred) {
  if (use_rmin && dir == 2 && carry != 0 && start == 0) {
   if (active) {
    __global const int* r_ptr = rolling + (size_t)line * 128;
    q0 = vload4(sl, r_ptr); q1 = vload4(sl + 8, r_ptr); q2 = vload4(sl + 16, r_ptr); q3 = vload4(sl + 24, r_ptr);
    m = rollingMin[line];
    int sent = m + p2mp1;
    int d0 = sl << 2;
    lh0 = (sl > 0) ? r_ptr[d0 - 1] : sent; rh0 = r_ptr[d0 + 4];
    lh1 = r_ptr[32 + d0 - 1]; rh1 = r_ptr[32 + d0 + 4];
    lh2 = r_ptr[64 + d0 - 1]; rh2 = r_ptr[64 + d0 + 4];
    lh3 = r_ptr[96 + d0 - 1]; rh3 = (sl + 1 < 8) ? r_ptr[96 + d0 + 4] : sent;
   }
  } else {
   if (active) {
    __global const int* r_ptr = rolling + (size_t)line * 128;
    q0 = vload4(sl, r_ptr); q1 = vload4(sl + 8, r_ptr); q2 = vload4(sl + 16, r_ptr); q3 = vload4(sl + 24, r_ptr);
    rmin = hmin_i4(min(min(q0, q1), min(q2, q3)));
   }
   halo_L[0][v0] = q0.s0; halo_R[0][v0] = q0.s3; halo_L[0][v1] = q1.s0; halo_R[0][v1] = q1.s3;
   halo_L[0][v2] = q2.s0; halo_R[0][v2] = q2.s3; halo_L[0][v3] = q3.s0; halo_R[0][v3] = q3.s3;
   red[0][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_i32(&red[0][sg_base], 8);
   int sent = m + p2mp1;
   lh0 = (sl > 0) ? halo_R[0][v0 - 1] : sent; rh0 = halo_L[0][v0 + 1];
   lh1 = halo_R[0][v1 - 1]; rh1 = halo_L[0][v1 + 1];
   lh2 = halo_R[0][v2 - 1]; rh2 = halo_L[0][v2 + 1];
   lh3 = halo_R[0][v3 - 1]; rh3 = (sl + 1 < 8) ? halo_L[0][v3 + 1] : sent;
   slot = 1;
  }
 } else {
  if (active) {
   q0 = vload4(sl, c_ptr); q1 = vload4(sl + 8, c_ptr); q2 = vload4(sl + 16, c_ptr); q3 = vload4(sl + 24, c_ptr);
   if (dir) { vstore4(vload4(sl, s_ptr) + q0, sl, s_ptr); vstore4(vload4(sl + 8, s_ptr) + q1, sl + 8, s_ptr); vstore4(vload4(sl + 16, s_ptr) + q2, sl + 16, s_ptr); vstore4(vload4(sl + 24, s_ptr) + q3, sl + 24, s_ptr); }
   else { vstore4(q0, sl, s_ptr); vstore4(q1, sl + 8, s_ptr); vstore4(q2, sl + 16, s_ptr); vstore4(q3, sl + 24, s_ptr); }
   if (debug) { vstore4(q0, sl, dbg_ptr); vstore4(q1, sl + 8, dbg_ptr); vstore4(q2, sl + 16, dbg_ptr); vstore4(q3, sl + 24, dbg_ptr); }
   rmin = hmin_i4(min(min(q0, q1), min(q2, q3)));
   if ((flags & 2) && (pos + 1 < stop) && sl == 0) prefetch(c_ptr + c_step, 128);
  }
  if ((pos + 1 < stop) || debug || need_save_min) {
   halo_L[0][v0] = q0.s0; halo_R[0][v0] = q0.s3; halo_L[0][v1] = q1.s0; halo_R[0][v1] = q1.s3;
   halo_L[0][v2] = q2.s0; halo_R[0][v2] = q2.s3; halo_L[0][v3] = q3.s0; halo_R[0][v3] = q3.s3;
   red[0][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_i32(&red[0][sg_base], 8);
   int sent = m + p2mp1;
   lh0 = (sl > 0) ? halo_R[0][v0 - 1] : sent; rh0 = halo_L[0][v0 + 1];
   lh1 = halo_R[0][v1 - 1]; rh1 = halo_L[0][v1 + 1];
   lh2 = halo_R[0][v2 - 1]; rh2 = halo_L[0][v2 + 1];
   lh3 = halo_R[0][v3 - 1]; rh3 = (sl + 1 < 8) ? halo_L[0][v3 + 1] : sent;
   if (debug && active && sl == 0) debugMin[(size_t)dir * H * N + (size_t)y0_pos * N + x0_pos] = m;
   slot = 1;
  }
  ++pos; c_ptr += c_step; s_ptr += s_step; if (debug) dbg_ptr += s_step;
 }
 for (; pos < stop; ++pos) {
  if (active) {
   int4 vm = (int4)(m), vp2 = (int4)(m + p2);
   q0 = vload4(sl, c_ptr) + (min(min(q0, vp2), min((int4)(lh0, q0.s0, q0.s1, q0.s2) + vp1, (int4)(q0.s1, q0.s2, q0.s3, rh0) + vp1)) - vm);
   q1 = vload4(sl + 8, c_ptr) + (min(min(q1, vp2), min((int4)(lh1, q1.s0, q1.s1, q1.s2) + vp1, (int4)(q1.s1, q1.s2, q1.s3, rh1) + vp1)) - vm);
   q2 = vload4(sl + 16, c_ptr) + (min(min(q2, vp2), min((int4)(lh2, q2.s0, q2.s1, q2.s2) + vp1, (int4)(q2.s1, q2.s2, q2.s3, rh2) + vp1)) - vm);
   q3 = vload4(sl + 24, c_ptr) + (min(min(q3, vp2), min((int4)(lh3, q3.s0, q3.s1, q3.s2) + vp1, (int4)(q3.s1, q3.s2, q3.s3, rh3) + vp1)) - vm);
   if (dir) { vstore4(vload4(sl, s_ptr) + q0, sl, s_ptr); vstore4(vload4(sl + 8, s_ptr) + q1, sl + 8, s_ptr); vstore4(vload4(sl + 16, s_ptr) + q2, sl + 16, s_ptr); vstore4(vload4(sl + 24, s_ptr) + q3, sl + 24, s_ptr); }
   else { vstore4(q0, sl, s_ptr); vstore4(q1, sl + 8, s_ptr); vstore4(q2, sl + 16, s_ptr); vstore4(q3, sl + 24, s_ptr); }
   if (debug) { vstore4(q0, sl, dbg_ptr); vstore4(q1, sl + 8, dbg_ptr); vstore4(q2, sl + 16, dbg_ptr); vstore4(q3, sl + 24, dbg_ptr); }
   rmin = hmin_i4(min(min(q0, q1), min(q2, q3)));
   if ((flags & 2) && (pos + 1 < stop) && sl == 0) prefetch(c_ptr + c_step, 128);
  }
  if ((pos + 1 < stop) || debug || need_save_min) {
   halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s3; halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s3;
   halo_L[slot][v2] = q2.s0; halo_R[slot][v2] = q2.s3; halo_L[slot][v3] = q3.s0; halo_R[slot][v3] = q3.s3;
   red[slot][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_i32(&red[slot][sg_base], 8);
   int sent = m + p2mp1;
   lh0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; rh0 = halo_L[slot][v0 + 1];
   lh1 = halo_R[slot][v1 - 1]; rh1 = halo_L[slot][v1 + 1];
   lh2 = halo_R[slot][v2 - 1]; rh2 = halo_L[slot][v2 + 1];
   lh3 = halo_R[slot][v3 - 1]; rh3 = (sl + 1 < 8) ? halo_L[slot][v3 + 1] : sent;
   if (debug && active && sl == 0) { int x = dir == 2 ? line : (dir == 1 ? N - 1 - pos : pos), y = dir == 2 ? pos : line; debugMin[(size_t)dir * H * N + (size_t)y * N + x] = m; }
   slot ^= 1;
  }
  c_ptr += c_step; s_ptr += s_step; if (debug) dbg_ptr += s_step;
 }
 if (save_rolling && active) {
  __global int* r_ptr = rolling + (size_t)line * 128;
  vstore4(q0, sl, r_ptr); vstore4(q1, sl + 8, r_ptr); vstore4(q2, sl + 16, r_ptr); vstore4(q3, sl + 24, r_ptr);
  if (use_rmin && sl == 0) rollingMin[line] = m;
 }
}

__kernel void path_bidir_coal_h16(__global const short* C, __global short* S,
 __global short* debugL, __global int* debugMin, int N, int H, int p1, int p2, int debug, int rows_h, int flags) {
 if (N <= 0) return;
 int lid = (int)get_local_id(0), wg = (int)get_local_size(0);
 int sl = lid & 7, sg_id = lid >> 3, dir_half = sg_id & 1, row_in_wg = lid >> 4, sg_base = sg_id << 3;
 int v0 = (sg_id << 4) + sl, v1 = v0 + 8;
 int line = (int)get_group_id(0) * (wg >> 4) + row_in_wg;
 int active = (line < rows_h);
 __local short halo_L[2][128]; __local short halo_R[2][128]; __local short red[2][64];
 __local short mid_buf[4][128];
 short8 q0 = (short8)(0), q1 = (short8)(0), nc0 = (short8)(0), nc1 = (short8)(0);
 short m = 0, left_h0 = 0, right_h0 = 0, left_h1 = 0, right_h1 = 0, rmin = 0;
 short vp1s = (short)p1, p2mp1 = (short)(p2 - p1), p2s = (short)p2;
 short8 vp1 = (short8)(vp1s);
 int slot = 0, mid = N >> 1, odd = N & 1;
 int safe_line = active ? line : 0;
 ptrdiff_t step_elems = dir_half ? -128 : 128;
 int x_start = dir_half ? (N - 1) : 0;
 size_t base0 = ((size_t)safe_line * N + x_start) * 128;
 __global const short* c_ptr = C + base0; __global short* s_ptr = S + base0;
 __global short* dbg_ptr = debug ? (debugL + ((size_t)dir_half * H * N * 128) + base0) : S;
 if ((flags & 4) && active) { nc0 = vload8(sl, c_ptr); nc1 = vload8(sl + 8, c_ptr); }

 for (int pos = 0; pos < mid; ++pos) {
  if (active) {
   short8 c0_in = (flags & 4) ? nc0 : vload8(sl, c_ptr);
   short8 c1_in = (flags & 4) ? nc1 : vload8(sl + 8, c_ptr);
   if (pos == 0) { q0 = c0_in; q1 = c1_in; }
   else {
    short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
    short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
    short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
    q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
    short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
    short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
    q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
   }
   vstore8(q0, sl, s_ptr); vstore8(q1, sl + 8, s_ptr);
   if (debug) { vstore8(q0, sl, dbg_ptr); vstore8(q1, sl + 8, dbg_ptr); }
   rmin = hmin_s8(min(q0, q1));
   if ((flags & 4) && (pos + 1 < N)) { nc0 = vload8(sl, c_ptr + step_elems); nc1 = vload8(sl + 8, c_ptr + step_elems); }
   if ((flags & 2) && (pos + 1 < N) && sl == 0) prefetch(c_ptr + step_elems, 128);
  }
  halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s7;
  halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s7;
  red[slot][lid] = rmin;
  if (!odd && pos + 1 == mid) barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  else barrier(CLK_LOCAL_MEM_FENCE);
  m = red_sub_s16(&red[slot][sg_base], 8);
  short sent = m + p2mp1;
  left_h0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; right_h0 = halo_L[slot][v0 + 1];
  left_h1 = halo_R[slot][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[slot][v1 + 1] : sent;
  if (debug && active && sl == 0) { int x = dir_half ? (N - 1 - pos) : pos; debugMin[(size_t)dir_half * H * N + (size_t)line * N + x] = (int)m; }
  slot ^= 1; c_ptr += step_elems; s_ptr += step_elems; if (debug) dbg_ptr += step_elems;
 }
 if (odd) {
  int pos = mid;
  if (active) {
   short8 c0_in = (flags & 4) ? nc0 : vload8(sl, c_ptr);
   short8 c1_in = (flags & 4) ? nc1 : vload8(sl + 8, c_ptr);
   if (pos == 0) { q0 = c0_in; q1 = c1_in; }
   else {
    short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
    short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
    short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
    q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
    short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
    short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
    q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
   }
   if (debug) { vstore8(q0, sl, dbg_ptr); vstore8(q1, sl + 8, dbg_ptr); }
   if (dir_half == 0) { vstore8(q0, sl, &mid_buf[row_in_wg][0]); vstore8(q1, sl + 8, &mid_buf[row_in_wg][0]); }
   rmin = hmin_s8(min(q0, q1));
   if ((flags & 4) && (pos + 1 < N)) { nc0 = vload8(sl, c_ptr + step_elems); nc1 = vload8(sl + 8, c_ptr + step_elems); }
   if ((flags & 2) && (pos + 1 < N) && sl == 0) prefetch(c_ptr + step_elems, 128);
  }
  halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s7;
  halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s7;
  red[slot][lid] = rmin;
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  if (active && dir_half == 1) {
   vstore8(vload8(sl, &mid_buf[row_in_wg][0]) + q0, sl, s_ptr);
   vstore8(vload8(sl + 8, &mid_buf[row_in_wg][0]) + q1, sl + 8, s_ptr);
  }
  if ((pos + 1 < N) || debug) {
   m = red_sub_s16(&red[slot][sg_base], 8);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; right_h0 = halo_L[slot][v0 + 1];
   left_h1 = halo_R[slot][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[slot][v1 + 1] : sent;
   if (debug && active && sl == 0) debugMin[(size_t)dir_half * H * N + (size_t)line * N + mid] = (int)m;
   slot ^= 1;
  }
  c_ptr += step_elems; s_ptr += step_elems; if (debug) dbg_ptr += step_elems;
 }
 for (int pos = mid + odd; pos < N; ++pos) {
  if (active) {
   short8 c0_in = (flags & 4) ? nc0 : vload8(sl, c_ptr);
   short8 c1_in = (flags & 4) ? nc1 : vload8(sl + 8, c_ptr);
   short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
   short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
   short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
   q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
   short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
   short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
   q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
   vstore8(vload8(sl, s_ptr) + q0, sl, s_ptr); vstore8(vload8(sl + 8, s_ptr) + q1, sl + 8, s_ptr);
   if (debug) { vstore8(q0, sl, dbg_ptr); vstore8(q1, sl + 8, dbg_ptr); }
   rmin = hmin_s8(min(q0, q1));
   if ((flags & 4) && (pos + 1 < N)) { nc0 = vload8(sl, c_ptr + step_elems); nc1 = vload8(sl + 8, c_ptr + step_elems); }
   if ((flags & 2) && (pos + 1 < N) && sl == 0) prefetch(c_ptr + step_elems, 128);
  }
  if ((pos + 1 < N) || debug) {
   halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s7;
   halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s7;
   red[slot][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_s16(&red[slot][sg_base], 8);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; right_h0 = halo_L[slot][v0 + 1];
   left_h1 = halo_R[slot][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[slot][v1 + 1] : sent;
   if (debug && active && sl == 0) { int x = dir_half ? (N - 1 - pos) : pos; debugMin[(size_t)dir_half * H * N + (size_t)line * N + x] = (int)m; }
   slot ^= 1;
  }
  c_ptr += step_elems; s_ptr += step_elems; if (debug) dbg_ptr += step_elems;
 }
}

// V2.7 Candidate 1 (H3): Aligned short8 C/S vector loads/stores, Phase 2 S preload,
// hoisted pos==0, and clean prefetch path. Preserves OpenCL C 1.2 portable semantics,
// all barriers (including inactive lanes), recurrence, sentinels, and bit-exactness.
__kernel void path_bidir_coal_h16_h3(__global const short* C, __global short* S,
 __global short* debugL, __global int* debugMin, int N, int H, int p1, int p2, int debug, int rows_h, int flags) {
 if (N <= 0) return;
 int lid = (int)get_local_id(0), wg = (int)get_local_size(0);
 int sl = lid & 7, sg_id = lid >> 3, dir_half = sg_id & 1, row_in_wg = lid >> 4, sg_base = sg_id << 3;
 int v0 = (sg_id << 4) + sl, v1 = v0 + 8;
 int line = (int)get_group_id(0) * (wg >> 4) + row_in_wg;
 int active = (line < rows_h);
 __local short halo_L[2][128]; __local short halo_R[2][128]; __local short red[2][64];
 __local short8 mid_buf[4][16];
 short8 q0 = (short8)(0), q1 = (short8)(0), nc0 = (short8)(0), nc1 = (short8)(0);
 short m = 0, left_h0 = 0, right_h0 = 0, left_h1 = 0, right_h1 = 0, rmin = 0;
 short vp1s = (short)p1, p2mp1 = (short)(p2 - p1), p2s = (short)p2;
 short8 vp1 = (short8)(vp1s);
 int slot = 0, mid = N >> 1, odd = N & 1;
 int safe_line = active ? line : 0;
 ptrdiff_t step8 = dir_half ? -16 : 16;
 int x_start = dir_half ? (N - 1) : 0;
 size_t base8 = ((size_t)safe_line * N + x_start) * 16;
 __global const short8* c8 = ((__global const short8*)C) + base8;
 __global short8* s8 = ((__global short8*)S) + base8;
 __global short8* dbg8 = debug ? (((__global short8*)debugL) + ((size_t)dir_half * H * N * 16) + base8) : s8;
 int use_pf = (flags & 4);
 if (use_pf && active) { nc0 = c8[sl]; nc1 = c8[sl + 8]; }

 if (mid > 0) {
  // Hoisted pos == 0
  if (active) {
   q0 = use_pf ? nc0 : c8[sl];
   q1 = use_pf ? nc1 : c8[sl + 8];
   s8[sl] = q0; s8[sl + 8] = q1;
   if (debug) { dbg8[sl] = q0; dbg8[sl + 8] = q1; }
   rmin = hmin_s8(min(q0, q1));
   if (use_pf && (1 < N)) { nc0 = c8[step8 + sl]; nc1 = c8[step8 + sl + 8]; }
   if ((flags & 2) && (1 < N) && sl == 0) prefetch((__global const short*)(c8 + step8), 128);
  }
  halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s7;
  halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s7;
  red[slot][lid] = rmin;
  if (!odd && 1 == mid) barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  else barrier(CLK_LOCAL_MEM_FENCE);
  m = red_sub_s16(&red[slot][sg_base], 8);
  short sent = m + p2mp1;
  left_h0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; right_h0 = halo_L[slot][v0 + 1];
  left_h1 = halo_R[slot][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[slot][v1 + 1] : sent;
  if (debug && active && sl == 0) { int x = dir_half ? (N - 1) : 0; debugMin[(size_t)dir_half * H * N + (size_t)line * N + x] = (int)m; }
  slot ^= 1; c8 += step8; s8 += step8; if (debug) dbg8 += step8;

  for (int pos = 1; pos < mid; ++pos) {
   if (active) {
    short8 c0_in = use_pf ? nc0 : c8[sl];
    short8 c1_in = use_pf ? nc1 : c8[sl + 8];
    short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
    short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
    short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
    q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
    short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
    short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
    q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
    s8[sl] = q0; s8[sl + 8] = q1;
    if (debug) { dbg8[sl] = q0; dbg8[sl + 8] = q1; }
    rmin = hmin_s8(min(q0, q1));
    if (use_pf && (pos + 1 < N)) { nc0 = c8[step8 + sl]; nc1 = c8[step8 + sl + 8]; }
    if ((flags & 2) && (pos + 1 < N) && sl == 0) prefetch((__global const short*)(c8 + step8), 128);
   }
   halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s7;
   halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s7;
   red[slot][lid] = rmin;
   if (!odd && pos + 1 == mid) barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
   else barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_s16(&red[slot][sg_base], 8);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; right_h0 = halo_L[slot][v0 + 1];
   left_h1 = halo_R[slot][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[slot][v1 + 1] : sent;
   if (debug && active && sl == 0) { int x = dir_half ? (N - 1 - pos) : pos; debugMin[(size_t)dir_half * H * N + (size_t)line * N + x] = (int)m; }
   slot ^= 1; c8 += step8; s8 += step8; if (debug) dbg8 += step8;
  }
 }
 if (odd) {
  int pos = mid;
  if (active) {
   short8 c0_in = use_pf ? nc0 : c8[sl];
   short8 c1_in = use_pf ? nc1 : c8[sl + 8];
   if (pos == 0) { q0 = c0_in; q1 = c1_in; }
   else {
    short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
    short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
    short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
    q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
    short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
    short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
    q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
   }
   if (debug) { dbg8[sl] = q0; dbg8[sl + 8] = q1; }
   if (dir_half == 0) { mid_buf[row_in_wg][sl] = q0; mid_buf[row_in_wg][sl + 8] = q1; }
   rmin = hmin_s8(min(q0, q1));
   if (use_pf && (pos + 1 < N)) { nc0 = c8[step8 + sl]; nc1 = c8[step8 + sl + 8]; }
   if ((flags & 2) && (pos + 1 < N) && sl == 0) prefetch((__global const short*)(c8 + step8), 128);
  }
  halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s7;
  halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s7;
  red[slot][lid] = rmin;
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  if (active && dir_half == 1) {
   s8[sl] = mid_buf[row_in_wg][sl] + q0;
   s8[sl + 8] = mid_buf[row_in_wg][sl + 8] + q1;
  }
  if ((pos + 1 < N) || debug) {
   m = red_sub_s16(&red[slot][sg_base], 8);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; right_h0 = halo_L[slot][v0 + 1];
   left_h1 = halo_R[slot][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[slot][v1 + 1] : sent;
   if (debug && active && sl == 0) debugMin[(size_t)dir_half * H * N + (size_t)line * N + mid] = (int)m;
   slot ^= 1;
  }
  c8 += step8; s8 += step8; if (debug) dbg8 += step8;
 }
 for (int pos = mid + odd; pos < N; ++pos) {
  if (active) {
   short8 s0_in = s8[sl];
   short8 s1_in = s8[sl + 8];
   short8 c0_in = use_pf ? nc0 : c8[sl];
   short8 c1_in = use_pf ? nc1 : c8[sl + 8];
   short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
   short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
   short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
   q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
   short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
   short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
   q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
   s8[sl] = s0_in + q0; s8[sl + 8] = s1_in + q1;
   if (debug) { dbg8[sl] = q0; dbg8[sl + 8] = q1; }
   rmin = hmin_s8(min(q0, q1));
   if (use_pf && (pos + 1 < N)) { nc0 = c8[step8 + sl]; nc1 = c8[step8 + sl + 8]; }
   if ((flags & 2) && (pos + 1 < N) && sl == 0) prefetch((__global const short*)(c8 + step8), 128);
  }
  if ((pos + 1 < N) || debug) {
   halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s7;
   halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s7;
   red[slot][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_s16(&red[slot][sg_base], 8);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; right_h0 = halo_L[slot][v0 + 1];
   left_h1 = halo_R[slot][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[slot][v1 + 1] : sent;
   if (debug && active && sl == 0) { int x = dir_half ? (N - 1 - pos) : pos; debugMin[(size_t)dir_half * H * N + (size_t)line * N + x] = (int)m; }
   slot ^= 1;
  }
  c8 += step8; s8 += step8; if (debug) dbg8 += step8;
 }
}

// V2.7 Candidate 2 (H3+H1H2): Aligned short8 C/S (H3) + aligned short8 local red_v (H1)
// + packed short2 halo and shortened live ranges without nc0/nc1 across barrier (H2).
__kernel void path_bidir_coal_h16_h12(__global const short* C, __global short* S,
 __global short* debugL, __global int* debugMin, int N, int H, int p1, int p2, int debug, int rows_h, int flags) {
 (void)flags;
 if (N <= 0) return;
 int lid = (int)get_local_id(0), wg = (int)get_local_size(0);
 int sl = lid & 7, sg_id = lid >> 3, dir_half = sg_id & 1, row_in_wg = lid >> 4;
 int v0 = (sg_id << 4) + sl, v1 = v0 + 8;
 int line = (int)get_group_id(0) * (wg >> 4) + row_in_wg;
 int active = (line < rows_h);
 __local short2 halo[2][128];
 __local short8 red_v[2][8];
 __local short8 mid_buf[4][16];
 short8 q0 = (short8)(0), q1 = (short8)(0);
 short m = 0, left_h0 = 0, right_h0 = 0, left_h1 = 0, right_h1 = 0, rmin = 0;
 short vp1s = (short)p1, p2mp1 = (short)(p2 - p1), p2s = (short)p2;
 short8 vp1 = (short8)(vp1s);
 int slot = 0, mid = N >> 1, odd = N & 1;
 int safe_line = active ? line : 0;
 ptrdiff_t step8 = dir_half ? -16 : 16;
 int x_start = dir_half ? (N - 1) : 0;
 size_t base8 = ((size_t)safe_line * N + x_start) * 16;
 __global const short8* c8 = ((__global const short8*)C) + base8;
 __global short8* s8 = ((__global short8*)S) + base8;
 __global short8* dbg8 = debug ? (((__global short8*)debugL) + ((size_t)dir_half * H * N * 16) + base8) : s8;

 if (mid > 0) {
  if (active) {
   q0 = c8[sl]; q1 = c8[sl + 8];
   s8[sl] = q0; s8[sl + 8] = q1;
   if (debug) { dbg8[sl] = q0; dbg8[sl + 8] = q1; }
   rmin = hmin_s8(min(q0, q1));
  }
  halo[slot][v0] = (short2)(q0.s0, q0.s7);
  halo[slot][v1] = (short2)(q1.s0, q1.s7);
  ((__local short*)&red_v[slot][0])[lid] = rmin;
  if (!odd && 1 == mid) barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  else barrier(CLK_LOCAL_MEM_FENCE);
  m = hmin_s8(red_v[slot][sg_id]);
  short sent = m + p2mp1;
  left_h0 = (sl > 0) ? halo[slot][v0 - 1].y : sent;
  right_h0 = halo[slot][v0 + 1].x;
  left_h1 = halo[slot][v1 - 1].y;
  right_h1 = (sl + 1 < 8) ? halo[slot][v1 + 1].x : sent;
  if (debug && active && sl == 0) { int x = dir_half ? (N - 1) : 0; debugMin[(size_t)dir_half * H * N + (size_t)line * N + x] = (int)m; }
  slot ^= 1; c8 += step8; s8 += step8; if (debug) dbg8 += step8;

  for (int pos = 1; pos < mid; ++pos) {
   if (active) {
    short8 c0_in = c8[sl];
    short8 c1_in = c8[sl + 8];
    short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
    short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
    short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
    q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
    short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
    short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
    q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
    s8[sl] = q0; s8[sl + 8] = q1;
    if (debug) { dbg8[sl] = q0; dbg8[sl + 8] = q1; }
    rmin = hmin_s8(min(q0, q1));
   }
   halo[slot][v0] = (short2)(q0.s0, q0.s7);
   halo[slot][v1] = (short2)(q1.s0, q1.s7);
   ((__local short*)&red_v[slot][0])[lid] = rmin;
   if (!odd && pos + 1 == mid) barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
   else barrier(CLK_LOCAL_MEM_FENCE);
   m = hmin_s8(red_v[slot][sg_id]);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo[slot][v0 - 1].y : sent;
   right_h0 = halo[slot][v0 + 1].x;
   left_h1 = halo[slot][v1 - 1].y;
   right_h1 = (sl + 1 < 8) ? halo[slot][v1 + 1].x : sent;
   if (debug && active && sl == 0) { int x = dir_half ? (N - 1 - pos) : pos; debugMin[(size_t)dir_half * H * N + (size_t)line * N + x] = (int)m; }
   slot ^= 1; c8 += step8; s8 += step8; if (debug) dbg8 += step8;
  }
 }
 if (odd) {
  int pos = mid;
  if (active) {
   short8 c0_in = c8[sl];
   short8 c1_in = c8[sl + 8];
   if (pos == 0) { q0 = c0_in; q1 = c1_in; }
   else {
    short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
    short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
    short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
    q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
    short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
    short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
    q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
   }
   if (debug) { dbg8[sl] = q0; dbg8[sl + 8] = q1; }
   if (dir_half == 0) { mid_buf[row_in_wg][sl] = q0; mid_buf[row_in_wg][sl + 8] = q1; }
   rmin = hmin_s8(min(q0, q1));
  }
  halo[slot][v0] = (short2)(q0.s0, q0.s7);
  halo[slot][v1] = (short2)(q1.s0, q1.s7);
  ((__local short*)&red_v[slot][0])[lid] = rmin;
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  if (active && dir_half == 1) {
   s8[sl] = mid_buf[row_in_wg][sl] + q0;
   s8[sl + 8] = mid_buf[row_in_wg][sl + 8] + q1;
  }
  if ((pos + 1 < N) || debug) {
   m = hmin_s8(red_v[slot][sg_id]);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo[slot][v0 - 1].y : sent;
   right_h0 = halo[slot][v0 + 1].x;
   left_h1 = halo[slot][v1 - 1].y;
   right_h1 = (sl + 1 < 8) ? halo[slot][v1 + 1].x : sent;
   if (debug && active && sl == 0) debugMin[(size_t)dir_half * H * N + (size_t)line * N + mid] = (int)m;
   slot ^= 1;
  }
  c8 += step8; s8 += step8; if (debug) dbg8 += step8;
 }
 for (int pos = mid + odd; pos < N; ++pos) {
  if (active) {
   short8 s0_in = s8[sl];
   short8 s1_in = s8[sl + 8];
   short8 c0_in = c8[sl];
   short8 c1_in = c8[sl + 8];
   short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
   short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
   short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
   q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
   short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
   short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
   q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
   s8[sl] = s0_in + q0; s8[sl + 8] = s1_in + q1;
   if (debug) { dbg8[sl] = q0; dbg8[sl + 8] = q1; }
   rmin = hmin_s8(min(q0, q1));
  }
  if ((pos + 1 < N) || debug) {
   halo[slot][v0] = (short2)(q0.s0, q0.s7);
   halo[slot][v1] = (short2)(q1.s0, q1.s7);
   ((__local short*)&red_v[slot][0])[lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = hmin_s8(red_v[slot][sg_id]);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo[slot][v0 - 1].y : sent;
   right_h0 = halo[slot][v0 + 1].x;
   left_h1 = halo[slot][v1 - 1].y;
   right_h1 = (sl + 1 < 8) ? halo[slot][v1 + 1].x : sent;
   if (debug && active && sl == 0) { int x = dir_half ? (N - 1 - pos) : pos; debugMin[(size_t)dir_half * H * N + (size_t)line * N + x] = (int)m; }
   slot ^= 1;
  }
  c8 += step8; s8 += step8; if (debug) dbg8 += step8;
 }
}

// V2.8 H5 prototype (default-off): Merged left+right bidirectional horizontal SGM at WG=32
// (2 rows/WG, 32 full-warp WGs/tile = 16 left + 16 right, zero cross-WG sync, handles N_L=689 & N_R=688).
__kernel void path_bidir_coal_h16_h12_dual(
 __global const short* C_L, __global short* S_L, __global short* debugL_L, __global int* debugMin_L, int N_L,
 __global const short* C_R, __global short* S_R, __global short* debugL_R, __global int* debugMin_R, int N_R,
 int H, int p1, int p2, int debug, int rows_h, int left_groups) {
 int lid = (int)get_local_id(0), wg = (int)get_local_size(0);
 int sl = lid & 7, sg_id = lid >> 3, dir_half = sg_id & 1, row_in_wg = lid >> 4;
 int v0 = (sg_id << 4) + sl, v1 = v0 + 8;
 int gid = (int)get_group_id(0);
 int is_right = (gid >= left_groups);
 int local_gid = is_right ? (gid - left_groups) : gid;
 int line = local_gid * (wg >> 4) + row_in_wg;
 int active = (line < rows_h);
 int N = is_right ? N_R : N_L;
 if (N <= 0) return;
 __global const short* C = is_right ? C_R : C_L;
 __global short* S = is_right ? S_R : S_L;
 __global short* debugL = is_right ? debugL_R : debugL_L;
 __global int* debugMin = is_right ? debugMin_R : debugMin_L;
 __local short2 halo[2][128];
 __local short8 red_v[2][8];
 __local short8 mid_buf[4][16];
 short8 q0 = (short8)(0), q1 = (short8)(0);
 short m = 0, left_h0 = 0, right_h0 = 0, left_h1 = 0, right_h1 = 0, rmin = 0;
 short vp1s = (short)p1, p2mp1 = (short)(p2 - p1), p2s = (short)p2;
 short8 vp1 = (short8)(vp1s);
 int slot = 0, mid = N >> 1, odd = N & 1;
 int safe_line = active ? line : 0;
 ptrdiff_t step8 = dir_half ? -16 : 16;
 int x_start = dir_half ? (N - 1) : 0;
 size_t base8 = ((size_t)safe_line * N + x_start) * 16;
 __global const short8* c8 = ((__global const short8*)C) + base8;
 __global short8* s8 = ((__global short8*)S) + base8;
 __global short8* dbg8 = debug ? (((__global short8*)debugL) + ((size_t)dir_half * H * N * 16) + base8) : s8;

 if (mid > 0) {
  if (active) {
   q0 = c8[sl]; q1 = c8[sl + 8];
   s8[sl] = q0; s8[sl + 8] = q1;
   if (debug) { dbg8[sl] = q0; dbg8[sl + 8] = q1; }
   rmin = hmin_s8(min(q0, q1));
  }
  halo[slot][v0] = (short2)(q0.s0, q0.s7);
  halo[slot][v1] = (short2)(q1.s0, q1.s7);
  ((__local short*)&red_v[slot][0])[lid] = rmin;
  if (!odd && 1 == mid) barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  else barrier(CLK_LOCAL_MEM_FENCE);
  m = hmin_s8(red_v[slot][sg_id]);
  short sent = m + p2mp1;
  left_h0 = (sl > 0) ? halo[slot][v0 - 1].y : sent;
  right_h0 = halo[slot][v0 + 1].x;
  left_h1 = halo[slot][v1 - 1].y;
  right_h1 = (sl + 1 < 8) ? halo[slot][v1 + 1].x : sent;
  if (debug && active && sl == 0) { int x = dir_half ? (N - 1) : 0; debugMin[(size_t)dir_half * H * N + (size_t)line * N + x] = (int)m; }
  slot ^= 1; c8 += step8; s8 += step8; if (debug) dbg8 += step8;

  for (int pos = 1; pos < mid; ++pos) {
   if (active) {
    short8 c0_in = c8[sl];
    short8 c1_in = c8[sl + 8];
    short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
    short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
    short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
    q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
    short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
    short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
    q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
    s8[sl] = q0; s8[sl + 8] = q1;
    if (debug) { dbg8[sl] = q0; dbg8[sl + 8] = q1; }
    rmin = hmin_s8(min(q0, q1));
   }
   halo[slot][v0] = (short2)(q0.s0, q0.s7);
   halo[slot][v1] = (short2)(q1.s0, q1.s7);
   ((__local short*)&red_v[slot][0])[lid] = rmin;
   if (!odd && pos + 1 == mid) barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
   else barrier(CLK_LOCAL_MEM_FENCE);
   m = hmin_s8(red_v[slot][sg_id]);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo[slot][v0 - 1].y : sent;
   right_h0 = halo[slot][v0 + 1].x;
   left_h1 = halo[slot][v1 - 1].y;
   right_h1 = (sl + 1 < 8) ? halo[slot][v1 + 1].x : sent;
   if (debug && active && sl == 0) { int x = dir_half ? (N - 1 - pos) : pos; debugMin[(size_t)dir_half * H * N + (size_t)line * N + x] = (int)m; }
   slot ^= 1; c8 += step8; s8 += step8; if (debug) dbg8 += step8;
  }
 }
 if (odd) {
  int pos = mid;
  if (active) {
   short8 c0_in = c8[sl];
   short8 c1_in = c8[sl + 8];
   if (pos == 0) { q0 = c0_in; q1 = c1_in; }
   else {
    short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
    short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
    short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
    q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
    short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
    short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
    q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
   }
   if (debug) { dbg8[sl] = q0; dbg8[sl + 8] = q1; }
   if (dir_half == 0) { mid_buf[row_in_wg][sl] = q0; mid_buf[row_in_wg][sl + 8] = q1; }
   rmin = hmin_s8(min(q0, q1));
  }
  halo[slot][v0] = (short2)(q0.s0, q0.s7);
  halo[slot][v1] = (short2)(q1.s0, q1.s7);
  ((__local short*)&red_v[slot][0])[lid] = rmin;
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  if (active && dir_half == 1) {
   s8[sl] = mid_buf[row_in_wg][sl] + q0;
   s8[sl + 8] = mid_buf[row_in_wg][sl + 8] + q1;
  }
  if ((pos + 1 < N) || debug) {
   m = hmin_s8(red_v[slot][sg_id]);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo[slot][v0 - 1].y : sent;
   right_h0 = halo[slot][v0 + 1].x;
   left_h1 = halo[slot][v1 - 1].y;
   right_h1 = (sl + 1 < 8) ? halo[slot][v1 + 1].x : sent;
   if (debug && active && sl == 0) debugMin[(size_t)dir_half * H * N + (size_t)line * N + mid] = (int)m;
   slot ^= 1;
  }
  c8 += step8; s8 += step8; if (debug) dbg8 += step8;
 }
 for (int pos = mid + odd; pos < N; ++pos) {
  if (active) {
   short8 s0_in = s8[sl];
   short8 s1_in = s8[sl + 8];
   short8 c0_in = c8[sl];
   short8 c1_in = c8[sl + 8];
   short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
   short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
   short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
   q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
   short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
   short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
   q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
   s8[sl] = s0_in + q0; s8[sl + 8] = s1_in + q1;
   if (debug) { dbg8[sl] = q0; dbg8[sl + 8] = q1; }
   rmin = hmin_s8(min(q0, q1));
  }
  if ((pos + 1 < N) || debug) {
   halo[slot][v0] = (short2)(q0.s0, q0.s7);
   halo[slot][v1] = (short2)(q1.s0, q1.s7);
   ((__local short*)&red_v[slot][0])[lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = hmin_s8(red_v[slot][sg_id]);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo[slot][v0 - 1].y : sent;
   right_h0 = halo[slot][v0 + 1].x;
   left_h1 = halo[slot][v1 - 1].y;
   right_h1 = (sl + 1 < 8) ? halo[slot][v1 + 1].x : sent;
   if (debug && active && sl == 0) { int x = dir_half ? (N - 1 - pos) : pos; debugMin[(size_t)dir_half * H * N + (size_t)line * N + x] = (int)m; }
   slot ^= 1;
  }
  c8 += step8; s8 += step8; if (debug) dbg8 += step8;
 }
}

__kernel void path_bidir_coal_h32(__global const int* C, __global int* S,
 __global int* debugL, __global int* debugMin, int N, int H, int p1, int p2, int debug, int rows_h, int flags) {
 if (N <= 0) return;
 int lid = (int)get_local_id(0), wg = (int)get_local_size(0);
 int sl = lid & 7, sg_id = lid >> 3, dir_half = sg_id & 1, row_in_wg = lid >> 4, sg_base = sg_id << 3;
 int v0 = (sg_id << 5) + sl, v1 = v0 + 8, v2 = v0 + 16, v3 = v0 + 24;
 int line = (int)get_group_id(0) * (wg >> 4) + row_in_wg;
 int active = (line < rows_h);
 __local int halo_L[2][256]; __local int halo_R[2][256]; __local int red[2][64];
 __local int mid_buf[4][128];
 int4 q0 = (int4)(0), q1 = (int4)(0), q2 = (int4)(0), q3 = (int4)(0);
 int m = 0, lh0 = 0, rh0 = 0, lh1 = 0, rh1 = 0, lh2 = 0, rh2 = 0, lh3 = 0, rh3 = 0, rmin = 0, p2mp1 = p2 - p1;
 int4 vp1 = (int4)(p1);
 int slot = 0, mid = N >> 1, odd = N & 1;
 int safe_line = active ? line : 0;
 ptrdiff_t step_elems = dir_half ? -128 : 128;
 int x_start = dir_half ? (N - 1) : 0;
 size_t base0 = ((size_t)safe_line * N + x_start) * 128;
 __global const int* c_ptr = C + base0; __global int* s_ptr = S + base0;
 __global int* dbg_ptr = debug ? (debugL + ((size_t)dir_half * H * N * 128) + base0) : S;
 #define BIDIR_COAL_STEP_I32 \
  int4 vm = (int4)(m), vp2 = (int4)(m + p2); \
  q0 = vload4(sl, c_ptr) + (min(min(q0, vp2), min((int4)(lh0, q0.s0, q0.s1, q0.s2) + vp1, (int4)(q0.s1, q0.s2, q0.s3, rh0) + vp1)) - vm); \
  q1 = vload4(sl + 8, c_ptr) + (min(min(q1, vp2), min((int4)(lh1, q1.s0, q1.s1, q1.s2) + vp1, (int4)(q1.s1, q1.s2, q1.s3, rh1) + vp1)) - vm); \
  q2 = vload4(sl + 16, c_ptr) + (min(min(q2, vp2), min((int4)(lh2, q2.s0, q2.s1, q2.s2) + vp1, (int4)(q2.s1, q2.s2, q2.s3, rh2) + vp1)) - vm); \
  q3 = vload4(sl + 24, c_ptr) + (min(min(q3, vp2), min((int4)(lh3, q3.s0, q3.s1, q3.s2) + vp1, (int4)(q3.s1, q3.s2, q3.s3, rh3) + vp1)) - vm);

 for (int pos = 0; pos < mid; ++pos) {
  if (active) {
   if (pos == 0) { q0 = vload4(sl, c_ptr); q1 = vload4(sl + 8, c_ptr); q2 = vload4(sl + 16, c_ptr); q3 = vload4(sl + 24, c_ptr); }
   else { BIDIR_COAL_STEP_I32 }
   vstore4(q0, sl, s_ptr); vstore4(q1, sl + 8, s_ptr); vstore4(q2, sl + 16, s_ptr); vstore4(q3, sl + 24, s_ptr);
   if (debug) { vstore4(q0, sl, dbg_ptr); vstore4(q1, sl + 8, dbg_ptr); vstore4(q2, sl + 16, dbg_ptr); vstore4(q3, sl + 24, dbg_ptr); }
   rmin = hmin_i4(min(min(q0, q1), min(q2, q3)));
   if ((flags & 2) && (pos + 1 < N) && sl == 0) prefetch(c_ptr + step_elems, 128);
  }
  halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s3; halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s3;
  halo_L[slot][v2] = q2.s0; halo_R[slot][v2] = q2.s3; halo_L[slot][v3] = q3.s0; halo_R[slot][v3] = q3.s3;
  red[slot][lid] = rmin;
  if (!odd && pos + 1 == mid) barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  else barrier(CLK_LOCAL_MEM_FENCE);
  m = red_sub_i32(&red[slot][sg_base], 8);
  int sent = m + p2mp1;
  lh0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; rh0 = halo_L[slot][v0 + 1];
  lh1 = halo_R[slot][v1 - 1]; rh1 = halo_L[slot][v1 + 1];
  lh2 = halo_R[slot][v2 - 1]; rh2 = halo_L[slot][v2 + 1];
  lh3 = halo_R[slot][v3 - 1]; rh3 = (sl + 1 < 8) ? halo_L[slot][v3 + 1] : sent;
  if (debug && active && sl == 0) { int x = dir_half ? (N - 1 - pos) : pos; debugMin[(size_t)dir_half * H * N + (size_t)line * N + x] = m; }
  slot ^= 1; c_ptr += step_elems; s_ptr += step_elems; if (debug) dbg_ptr += step_elems;
 }
 if (odd) {
  int pos = mid;
  if (active) {
   if (pos == 0) { q0 = vload4(sl, c_ptr); q1 = vload4(sl + 8, c_ptr); q2 = vload4(sl + 16, c_ptr); q3 = vload4(sl + 24, c_ptr); }
   else { BIDIR_COAL_STEP_I32 }
   if (debug) { vstore4(q0, sl, dbg_ptr); vstore4(q1, sl + 8, dbg_ptr); vstore4(q2, sl + 16, dbg_ptr); vstore4(q3, sl + 24, dbg_ptr); }
   if (dir_half == 0) { vstore4(q0, sl, &mid_buf[row_in_wg][0]); vstore4(q1, sl + 8, &mid_buf[row_in_wg][0]); vstore4(q2, sl + 16, &mid_buf[row_in_wg][0]); vstore4(q3, sl + 24, &mid_buf[row_in_wg][0]); }
   rmin = hmin_i4(min(min(q0, q1), min(q2, q3)));
   if ((flags & 2) && (pos + 1 < N) && sl == 0) prefetch(c_ptr + step_elems, 128);
  }
  halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s3; halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s3;
  halo_L[slot][v2] = q2.s0; halo_R[slot][v2] = q2.s3; halo_L[slot][v3] = q3.s0; halo_R[slot][v3] = q3.s3;
  red[slot][lid] = rmin;
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  if (active && dir_half == 1) {
   vstore4(vload4(sl, &mid_buf[row_in_wg][0]) + q0, sl, s_ptr);
   vstore4(vload4(sl + 8, &mid_buf[row_in_wg][0]) + q1, sl + 8, s_ptr);
   vstore4(vload4(sl + 16, &mid_buf[row_in_wg][0]) + q2, sl + 16, s_ptr);
   vstore4(vload4(sl + 24, &mid_buf[row_in_wg][0]) + q3, sl + 24, s_ptr);
  }
  if ((pos + 1 < N) || debug) {
   m = red_sub_i32(&red[slot][sg_base], 8);
   int sent = m + p2mp1;
   lh0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; rh0 = halo_L[slot][v0 + 1];
   lh1 = halo_R[slot][v1 - 1]; rh1 = halo_L[slot][v1 + 1];
   lh2 = halo_R[slot][v2 - 1]; rh2 = halo_L[slot][v2 + 1];
   lh3 = halo_R[slot][v3 - 1]; rh3 = (sl + 1 < 8) ? halo_L[slot][v3 + 1] : sent;
   if (debug && active && sl == 0) debugMin[(size_t)dir_half * H * N + (size_t)line * N + mid] = m;
   slot ^= 1;
  }
  c_ptr += step_elems; s_ptr += step_elems; if (debug) dbg_ptr += step_elems;
 }
 for (int pos = mid + odd; pos < N; ++pos) {
  if (active) {
   BIDIR_COAL_STEP_I32
   vstore4(vload4(sl, s_ptr) + q0, sl, s_ptr); vstore4(vload4(sl + 8, s_ptr) + q1, sl + 8, s_ptr); vstore4(vload4(sl + 16, s_ptr) + q2, sl + 16, s_ptr); vstore4(vload4(sl + 24, s_ptr) + q3, sl + 24, s_ptr);
   if (debug) { vstore4(q0, sl, dbg_ptr); vstore4(q1, sl + 8, dbg_ptr); vstore4(q2, sl + 16, dbg_ptr); vstore4(q3, sl + 24, dbg_ptr); }
   rmin = hmin_i4(min(min(q0, q1), min(q2, q3)));
   if ((flags & 2) && (pos + 1 < N) && sl == 0) prefetch(c_ptr + step_elems, 128);
  }
  if ((pos + 1 < N) || debug) {
   halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s3; halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s3;
   halo_L[slot][v2] = q2.s0; halo_R[slot][v2] = q2.s3; halo_L[slot][v3] = q3.s0; halo_R[slot][v3] = q3.s3;
   red[slot][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_i32(&red[slot][sg_base], 8);
   int sent = m + p2mp1;
   lh0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; rh0 = halo_L[slot][v0 + 1];
   lh1 = halo_R[slot][v1 - 1]; rh1 = halo_L[slot][v1 + 1];
   lh2 = halo_R[slot][v2 - 1]; rh2 = halo_L[slot][v2 + 1];
   lh3 = halo_R[slot][v3 - 1]; rh3 = (sl + 1 < 8) ? halo_L[slot][v3 + 1] : sent;
   if (debug && active && sl == 0) { int x = dir_half ? (N - 1 - pos) : pos; debugMin[(size_t)dir_half * H * N + (size_t)line * N + x] = m; }
   slot ^= 1;
  }
  c_ptr += step_elems; s_ptr += step_elems; if (debug) dbg_ptr += step_elems;
 }
 #undef BIDIR_COAL_STEP_I32
}

// V2.2 Experiment A (A1 & A2): Isolated SGM (U->D) + WTA Fusion & Group-Reduction Kernels
// AI 1's wta16/32 and wta_tile16/32 below remain 100% untouched.
inline int hmin_i8(int8 v) {
 int4 a = min(v.lo, v.hi);
 int2 b = min(a.lo, a.hi);
 return min(b.x, b.y);
}
inline uint hmin_u8(uint8 v) {
 uint4 a = min(v.lo, v.hi);
 uint2 b = min(a.lo, a.hi);
 return min(b.x, b.y);
}
inline uint hmin_u4(uint4 v) {
 uint2 a = min(v.lo, v.hi);
 return min(a.x, a.y);
}
inline uint red_sub_u32(__local const uint* p, int sub_wg) {
 if (sub_wg == 4) return hmin_u4(vload4(0, p));
 if (sub_wg == 8) return hmin_u8(vload8(0, p));
 if (sub_wg == 16) return hmin_u8(min(vload8(0, p), vload8(1, p)));
 return hmin_u8(min(min(vload8(0, p), vload8(1, p)), min(vload8(2, p), vload8(3, p))));
}

// A1 (Full Local Fusion, SUB_WG=8, int16): SGM U->D + Intra-WG WTA (flags & 8 => inline invalid border write)
__kernel void path_ud_wta8_16(
 __global const short* C, __global short* S, __global short* rolling, __global int* rollingMin,
 __global short* out, __global short* rawOut, __global short* debugL, __global int* debugMin,
 int W, int N, int H, int x0_col, int mind, int uniqueness, int rowBase,
 int start, int stop, int p1, int p2, int debug, int diag_wta, int carry, int save_rolling, int use_rmin, int flags) {
 if (start >= stop || N <= 0) return;
 int lid = (int)get_local_id(0), wg = (int)get_local_size(0);
 int sl = lid & 7, sg_id = lid >> 3, sg_base = sg_id << 3;
 int v0 = (sg_id << 4) + sl, v1 = v0 + 8;
 int line = (int)get_group_id(0) * (wg >> 3) + sg_id;
 int active = (line < N);
 int need_save_min = (save_rolling && use_rmin);
 __local short halo_L[2][256]; __local short halo_R[2][256]; __local short red[2][128];
 __local uint wkey_sh[128]; __local int wcomp_sh[128]; __local int sub_ab[16][2];
 short8 q0 = (short8)(0), q1 = (short8)(0), nc0 = (short8)(0), nc1 = (short8)(0);
 short m = 0, left_h0 = 0, right_h0 = 0, left_h1 = 0, right_h1 = 0, rmin = 0;
 short vp1s = (short)p1, p2mp1 = (short)(p2 - p1), p2s = (short)p2;
 short8 vp1 = (short8)(vp1s);
 const int8 d_off = (int8)(0, 1, 2, 3, 4, 5, 6, 7), inf8 = (int8)(2147483647);
 int d0 = sl << 3, d1 = 64 + d0;
 int8 idx0 = (int8)(d0) + d_off, idx1 = (int8)(d1) + d_off;
 uint8 uidx0 = as_uint8(idx0), uidx1 = as_uint8(idx1);
 int slot = 0;
 ptrdiff_t step_elems = (ptrdiff_t)N * 128;
 int safe_line = active ? line : 0;
 size_t base0 = ((size_t)start * N + safe_line) * 128;
 __global const short* c_ptr = C + base0;
 __global short* s_ptr = S + base0;
 __global short* dbg_ptr = debug ? (debugL + ((size_t)2 * H * N * 128) + base0) : S;

 int has_pred = (start != 0) || (carry != 0);
 if (has_pred) {
  if (use_rmin && carry != 0 && start == 0) {
   if (active) {
    __global const short* r_ptr = rolling + (size_t)line * 128;
    q0 = vload8(sl, r_ptr); q1 = vload8(sl + 8, r_ptr);
    m = (short)rollingMin[line];
    short sent = m + p2mp1;
    left_h0 = (sl > 0) ? r_ptr[d0 - 1] : sent; right_h0 = r_ptr[d0 + 8];
    left_h1 = r_ptr[d1 - 1]; right_h1 = (sl + 1 < 8) ? r_ptr[d1 + 8] : sent;
   }
  } else {
   if (active) {
    __global const short* r_ptr = rolling + (size_t)line * 128;
    q0 = vload8(sl, r_ptr); q1 = vload8(sl + 8, r_ptr);
    rmin = hmin_s8(min(q0, q1));
   }
   halo_L[0][v0] = q0.s0; halo_R[0][v0] = q0.s7;
   halo_L[0][v1] = q1.s0; halo_R[0][v1] = q1.s7;
   red[0][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_s16(&red[0][sg_base], 8);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo_R[0][v0 - 1] : sent; right_h0 = halo_L[0][v0 + 1];
   left_h1 = halo_R[0][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[0][v1 + 1] : sent;
   slot = 1;
  }
 }
 if ((flags & 4) && active) { nc0 = vload8(sl, c_ptr); nc1 = vload8(sl + 8, c_ptr); }

 for (int pos = start; pos < stop; ++pos) {
  short8 s0 = (short8)(0), s1 = (short8)(0);
  uint lkey = 0xFFFFFFFFu;
  if (active) {
   short8 c0_in = (flags & 4) ? nc0 : vload8(sl, c_ptr);
   short8 c1_in = (flags & 4) ? nc1 : vload8(sl + 8, c_ptr);
   if (pos == 0 && !carry) {
    q0 = c0_in; q1 = c1_in;
   } else {
    short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
    short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
    short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
    q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
    short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
    short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
    q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
   }
   s0 = vload8(sl, s_ptr) + q0;
   s1 = vload8(sl + 8, s_ptr) + q1;
   if (debug) {
    vstore8(s0, sl, s_ptr); vstore8(s1, sl + 8, s_ptr);
    vstore8(q0, sl, dbg_ptr); vstore8(q1, sl + 8, dbg_ptr);
   }
   rmin = hmin_s8(min(q0, q1));
   uint8 k0 = (convert_uint8(convert_int8(s0)) << 8) | uidx0;
   uint8 k1 = (convert_uint8(convert_int8(s1)) << 8) | uidx1;
   lkey = hmin_u8(min(k0, k1));
   if ((flags & 4) && (pos + 1 < stop)) { nc0 = vload8(sl, c_ptr + step_elems); nc1 = vload8(sl + 8, c_ptr + step_elems); }
   if ((flags & 2) && (pos + 1 < stop) && sl == 0) prefetch(c_ptr + step_elems, 128);
  }
  int need_sgm_bar = (pos + 1 < stop) || debug || need_save_min;
  wkey_sh[lid] = lkey;
  if (need_sgm_bar) {
   halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s7;
   halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s7;
   red[slot][lid] = rmin;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  uint best_key = red_sub_u32(&wkey_sh[sg_base], 8);
  int best = (int)(best_key & 255u), mc = (int)(best_key >> 8);
  if (need_sgm_bar) {
   m = red_sub_s16(&red[slot][sg_base], 8);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; right_h0 = halo_L[slot][v0 + 1];
   left_h1 = halo_R[slot][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[slot][v1 + 1] : sent;
   if (debug && active && sl == 0) debugMin[(size_t)2 * H * N + (size_t)pos * N + line] = (int)m;
   slot ^= 1;
  }

  int lcomp = 2147483647;
  if (active) {
   int8 b_lo = (int8)(best - 1), b_hi = (int8)(best + 1);
   int8 s0i = convert_int8(s0), s1i = convert_int8(s1);
   int8 c0_cand = select(inf8, s0i, (idx0 < b_lo) | (idx0 > b_hi));
   int8 c1_cand = select(inf8, s1i, (idx1 < b_lo) | (idx1 > b_hi));
   lcomp = hmin_i8(min(c0_cand, c1_cand));
   if (best > 0 && best + 1 < 128) {
    int dm1 = best - 1, dp1 = best + 1;
    if ((dm1 >> 3) == sl) sub_ab[sg_id][0] = hmin_i8(select(inf8, s0i, idx0 == (int8)(dm1)));
    else if ((dm1 >> 3) == sl + 8) sub_ab[sg_id][0] = hmin_i8(select(inf8, s1i, idx1 == (int8)(dm1)));
    if ((dp1 >> 3) == sl) sub_ab[sg_id][1] = hmin_i8(select(inf8, s0i, idx0 == (int8)(dp1)));
    else if ((dp1 >> 3) == sl + 8) sub_ab[sg_id][1] = hmin_i8(select(inf8, s1i, idx1 == (int8)(dp1)));
   }
  }
  wcomp_sh[lid] = lcomp;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (active && sl == 0) {
   int competitor = red_sub_i32(&wcomp_sh[sg_base], 8);
   short invalid = (short)((mind - 1) * 16);
   short raw = (short)((best + mind) * 16);
   short v = invalid;
   if (competitor == 2147483647 || competitor * (100 - uniqueness) >= mc * 100) {
    int sub = 0;
    if (best > 0 && best + 1 < 128) {
     int a = sub_ab[sg_id][0], b = sub_ab[sg_id][1];
     int den = max(1, a + b - 2 * mc);
     sub = clamp((a - b) * 8 / den, -8, 8);
    }
    v = (short)(raw + sub);
   }
   size_t row_off = (size_t)(rowBase + pos) * W;
   size_t out_idx = row_off + (size_t)(x0_col + line);
   out[out_idx] = v;
   if (diag_wta) rawOut[out_idx] = raw;
   if ((flags & 8) && line < (W - N)) {
    size_t inv_idx = row_off + (size_t)((line < x0_col) ? line : (N + line));
    out[inv_idx] = invalid;
    if (diag_wta) rawOut[inv_idx] = invalid;
   }
  }
  c_ptr += step_elems; s_ptr += step_elems; if (debug) dbg_ptr += step_elems;
 }
 if (save_rolling && active) {
  __global short* r_ptr = rolling + (size_t)line * 128;
  vstore8(q0, sl, r_ptr); vstore8(q1, sl + 8, r_ptr);
  if (use_rmin && sl == 0) rollingMin[line] = (int)m;
 }
}

// A1 (Full Local Fusion, SUB_WG=16, int16): Low-register (32B vector state) SGM U->D + Intra-WG WTA
__kernel void path_ud_wta16_16(
 __global const short* C, __global short* S, __global short* rolling, __global int* rollingMin,
 __global short* out, __global short* rawOut, __global short* debugL, __global int* debugMin,
 int W, int N, int H, int x0_col, int mind, int uniqueness, int rowBase,
 int start, int stop, int p1, int p2, int debug, int diag_wta, int carry, int save_rolling, int use_rmin, int flags) {
 if (start >= stop || N <= 0) return;
 int lid = (int)get_local_id(0), wg = (int)get_local_size(0);
 int sl = lid & 15, sg_id = lid >> 4, sg_base = sg_id << 4;
 int line = (int)get_group_id(0) * (wg >> 4) + sg_id;
 int active = (line < N);
 int need_save_min = (save_rolling && use_rmin);
 __local short halo_L[2][128]; __local short halo_R[2][128]; __local short red[2][128];
 __local uint wkey_sh[128]; __local int wcomp_sh[128]; __local int sub_ab[8][2];
 short8 q0 = (short8)(0), nc0 = (short8)(0);
 short m = 0, left_h = 0, right_h = 0, rmin = 0;
 short vp1s = (short)p1, p2mp1 = (short)(p2 - p1), p2s = (short)p2;
 short8 vp1 = (short8)(vp1s);
 const int8 d_off = (int8)(0, 1, 2, 3, 4, 5, 6, 7), inf8 = (int8)(2147483647);
 int d0 = sl << 3;
 int8 idx0 = (int8)(d0) + d_off;
 uint8 uidx0 = as_uint8(idx0);
 int slot = 0;
 ptrdiff_t step_elems = (ptrdiff_t)N * 128;
 int safe_line = active ? line : 0;
 size_t base0 = ((size_t)start * N + safe_line) * 128;
 __global const short* c_ptr = C + base0;
 __global short* s_ptr = S + base0;
 __global short* dbg_ptr = debug ? (debugL + ((size_t)2 * H * N * 128) + base0) : S;

 int has_pred = (start != 0) || (carry != 0);
 if (has_pred) {
  if (use_rmin && carry != 0 && start == 0) {
   if (active) {
    __global const short* r_ptr = rolling + (size_t)line * 128;
    q0 = vload8(sl, r_ptr);
    m = (short)rollingMin[line];
    short sent = m + p2mp1;
    left_h = (sl > 0) ? r_ptr[d0 - 1] : sent;
    right_h = (sl + 1 < 16) ? r_ptr[d0 + 8] : sent;
   }
  } else {
   if (active) { q0 = vload8(sl, rolling + (size_t)line * 128); rmin = hmin_s8(q0); }
   halo_L[0][lid] = q0.s0; halo_R[0][lid] = q0.s7; red[0][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_s16(&red[0][sg_base], 16);
   short sent = m + p2mp1;
   left_h = (sl > 0) ? halo_R[0][lid - 1] : sent;
   right_h = (sl + 1 < 16) ? halo_L[0][lid + 1] : sent;
   slot = 1;
  }
 }
 if ((flags & 4) && active) nc0 = vload8(sl, c_ptr);

 for (int pos = start; pos < stop; ++pos) {
  short8 s0 = (short8)(0);
  uint lkey = 0xFFFFFFFFu;
  if (active) {
   short8 c0_in = (flags & 4) ? nc0 : vload8(sl, c_ptr);
   if (pos == 0 && !carry) {
    q0 = c0_in;
   } else {
    short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
    short8 pm0 = (short8)(left_h, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
    short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h);
    q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
   }
   s0 = vload8(sl, s_ptr) + q0;
   if (debug) { vstore8(s0, sl, s_ptr); vstore8(q0, sl, dbg_ptr); }
   rmin = hmin_s8(q0);
   lkey = hmin_u8((convert_uint8(convert_int8(s0)) << 8) | uidx0);
   if ((flags & 4) && (pos + 1 < stop)) nc0 = vload8(sl, c_ptr + step_elems);
   if ((flags & 2) && (pos + 1 < stop) && sl == 0) prefetch(c_ptr + step_elems, 128);
  }
  int need_sgm_bar = (pos + 1 < stop) || debug || need_save_min;
  wkey_sh[lid] = lkey;
  if (need_sgm_bar) {
   halo_L[slot][lid] = q0.s0; halo_R[slot][lid] = q0.s7; red[slot][lid] = rmin;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  uint best_key = red_sub_u32(&wkey_sh[sg_base], 16);
  int best = (int)(best_key & 255u), mc = (int)(best_key >> 8);
  if (need_sgm_bar) {
   m = red_sub_s16(&red[slot][sg_base], 16);
   short sent = m + p2mp1;
   left_h = (sl > 0) ? halo_R[slot][lid - 1] : sent;
   right_h = (sl + 1 < 16) ? halo_L[slot][lid + 1] : sent;
   if (debug && active && sl == 0) debugMin[(size_t)2 * H * N + (size_t)pos * N + line] = (int)m;
   slot ^= 1;
  }

  int lcomp = 2147483647;
  if (active) {
   int8 b_lo = (int8)(best - 1), b_hi = (int8)(best + 1), s0i = convert_int8(s0);
   lcomp = hmin_i8(select(inf8, s0i, (idx0 < b_lo) | (idx0 > b_hi)));
   if (best > 0 && best + 1 < 128) {
    int dm1 = best - 1, dp1 = best + 1;
    if ((dm1 >> 3) == sl) sub_ab[sg_id][0] = hmin_i8(select(inf8, s0i, idx0 == (int8)(dm1)));
    if ((dp1 >> 3) == sl) sub_ab[sg_id][1] = hmin_i8(select(inf8, s0i, idx0 == (int8)(dp1)));
   }
  }
  wcomp_sh[lid] = lcomp;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (active && sl == 0) {
   int competitor = red_sub_i32(&wcomp_sh[sg_base], 16);
   short invalid = (short)((mind - 1) * 16);
   short raw = (short)((best + mind) * 16);
   short v = invalid;
   if (competitor == 2147483647 || competitor * (100 - uniqueness) >= mc * 100) {
    int sub = 0;
    if (best > 0 && best + 1 < 128) {
     int a = sub_ab[sg_id][0], b = sub_ab[sg_id][1];
     int den = max(1, a + b - 2 * mc);
     sub = clamp((a - b) * 8 / den, -8, 8);
    }
    v = (short)(raw + sub);
   }
   size_t row_off = (size_t)(rowBase + pos) * W;
   size_t out_idx = row_off + (size_t)(x0_col + line);
   out[out_idx] = v;
   if (diag_wta) rawOut[out_idx] = raw;
   if ((flags & 8) && line < (W - N)) {
    size_t inv_idx = row_off + (size_t)((line < x0_col) ? line : (N + line));
    out[inv_idx] = invalid;
    if (diag_wta) rawOut[inv_idx] = invalid;
   }
  }
  c_ptr += step_elems; s_ptr += step_elems; if (debug) dbg_ptr += step_elems;
 }
 if (save_rolling && active) {
  vstore8(q0, sl, rolling + (size_t)line * 128);
  if (use_rmin && sl == 0) rollingMin[line] = (int)m;
 }
}

// A1 (Full Local Fusion, SUB_WG=8, int32 wide branch)
__kernel void path_ud_wta8_32(
 __global const int* C, __global int* S, __global int* rolling, __global int* rollingMin,
 __global short* out, __global short* rawOut, __global int* debugL, __global int* debugMin,
 int W, int N, int H, int x0_col, int mind, int uniqueness, int rowBase,
 int start, int stop, int p1, int p2, int debug, int diag_wta, int carry, int save_rolling, int use_rmin, int flags) {
 if (start >= stop || N <= 0) return;
 int lid = (int)get_local_id(0), wg = (int)get_local_size(0);
 int sl = lid & 7, sg_id = lid >> 3, sg_base = sg_id << 3;
 int v0 = (sg_id << 5) + sl, v1 = v0 + 8, v2 = v0 + 16, v3 = v0 + 24;
 int line = (int)get_group_id(0) * (wg >> 3) + sg_id;
 int active = (line < N);
 int need_save_min = (save_rolling && use_rmin);
 __local int halo_L[2][256]; __local int halo_R[2][256]; __local int red[2][64];
 __local uint wkey_sh[64]; __local int wcomp_sh[64]; __local int sub_ab[8][2];
 int4 q0 = (int4)(0), q1 = (int4)(0), q2 = (int4)(0), q3 = (int4)(0);
 int m = 0, lh0 = 0, rh0 = 0, lh1 = 0, rh1 = 0, lh2 = 0, rh2 = 0, lh3 = 0, rh3 = 0, rmin = 0, p2mp1 = p2 - p1;
 int4 vp1 = (int4)(p1);
 const int4 d_off = (int4)(0, 1, 2, 3), inf4 = (int4)(2147483647);
 int d0 = sl << 2;
 int4 idx0 = (int4)(d0) + d_off, idx1 = (int4)(32 + d0) + d_off, idx2 = (int4)(64 + d0) + d_off, idx3 = (int4)(96 + d0) + d_off;
 uint4 uidx0 = as_uint4(idx0), uidx1 = as_uint4(idx1), uidx2 = as_uint4(idx2), uidx3 = as_uint4(idx3);
 int slot = 0;
 ptrdiff_t step_elems = (ptrdiff_t)N * 128;
 int safe_line = active ? line : 0;
 size_t base0 = ((size_t)start * N + safe_line) * 128;
 __global const int* c_ptr = C + base0;
 __global int* s_ptr = S + base0;
 __global int* dbg_ptr = debug ? (debugL + ((size_t)2 * H * N * 128) + base0) : S;

 int has_pred = (start != 0) || (carry != 0);
 if (has_pred) {
  if (use_rmin && carry != 0 && start == 0) {
   if (active) {
    __global const int* r_ptr = rolling + (size_t)line * 128;
    q0 = vload4(sl, r_ptr); q1 = vload4(sl + 8, r_ptr); q2 = vload4(sl + 16, r_ptr); q3 = vload4(sl + 24, r_ptr);
    m = rollingMin[line];
    int sent = m + p2mp1;
    lh0 = (sl > 0) ? r_ptr[d0 - 1] : sent; rh0 = r_ptr[d0 + 4];
    lh1 = r_ptr[32 + d0 - 1]; rh1 = r_ptr[32 + d0 + 4];
    lh2 = r_ptr[64 + d0 - 1]; rh2 = r_ptr[64 + d0 + 4];
    lh3 = r_ptr[96 + d0 - 1]; rh3 = (sl + 1 < 8) ? r_ptr[96 + d0 + 4] : sent;
   }
  } else {
   if (active) {
    __global const int* r_ptr = rolling + (size_t)line * 128;
    q0 = vload4(sl, r_ptr); q1 = vload4(sl + 8, r_ptr); q2 = vload4(sl + 16, r_ptr); q3 = vload4(sl + 24, r_ptr);
    rmin = hmin_i4(min(min(q0, q1), min(q2, q3)));
   }
   halo_L[0][v0] = q0.s0; halo_R[0][v0] = q0.s3; halo_L[0][v1] = q1.s0; halo_R[0][v1] = q1.s3;
   halo_L[0][v2] = q2.s0; halo_R[0][v2] = q2.s3; halo_L[0][v3] = q3.s0; halo_R[0][v3] = q3.s3;
   red[0][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_i32(&red[0][sg_base], 8);
   int sent = m + p2mp1;
   lh0 = (sl > 0) ? halo_R[0][v0 - 1] : sent; rh0 = halo_L[0][v0 + 1];
   lh1 = halo_R[0][v1 - 1]; rh1 = halo_L[0][v1 + 1];
   lh2 = halo_R[0][v2 - 1]; rh2 = halo_L[0][v2 + 1];
   lh3 = halo_R[0][v3 - 1]; rh3 = (sl + 1 < 8) ? halo_L[0][v3 + 1] : sent;
   slot = 1;
  }
 }

 for (int pos = start; pos < stop; ++pos) {
  int4 s0 = (int4)(0), s1 = (int4)(0), s2 = (int4)(0), s3 = (int4)(0);
  uint lkey = 0xFFFFFFFFu;
  if (active) {
   if (pos == 0 && !carry) {
    q0 = vload4(sl, c_ptr); q1 = vload4(sl + 8, c_ptr); q2 = vload4(sl + 16, c_ptr); q3 = vload4(sl + 24, c_ptr);
   } else {
    int4 vm = (int4)(m), vp2 = (int4)(m + p2);
    q0 = vload4(sl, c_ptr) + (min(min(q0, vp2), min((int4)(lh0, q0.s0, q0.s1, q0.s2) + vp1, (int4)(q0.s1, q0.s2, q0.s3, rh0) + vp1)) - vm);
    q1 = vload4(sl + 8, c_ptr) + (min(min(q1, vp2), min((int4)(lh1, q1.s0, q1.s1, q1.s2) + vp1, (int4)(q1.s1, q1.s2, q1.s3, rh1) + vp1)) - vm);
    q2 = vload4(sl + 16, c_ptr) + (min(min(q2, vp2), min((int4)(lh2, q2.s0, q2.s1, q2.s2) + vp1, (int4)(q2.s1, q2.s2, q2.s3, rh2) + vp1)) - vm);
    q3 = vload4(sl + 24, c_ptr) + (min(min(q3, vp2), min((int4)(lh3, q3.s0, q3.s1, q3.s2) + vp1, (int4)(q3.s1, q3.s2, q3.s3, rh3) + vp1)) - vm);
   }
   s0 = vload4(sl, s_ptr) + q0; s1 = vload4(sl + 8, s_ptr) + q1;
   s2 = vload4(sl + 16, s_ptr) + q2; s3 = vload4(sl + 24, s_ptr) + q3;
   if (debug) {
    vstore4(s0, sl, s_ptr); vstore4(s1, sl + 8, s_ptr); vstore4(s2, sl + 16, s_ptr); vstore4(s3, sl + 24, s_ptr);
    vstore4(q0, sl, dbg_ptr); vstore4(q1, sl + 8, dbg_ptr); vstore4(q2, sl + 16, dbg_ptr); vstore4(q3, sl + 24, dbg_ptr);
   }
   rmin = hmin_i4(min(min(q0, q1), min(q2, q3)));
   uint4 k0 = (convert_uint4(s0) << 8) | uidx0, k1 = (convert_uint4(s1) << 8) | uidx1;
   uint4 k2 = (convert_uint4(s2) << 8) | uidx2, k3 = (convert_uint4(s3) << 8) | uidx3;
   lkey = hmin_u4(min(min(k0, k1), min(k2, k3)));
   if ((flags & 2) && (pos + 1 < stop) && sl == 0) prefetch(c_ptr + step_elems, 128);
  }
  int need_sgm_bar = (pos + 1 < stop) || debug || need_save_min;
  wkey_sh[lid] = lkey;
  if (need_sgm_bar) {
   halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s3; halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s3;
   halo_L[slot][v2] = q2.s0; halo_R[slot][v2] = q2.s3; halo_L[slot][v3] = q3.s0; halo_R[slot][v3] = q3.s3;
   red[slot][lid] = rmin;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  uint best_key = red_sub_u32(&wkey_sh[sg_base], 8);
  int best = (int)(best_key & 255u), mc = (int)(best_key >> 8);
  if (need_sgm_bar) {
   m = red_sub_i32(&red[slot][sg_base], 8);
   int sent = m + p2mp1;
   lh0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; rh0 = halo_L[slot][v0 + 1];
   lh1 = halo_R[slot][v1 - 1]; rh1 = halo_L[slot][v1 + 1];
   lh2 = halo_R[slot][v2 - 1]; rh2 = halo_L[slot][v2 + 1];
   lh3 = halo_R[slot][v3 - 1]; rh3 = (sl + 1 < 8) ? halo_L[slot][v3 + 1] : sent;
   if (debug && active && sl == 0) debugMin[(size_t)2 * H * N + (size_t)pos * N + line] = m;
   slot ^= 1;
  }

  int lcomp = 2147483647;
  if (active) {
   int4 b_lo = (int4)(best - 1), b_hi = (int4)(best + 1);
   int4 c0 = select(inf4, s0, (idx0 < b_lo) | (idx0 > b_hi));
   int4 c1 = select(inf4, s1, (idx1 < b_lo) | (idx1 > b_hi));
   int4 c2 = select(inf4, s2, (idx2 < b_lo) | (idx2 > b_hi));
   int4 c3 = select(inf4, s3, (idx3 < b_lo) | (idx3 > b_hi));
   lcomp = hmin_i4(min(min(c0, c1), min(c2, c3)));
   if (best > 0 && best + 1 < 128) {
    int dm1 = best - 1, dp1 = best + 1;
    int cm = dm1 >> 2, cp = dp1 >> 2;
    if (cm == sl) sub_ab[sg_id][0] = hmin_i4(select(inf4, s0, idx0 == (int4)(dm1)));
    else if (cm == sl + 8) sub_ab[sg_id][0] = hmin_i4(select(inf4, s1, idx1 == (int4)(dm1)));
    else if (cm == sl + 16) sub_ab[sg_id][0] = hmin_i4(select(inf4, s2, idx2 == (int4)(dm1)));
    else if (cm == sl + 24) sub_ab[sg_id][0] = hmin_i4(select(inf4, s3, idx3 == (int4)(dm1)));
    if (cp == sl) sub_ab[sg_id][1] = hmin_i4(select(inf4, s0, idx0 == (int4)(dp1)));
    else if (cp == sl + 8) sub_ab[sg_id][1] = hmin_i4(select(inf4, s1, idx1 == (int4)(dp1)));
    else if (cp == sl + 16) sub_ab[sg_id][1] = hmin_i4(select(inf4, s2, idx2 == (int4)(dp1)));
    else if (cp == sl + 24) sub_ab[sg_id][1] = hmin_i4(select(inf4, s3, idx3 == (int4)(dp1)));
   }
  }
  wcomp_sh[lid] = lcomp;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (active && sl == 0) {
   int competitor = red_sub_i32(&wcomp_sh[sg_base], 8);
   short invalid = (short)((mind - 1) * 16);
   short raw = (short)((best + mind) * 16);
   short v = invalid;
   if (competitor == 2147483647 || competitor * (100 - uniqueness) >= mc * 100) {
    int sub = 0;
    if (best > 0 && best + 1 < 128) {
     int a = sub_ab[sg_id][0], b = sub_ab[sg_id][1];
     int den = max(1, a + b - 2 * mc);
     sub = clamp((a - b) * 8 / den, -8, 8);
    }
    v = (short)(raw + sub);
   }
   size_t row_off = (size_t)(rowBase + pos) * W;
   size_t out_idx = row_off + (size_t)(x0_col + line);
   out[out_idx] = v;
   if (diag_wta) rawOut[out_idx] = raw;
   if ((flags & 8) && line < (W - N)) {
    size_t inv_idx = row_off + (size_t)((line < x0_col) ? line : (N + line));
    out[inv_idx] = invalid;
    if (diag_wta) rawOut[inv_idx] = invalid;
   }
  }
  c_ptr += step_elems; s_ptr += step_elems; if (debug) dbg_ptr += step_elems;
 }
 if (save_rolling && active) {
  __global int* r_ptr = rolling + (size_t)line * 128;
  vstore4(q0, sl, r_ptr); vstore4(q1, sl + 8, r_ptr); vstore4(q2, sl + 16, r_ptr); vstore4(q3, sl + 24, r_ptr);
  if (use_rmin && sl == 0) rollingMin[line] = m;
 }
}

// A2 (Two-Stage Split: 1-Barrier SGM U->D + Subgroup Minima Reduction + Slim WTA Stage)
// Keeps ONLY 1 barrier/pixel in U->D (double-buffered wkey_sh[2]), writes compact 32B/48B/64B summary
// into dead bt_scratch_ (0 B extra buffer, -87.5% global writeback), then wta_slim finishes horizontally coalesced.
__kernel void path_ud_grp8_16(
 __global const short* C, __global short* S, __global short* rolling, __global int* rollingMin,
 __global ushort* grpOut, __global short* debugL, __global int* debugMin,
 int N, int H, int start, int stop, int p1, int p2, int debug, int carry, int save_rolling, int use_rmin, int flags) {
 if (start >= stop || N <= 0) return;
 int lid = (int)get_local_id(0), wg = (int)get_local_size(0);
 int sl = lid & 7, sg_id = lid >> 3, sg_base = sg_id << 3;
 int v0 = (sg_id << 4) + sl, v1 = v0 + 8;
 int line = (int)get_group_id(0) * (wg >> 3) + sg_id;
 int active = (line < N);
 int need_save_min = (save_rolling && use_rmin);
 __local short halo_L[2][256]; __local short halo_R[2][256]; __local short red[2][128];
 __local uint wkey_sh[2][128];
 short8 q0 = (short8)(0), q1 = (short8)(0), nc0 = (short8)(0), nc1 = (short8)(0);
 short m = 0, left_h0 = 0, right_h0 = 0, left_h1 = 0, right_h1 = 0, rmin = 0;
 short vp1s = (short)p1, p2mp1 = (short)(p2 - p1), p2s = (short)p2;
 short8 vp1 = (short8)(vp1s);
 const int8 d_off = (int8)(0, 1, 2, 3, 4, 5, 6, 7), inf8 = (int8)(2147483647);
 int d0 = sl << 3, d1 = 64 + d0;
 int8 idx0 = (int8)(d0) + d_off, idx1 = (int8)(d1) + d_off;
 uint8 uidx0 = as_uint8(idx0), uidx1 = as_uint8(idx1);
 int slot = 0;
 ptrdiff_t step_elems = (ptrdiff_t)N * 128;
 int safe_line = active ? line : 0;
 size_t base0 = ((size_t)start * N + safe_line) * 128;
 __global const short* c_ptr = C + base0;
 __global short* s_ptr = S + base0;
 __global short* dbg_ptr = debug ? (debugL + ((size_t)2 * H * N * 128) + base0) : S;

 int has_pred = (start != 0) || (carry != 0);
 if (has_pred) {
  if (use_rmin && carry != 0 && start == 0) {
   if (active) {
    __global const short* r_ptr = rolling + (size_t)line * 128;
    q0 = vload8(sl, r_ptr); q1 = vload8(sl + 8, r_ptr);
    m = (short)rollingMin[line];
    short sent = m + p2mp1;
    left_h0 = (sl > 0) ? r_ptr[d0 - 1] : sent; right_h0 = r_ptr[d0 + 8];
    left_h1 = r_ptr[d1 - 1]; right_h1 = (sl + 1 < 8) ? r_ptr[d1 + 8] : sent;
   }
  } else {
   if (active) {
    __global const short* r_ptr = rolling + (size_t)line * 128;
    q0 = vload8(sl, r_ptr); q1 = vload8(sl + 8, r_ptr);
    rmin = hmin_s8(min(q0, q1));
   }
   halo_L[0][v0] = q0.s0; halo_R[0][v0] = q0.s7;
   halo_L[0][v1] = q1.s0; halo_R[0][v1] = q1.s7;
   red[0][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_s16(&red[0][sg_base], 8);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo_R[0][v0 - 1] : sent; right_h0 = halo_L[0][v0 + 1];
   left_h1 = halo_R[0][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[0][v1 + 1] : sent;
   slot = 1;
  }
 }
 if ((flags & 4) && active) { nc0 = vload8(sl, c_ptr); nc1 = vload8(sl + 8, c_ptr); }

 for (int pos = start; pos < stop; ++pos) {
  short8 s0 = (short8)(0), s1 = (short8)(0);
  uint lkey = 0xFFFFFFFFu;
  if (active) {
   short8 c0_in = (flags & 4) ? nc0 : vload8(sl, c_ptr);
   short8 c1_in = (flags & 4) ? nc1 : vload8(sl + 8, c_ptr);
   if (pos == 0 && !carry) {
    q0 = c0_in; q1 = c1_in;
   } else {
    short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
    short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
    short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
    q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
    short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
    short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
    q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
   }
   s0 = vload8(sl, s_ptr) + q0;
   s1 = vload8(sl + 8, s_ptr) + q1;
   if (debug) {
    vstore8(s0, sl, s_ptr); vstore8(s1, sl + 8, s_ptr);
    vstore8(q0, sl, dbg_ptr); vstore8(q1, sl + 8, dbg_ptr);
   }
   rmin = hmin_s8(min(q0, q1));
   uint8 k0 = (convert_uint8(convert_int8(s0)) << 8) | uidx0;
   uint8 k1 = (convert_uint8(convert_int8(s1)) << 8) | uidx1;
   lkey = hmin_u8(min(k0, k1));
   if ((flags & 4) && (pos + 1 < stop)) { nc0 = vload8(sl, c_ptr + step_elems); nc1 = vload8(sl + 8, c_ptr + step_elems); }
   if ((flags & 2) && (pos + 1 < stop) && sl == 0) prefetch(c_ptr + step_elems, 128);
  }
  int need_sgm_bar = (pos + 1 < stop) || debug || need_save_min;
  wkey_sh[slot][lid] = lkey;
  if (need_sgm_bar) {
   halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s7;
   halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s7;
   red[slot][lid] = rmin;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  uint best_key = red_sub_u32(&wkey_sh[slot][sg_base], 8);
  int best = (int)(best_key & 255u), mc = (int)(best_key >> 8);
  if (need_sgm_bar) {
   m = red_sub_s16(&red[slot][sg_base], 8);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; right_h0 = halo_L[slot][v0 + 1];
   left_h1 = halo_R[slot][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[slot][v1 + 1] : sent;
   if (debug && active && sl == 0) debugMin[(size_t)2 * H * N + (size_t)pos * N + line] = (int)m;
  }
  slot ^= 1;

  if (active) {
   __global ushort* g_ptr = grpOut + ((size_t)pos * N + (size_t)line) * 16;
   int8 b_lo = (int8)(best - 1), b_hi = (int8)(best + 1);
   int8 s0i = convert_int8(s0), s1i = convert_int8(s1);
   int8 c0_cand = select(inf8, s0i, (idx0 < b_lo) | (idx0 > b_hi));
   int8 c1_cand = select(inf8, s1i, (idx1 < b_lo) | (idx1 > b_hi));
   int lcomp = hmin_i8(min(c0_cand, c1_cand));
   g_ptr[sl] = (lcomp == 2147483647) ? (ushort)65535 : (ushort)lcomp;
   if (sl == 0) { g_ptr[8] = (ushort)mc; g_ptr[9] = (ushort)best; }
   if (best > 0 && best + 1 < 128) {
    int dm1 = best - 1, dp1 = best + 1;
    if ((dm1 >> 3) == sl) g_ptr[10] = (ushort)hmin_i8(select(inf8, s0i, idx0 == (int8)(dm1)));
    else if ((dm1 >> 3) == sl + 8) g_ptr[10] = (ushort)hmin_i8(select(inf8, s1i, idx1 == (int8)(dm1)));
    if ((dp1 >> 3) == sl) g_ptr[11] = (ushort)hmin_i8(select(inf8, s0i, idx0 == (int8)(dp1)));
    else if ((dp1 >> 3) == sl + 8) g_ptr[11] = (ushort)hmin_i8(select(inf8, s1i, idx1 == (int8)(dp1)));
   }
  }
  c_ptr += step_elems; s_ptr += step_elems; if (debug) dbg_ptr += step_elems;
 }
 if (save_rolling && active) {
  __global short* r_ptr = rolling + (size_t)line * 128;
  vstore8(q0, sl, r_ptr); vstore8(q1, sl + 8, r_ptr);
  if (use_rmin && sl == 0) rollingMin[line] = (int)m;
 }
}

__kernel void path_ud_grp16_16(
 __global const short* C, __global short* S, __global short* rolling, __global int* rollingMin,
 __global ushort* grpOut, __global short* debugL, __global int* debugMin,
 int N, int H, int start, int stop, int p1, int p2, int debug, int carry, int save_rolling, int use_rmin, int flags) {
 if (start >= stop || N <= 0) return;
 int lid = (int)get_local_id(0), wg = (int)get_local_size(0);
 int sl = lid & 15, sg_id = lid >> 4, sg_base = sg_id << 4;
 int line = (int)get_group_id(0) * (wg >> 4) + sg_id;
 int active = (line < N);
 int need_save_min = (save_rolling && use_rmin);
 __local short halo_L[2][128]; __local short halo_R[2][128]; __local short red[2][128];
 __local uint wkey_sh[2][128];
 short8 q0 = (short8)(0), nc0 = (short8)(0);
 short m = 0, left_h = 0, right_h = 0, rmin = 0;
 short vp1s = (short)p1, p2mp1 = (short)(p2 - p1), p2s = (short)p2;
 short8 vp1 = (short8)(vp1s);
 const int8 d_off = (int8)(0, 1, 2, 3, 4, 5, 6, 7), inf8 = (int8)(2147483647);
 int d0 = sl << 3;
 int8 idx0 = (int8)(d0) + d_off;
 uint8 uidx0 = as_uint8(idx0);
 int slot = 0;
 ptrdiff_t step_elems = (ptrdiff_t)N * 128;
 int safe_line = active ? line : 0;
 size_t base0 = ((size_t)start * N + safe_line) * 128;
 __global const short* c_ptr = C + base0;
 __global short* s_ptr = S + base0;
 __global short* dbg_ptr = debug ? (debugL + ((size_t)2 * H * N * 128) + base0) : S;

 int has_pred = (start != 0) || (carry != 0);
 if (has_pred) {
  if (use_rmin && carry != 0 && start == 0) {
   if (active) {
    __global const short* r_ptr = rolling + (size_t)line * 128;
    q0 = vload8(sl, r_ptr);
    m = (short)rollingMin[line];
    short sent = m + p2mp1;
    left_h = (sl > 0) ? r_ptr[d0 - 1] : sent;
    right_h = (sl + 1 < 16) ? r_ptr[d0 + 8] : sent;
   }
  } else {
   if (active) { q0 = vload8(sl, rolling + (size_t)line * 128); rmin = hmin_s8(q0); }
   halo_L[0][lid] = q0.s0; halo_R[0][lid] = q0.s7; red[0][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_s16(&red[0][sg_base], 16);
   short sent = m + p2mp1;
   left_h = (sl > 0) ? halo_R[0][lid - 1] : sent;
   right_h = (sl + 1 < 16) ? halo_L[0][lid + 1] : sent;
   slot = 1;
  }
 }
 if ((flags & 4) && active) nc0 = vload8(sl, c_ptr);

 for (int pos = start; pos < stop; ++pos) {
  short8 s0 = (short8)(0);
  uint lkey = 0xFFFFFFFFu;
  if (active) {
   short8 c0_in = (flags & 4) ? nc0 : vload8(sl, c_ptr);
   if (pos == 0 && !carry) {
    q0 = c0_in;
   } else {
    short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
    short8 pm0 = (short8)(left_h, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
    short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h);
    q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
   }
   s0 = vload8(sl, s_ptr) + q0;
   if (debug) { vstore8(s0, sl, s_ptr); vstore8(q0, sl, dbg_ptr); }
   rmin = hmin_s8(q0);
   lkey = hmin_u8((convert_uint8(convert_int8(s0)) << 8) | uidx0);
   if ((flags & 4) && (pos + 1 < stop)) nc0 = vload8(sl, c_ptr + step_elems);
   if ((flags & 2) && (pos + 1 < stop) && sl == 0) prefetch(c_ptr + step_elems, 128);
  }
  int need_sgm_bar = (pos + 1 < stop) || debug || need_save_min;
  wkey_sh[slot][lid] = lkey;
  if (need_sgm_bar) {
   halo_L[slot][lid] = q0.s0; halo_R[slot][lid] = q0.s7; red[slot][lid] = rmin;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  uint best_key = red_sub_u32(&wkey_sh[slot][sg_base], 16);
  int best = (int)(best_key & 255u), mc = (int)(best_key >> 8);
  if (need_sgm_bar) {
   m = red_sub_s16(&red[slot][sg_base], 16);
   short sent = m + p2mp1;
   left_h = (sl > 0) ? halo_R[slot][lid - 1] : sent;
   right_h = (sl + 1 < 16) ? halo_L[slot][lid + 1] : sent;
   if (debug && active && sl == 0) debugMin[(size_t)2 * H * N + (size_t)pos * N + line] = (int)m;
  }
  slot ^= 1;

  if (active) {
   __global ushort* g_ptr = grpOut + ((size_t)pos * N + (size_t)line) * 24;
   int8 b_lo = (int8)(best - 1), b_hi = (int8)(best + 1), s0i = convert_int8(s0);
   int lcomp = hmin_i8(select(inf8, s0i, (idx0 < b_lo) | (idx0 > b_hi)));
   g_ptr[sl] = (lcomp == 2147483647) ? (ushort)65535 : (ushort)lcomp;
   if (sl == 0) { g_ptr[16] = (ushort)mc; g_ptr[17] = (ushort)best; }
   if (best > 0 && best + 1 < 128) {
    int dm1 = best - 1, dp1 = best + 1;
    if ((dm1 >> 3) == sl) g_ptr[18] = (ushort)hmin_i8(select(inf8, s0i, idx0 == (int8)(dm1)));
    if ((dp1 >> 3) == sl) g_ptr[19] = (ushort)hmin_i8(select(inf8, s0i, idx0 == (int8)(dp1)));
   }
  }
  c_ptr += step_elems; s_ptr += step_elems; if (debug) dbg_ptr += step_elems;
 }
 if (save_rolling && active) {
  vstore8(q0, sl, rolling + (size_t)line * 128);
  if (use_rmin && sl == 0) rollingMin[line] = (int)m;
 }
}

__kernel void path_ud_grp8_32(
 __global const int* C, __global int* S, __global int* rolling, __global int* rollingMin,
 __global int* grpOut, __global int* debugL, __global int* debugMin,
 int N, int H, int start, int stop, int p1, int p2, int debug, int carry, int save_rolling, int use_rmin, int flags) {
 if (start >= stop || N <= 0) return;
 int lid = (int)get_local_id(0), wg = (int)get_local_size(0);
 int sl = lid & 7, sg_id = lid >> 3, sg_base = sg_id << 3;
 int v0 = (sg_id << 5) + sl, v1 = v0 + 8, v2 = v0 + 16, v3 = v0 + 24;
 int line = (int)get_group_id(0) * (wg >> 3) + sg_id;
 int active = (line < N);
 int need_save_min = (save_rolling && use_rmin);
 __local int halo_L[2][256]; __local int halo_R[2][256]; __local int red[2][64];
 __local uint wkey_sh[2][64];
 int4 q0 = (int4)(0), q1 = (int4)(0), q2 = (int4)(0), q3 = (int4)(0);
 int m = 0, lh0 = 0, rh0 = 0, lh1 = 0, rh1 = 0, lh2 = 0, rh2 = 0, lh3 = 0, rh3 = 0, rmin = 0, p2mp1 = p2 - p1;
 int4 vp1 = (int4)(p1);
 const int4 d_off = (int4)(0, 1, 2, 3), inf4 = (int4)(2147483647);
 int d0 = sl << 2;
 int4 idx0 = (int4)(d0) + d_off, idx1 = (int4)(32 + d0) + d_off, idx2 = (int4)(64 + d0) + d_off, idx3 = (int4)(96 + d0) + d_off;
 uint4 uidx0 = as_uint4(idx0), uidx1 = as_uint4(idx1), uidx2 = as_uint4(idx2), uidx3 = as_uint4(idx3);
 int slot = 0;
 ptrdiff_t step_elems = (ptrdiff_t)N * 128;
 int safe_line = active ? line : 0;
 size_t base0 = ((size_t)start * N + safe_line) * 128;
 __global const int* c_ptr = C + base0;
 __global int* s_ptr = S + base0;
 __global int* dbg_ptr = debug ? (debugL + ((size_t)2 * H * N * 128) + base0) : S;

 int has_pred = (start != 0) || (carry != 0);
 if (has_pred) {
  if (use_rmin && carry != 0 && start == 0) {
   if (active) {
    __global const int* r_ptr = rolling + (size_t)line * 128;
    q0 = vload4(sl, r_ptr); q1 = vload4(sl + 8, r_ptr); q2 = vload4(sl + 16, r_ptr); q3 = vload4(sl + 24, r_ptr);
    m = rollingMin[line];
    int sent = m + p2mp1;
    lh0 = (sl > 0) ? r_ptr[d0 - 1] : sent; rh0 = r_ptr[d0 + 4];
    lh1 = r_ptr[32 + d0 - 1]; rh1 = r_ptr[32 + d0 + 4];
    lh2 = r_ptr[64 + d0 - 1]; rh2 = r_ptr[64 + d0 + 4];
    lh3 = r_ptr[96 + d0 - 1]; rh3 = (sl + 1 < 8) ? r_ptr[96 + d0 + 4] : sent;
   }
  } else {
   if (active) {
    __global const int* r_ptr = rolling + (size_t)line * 128;
    q0 = vload4(sl, r_ptr); q1 = vload4(sl + 8, r_ptr); q2 = vload4(sl + 16, r_ptr); q3 = vload4(sl + 24, r_ptr);
    rmin = hmin_i4(min(min(q0, q1), min(q2, q3)));
   }
   halo_L[0][v0] = q0.s0; halo_R[0][v0] = q0.s3; halo_L[0][v1] = q1.s0; halo_R[0][v1] = q1.s3;
   halo_L[0][v2] = q2.s0; halo_R[0][v2] = q2.s3; halo_L[0][v3] = q3.s0; halo_R[0][v3] = q3.s3;
   red[0][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_i32(&red[0][sg_base], 8);
   int sent = m + p2mp1;
   lh0 = (sl > 0) ? halo_R[0][v0 - 1] : sent; rh0 = halo_L[0][v0 + 1];
   lh1 = halo_R[0][v1 - 1]; rh1 = halo_L[0][v1 + 1];
   lh2 = halo_R[0][v2 - 1]; rh2 = halo_L[0][v2 + 1];
   lh3 = halo_R[0][v3 - 1]; rh3 = (sl + 1 < 8) ? halo_L[0][v3 + 1] : sent;
   slot = 1;
  }
 }

 for (int pos = start; pos < stop; ++pos) {
  int4 s0 = (int4)(0), s1 = (int4)(0), s2 = (int4)(0), s3 = (int4)(0);
  uint lkey = 0xFFFFFFFFu;
  if (active) {
   if (pos == 0 && !carry) {
    q0 = vload4(sl, c_ptr); q1 = vload4(sl + 8, c_ptr); q2 = vload4(sl + 16, c_ptr); q3 = vload4(sl + 24, c_ptr);
   } else {
    int4 vm = (int4)(m), vp2 = (int4)(m + p2);
    q0 = vload4(sl, c_ptr) + (min(min(q0, vp2), min((int4)(lh0, q0.s0, q0.s1, q0.s2) + vp1, (int4)(q0.s1, q0.s2, q0.s3, rh0) + vp1)) - vm);
    q1 = vload4(sl + 8, c_ptr) + (min(min(q1, vp2), min((int4)(lh1, q1.s0, q1.s1, q1.s2) + vp1, (int4)(q1.s1, q1.s2, q1.s3, rh1) + vp1)) - vm);
    q2 = vload4(sl + 16, c_ptr) + (min(min(q2, vp2), min((int4)(lh2, q2.s0, q2.s1, q2.s2) + vp1, (int4)(q2.s1, q2.s2, q2.s3, rh2) + vp1)) - vm);
    q3 = vload4(sl + 24, c_ptr) + (min(min(q3, vp2), min((int4)(lh3, q3.s0, q3.s1, q3.s2) + vp1, (int4)(q3.s1, q3.s2, q3.s3, rh3) + vp1)) - vm);
   }
   s0 = vload4(sl, s_ptr) + q0; s1 = vload4(sl + 8, s_ptr) + q1;
   s2 = vload4(sl + 16, s_ptr) + q2; s3 = vload4(sl + 24, s_ptr) + q3;
   if (debug) {
    vstore4(s0, sl, s_ptr); vstore4(s1, sl + 8, s_ptr); vstore4(s2, sl + 16, s_ptr); vstore4(s3, sl + 24, s_ptr);
    vstore4(q0, sl, dbg_ptr); vstore4(q1, sl + 8, dbg_ptr); vstore4(q2, sl + 16, dbg_ptr); vstore4(q3, sl + 24, dbg_ptr);
   }
   rmin = hmin_i4(min(min(q0, q1), min(q2, q3)));
   uint4 k0 = (convert_uint4(s0) << 8) | uidx0, k1 = (convert_uint4(s1) << 8) | uidx1;
   uint4 k2 = (convert_uint4(s2) << 8) | uidx2, k3 = (convert_uint4(s3) << 8) | uidx3;
   lkey = hmin_u4(min(min(k0, k1), min(k2, k3)));
   if ((flags & 2) && (pos + 1 < stop) && sl == 0) prefetch(c_ptr + step_elems, 128);
  }
  int need_sgm_bar = (pos + 1 < stop) || debug || need_save_min;
  wkey_sh[slot][lid] = lkey;
  if (need_sgm_bar) {
   halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s3; halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s3;
   halo_L[slot][v2] = q2.s0; halo_R[slot][v2] = q2.s3; halo_L[slot][v3] = q3.s0; halo_R[slot][v3] = q3.s3;
   red[slot][lid] = rmin;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  uint best_key = red_sub_u32(&wkey_sh[slot][sg_base], 8);
  int best = (int)(best_key & 255u), mc = (int)(best_key >> 8);
  if (need_sgm_bar) {
   m = red_sub_i32(&red[slot][sg_base], 8);
   int sent = m + p2mp1;
   lh0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; rh0 = halo_L[slot][v0 + 1];
   lh1 = halo_R[slot][v1 - 1]; rh1 = halo_L[slot][v1 + 1];
   lh2 = halo_R[slot][v2 - 1]; rh2 = halo_L[slot][v2 + 1];
   lh3 = halo_R[slot][v3 - 1]; rh3 = (sl + 1 < 8) ? halo_L[slot][v3 + 1] : sent;
   if (debug && active && sl == 0) debugMin[(size_t)2 * H * N + (size_t)pos * N + line] = m;
  }
  slot ^= 1;

  if (active) {
   __global int* g_ptr = grpOut + ((size_t)pos * N + (size_t)line) * 16;
   int4 b_lo = (int4)(best - 1), b_hi = (int4)(best + 1);
   int4 c0 = select(inf4, s0, (idx0 < b_lo) | (idx0 > b_hi));
   int4 c1 = select(inf4, s1, (idx1 < b_lo) | (idx1 > b_hi));
   int4 c2 = select(inf4, s2, (idx2 < b_lo) | (idx2 > b_hi));
   int4 c3 = select(inf4, s3, (idx3 < b_lo) | (idx3 > b_hi));
   g_ptr[sl] = hmin_i4(min(min(c0, c1), min(c2, c3)));
   if (sl == 0) { g_ptr[8] = mc; g_ptr[9] = best; }
   if (best > 0 && best + 1 < 128) {
    int dm1 = best - 1, dp1 = best + 1;
    int cm = dm1 >> 2, cp = dp1 >> 2;
    if (cm == sl) g_ptr[10] = hmin_i4(select(inf4, s0, idx0 == (int4)(dm1)));
    else if (cm == sl + 8) g_ptr[10] = hmin_i4(select(inf4, s1, idx1 == (int4)(dm1)));
    else if (cm == sl + 16) g_ptr[10] = hmin_i4(select(inf4, s2, idx2 == (int4)(dm1)));
    else if (cm == sl + 24) g_ptr[10] = hmin_i4(select(inf4, s3, idx3 == (int4)(dm1)));
    if (cp == sl) g_ptr[11] = hmin_i4(select(inf4, s0, idx0 == (int4)(dp1)));
    else if (cp == sl + 8) g_ptr[11] = hmin_i4(select(inf4, s1, idx1 == (int4)(dp1)));
    else if (cp == sl + 16) g_ptr[11] = hmin_i4(select(inf4, s2, idx2 == (int4)(dp1)));
    else if (cp == sl + 24) g_ptr[11] = hmin_i4(select(inf4, s3, idx3 == (int4)(dp1)));
   }
  }
  c_ptr += step_elems; s_ptr += step_elems; if (debug) dbg_ptr += step_elems;
 }
 if (save_rolling && active) {
  __global int* r_ptr = rolling + (size_t)line * 128;
  vstore4(q0, sl, r_ptr); vstore4(q1, sl + 8, r_ptr); vstore4(q2, sl + 16, r_ptr); vstore4(q3, sl + 24, r_ptr);
  if (use_rmin && sl == 0) rollingMin[line] = m;
 }
}

__kernel void wta_slim16(
 __global const ushort* grpIn, __global short* out, __global short* rawOut,
 int W, int N, int x0, int mind, int uniqueness, int tileRows, int rowBase, int diag_wta, int grp_lanes) {
 size_t p = get_global_id(0);
 if (p >= (size_t)tileRows * W) return;
 int y = (int)(p / (size_t)W), x = (int)(p - (size_t)y * W);
 short invalid = (short)((mind - 1) * 16), raw = invalid, v = invalid;
 if (x >= x0 && x < x0 + N) {
  int col = x - x0;
  if (grp_lanes == 16) {
   __global const ushort* g = grpIn + ((size_t)y * N + (size_t)col) * 24;
   uint8 c0 = convert_uint8(vload8(0, g)), c1 = convert_uint8(vload8(1, g));
   uint ucomp = hmin_u8(min(c0, c1));
   int competitor = (ucomp == 65535u) ? 2147483647 : (int)ucomp;
   ushort4 meta = vload4(4, g);
   int mc = (int)meta.x, best = (int)meta.y;
   raw = (short)((best + mind) * 16);
   if (competitor == 2147483647 || competitor * (100 - uniqueness) >= mc * 100) {
    int sub = 0;
    if (best > 0 && best + 1 < 128) {
     int a = (int)meta.z, b = (int)meta.w;
     int den = max(1, a + b - 2 * mc);
     sub = clamp((a - b) * 8 / den, -8, 8);
    }
    v = (short)(raw + sub);
   }
  } else {
   __global const ushort* g = grpIn + ((size_t)y * N + (size_t)col) * 16;
   ushort16 r = vload16(0, g);
   uint ucomp = hmin_u8(convert_uint8(r.lo));
   int competitor = (ucomp == 65535u) ? 2147483647 : (int)ucomp;
   int mc = (int)r.s8, best = (int)r.s9;
   raw = (short)((best + mind) * 16);
   if (competitor == 2147483647 || competitor * (100 - uniqueness) >= mc * 100) {
    int sub = 0;
    if (best > 0 && best + 1 < 128) {
     int a = (int)r.sa, b = (int)r.sb;
     int den = max(1, a + b - 2 * mc);
     sub = clamp((a - b) * 8 / den, -8, 8);
    }
    v = (short)(raw + sub);
   }
  }
 }
 size_t out_idx = (size_t)(rowBase + y) * W + (size_t)x;
 out[out_idx] = v;
 if (diag_wta) rawOut[out_idx] = raw;
}

__kernel void wta_slim32(
 __global const int* grpIn, __global short* out, __global short* rawOut,
 int W, int N, int x0, int mind, int uniqueness, int tileRows, int rowBase, int diag_wta, int grp_lanes) {
 (void)grp_lanes;
 size_t p = get_global_id(0);
 if (p >= (size_t)tileRows * W) return;
 int y = (int)(p / (size_t)W), x = (int)(p - (size_t)y * W);
 short invalid = (short)((mind - 1) * 16), raw = invalid, v = invalid;
 if (x >= x0 && x < x0 + N) {
  int col = x - x0;
  __global const int* g = grpIn + ((size_t)y * N + (size_t)col) * 16;
  int competitor = hmin_i8(vload8(0, g));
  int4 meta = vload4(2, g);
  int mc = meta.x, best = meta.y;
  raw = (short)((best + mind) * 16);
  if (competitor == 2147483647 || competitor * (100 - uniqueness) >= mc * 100) {
   int sub = 0;
   if (best > 0 && best + 1 < 128) {
    int a = meta.z, b = meta.w;
    int den = max(1, a + b - 2 * mc);
    sub = clamp((a - b) * 8 / den, -8, 8);
   }
   v = (short)(raw + sub);
  }
 }
 size_t out_idx = (size_t)(rowBase + y) * W + (size_t)x;
 out[out_idx] = v;
 if (diag_wta) rawOut[out_idx] = raw;
}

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

// N4 G1: Strict port of V2.9 N (local score cache for direct leader subpixel neighbor reads).
// Requires sub_wg=8 and wg<=16 (at most 2 subgroups per workgroup); host dispatch enforces this.
__kernel void path_ud_wta8_16_n(
 __global const short* C, __global short* S, __global short* rolling, __global int* rollingMin,
 __global short* out, __global short* rawOut, __global short* debugL, __global int* debugMin,
 int W, int N, int H, int x0_col, int mind, int uniqueness, int rowBase,
 int start, int stop, int p1, int p2, int debug, int diag_wta, int carry, int save_rolling, int use_rmin, int flags) {
 if (start >= stop || N <= 0) return;
 int lid = (int)get_local_id(0), wg = (int)get_local_size(0);
 int sl = lid & 7, sg_id = lid >> 3, sg_base = sg_id << 3;
 int v0 = (sg_id << 4) + sl, v1 = v0 + 8;
 int line = (int)get_group_id(0) * (wg >> 3) + sg_id;
 int active = (line < N);
 int need_save_min = (save_rolling && use_rmin);
 __local short halo_L[2][256]; __local short halo_R[2][256]; __local short red[2][128];
 __local uint wkey_sh[128]; __local int wcomp_sh[128]; __local short score[2][128];
 short8 q0 = (short8)(0), q1 = (short8)(0), nc0 = (short8)(0), nc1 = (short8)(0);
 short m = 0, left_h0 = 0, right_h0 = 0, left_h1 = 0, right_h1 = 0, rmin = 0;
 short vp1s = (short)p1, p2mp1 = (short)(p2 - p1), p2s = (short)p2;
 short8 vp1 = (short8)(vp1s);
 const int8 d_off = (int8)(0, 1, 2, 3, 4, 5, 6, 7), inf8 = (int8)(2147483647);
 int d0 = sl << 3, d1 = 64 + d0;
 int8 idx0 = (int8)(d0) + d_off, idx1 = (int8)(d1) + d_off;
 uint8 uidx0 = as_uint8(idx0), uidx1 = as_uint8(idx1);
 int slot = 0;
 ptrdiff_t step_elems = (ptrdiff_t)N * 128;
 int safe_line = active ? line : 0;
 size_t base0 = ((size_t)start * N + safe_line) * 128;
 __global const short* c_ptr = C + base0;
 __global short* s_ptr = S + base0;
 __global short* dbg_ptr = debug ? (debugL + ((size_t)2 * H * N * 128) + base0) : S;

 int has_pred = (start != 0) || (carry != 0);
 if (has_pred) {
  if (use_rmin && carry != 0 && start == 0) {
   if (active) {
    __global const short* r_ptr = rolling + (size_t)line * 128;
    q0 = vload8(sl, r_ptr); q1 = vload8(sl + 8, r_ptr);
    m = (short)rollingMin[line];
    short sent = m + p2mp1;
    left_h0 = (sl > 0) ? r_ptr[d0 - 1] : sent; right_h0 = r_ptr[d0 + 8];
    left_h1 = r_ptr[d1 - 1]; right_h1 = (sl + 1 < 8) ? r_ptr[d1 + 8] : sent;
   }
  } else {
   if (active) {
    __global const short* r_ptr = rolling + (size_t)line * 128;
    q0 = vload8(sl, r_ptr); q1 = vload8(sl + 8, r_ptr);
    rmin = hmin_s8(min(q0, q1));
   }
   halo_L[0][v0] = q0.s0; halo_R[0][v0] = q0.s7;
   halo_L[0][v1] = q1.s0; halo_R[0][v1] = q1.s7;
   red[0][lid] = rmin;
   barrier(CLK_LOCAL_MEM_FENCE);
   m = red_sub_s16(&red[0][sg_base], 8);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo_R[0][v0 - 1] : sent; right_h0 = halo_L[0][v0 + 1];
   left_h1 = halo_R[0][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[0][v1 + 1] : sent;
   slot = 1;
  }
 }
 if ((flags & 4) && active) { nc0 = vload8(sl, c_ptr); nc1 = vload8(sl + 8, c_ptr); }

 for (int pos = start; pos < stop; ++pos) {
  short8 s0 = (short8)(0), s1 = (short8)(0);
  uint lkey = 0xFFFFFFFFu;
  if (active) {
   short8 c0_in = (flags & 4) ? nc0 : vload8(sl, c_ptr);
   short8 c1_in = (flags & 4) ? nc1 : vload8(sl + 8, c_ptr);
   if (pos == 0 && !carry) {
    q0 = c0_in; q1 = c1_in;
   } else {
    short8 vm = (short8)(m), vp2 = (short8)((short)(m + p2s));
    short8 pm0 = (short8)(left_h0, q0.s0, q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6);
    short8 pp0 = (short8)(q0.s1, q0.s2, q0.s3, q0.s4, q0.s5, q0.s6, q0.s7, right_h0);
    q0 = c0_in + (min(min(q0, vp2), min(pm0 + vp1, pp0 + vp1)) - vm);
    short8 pm1 = (short8)(left_h1, q1.s0, q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6);
    short8 pp1 = (short8)(q1.s1, q1.s2, q1.s3, q1.s4, q1.s5, q1.s6, q1.s7, right_h1);
    q1 = c1_in + (min(min(q1, vp2), min(pm1 + vp1, pp1 + vp1)) - vm);
   }
   s0 = vload8(sl, s_ptr) + q0;
   s1 = vload8(sl + 8, s_ptr) + q1;
   if (debug) {
    vstore8(s0, sl, s_ptr); vstore8(s1, sl + 8, s_ptr);
    vstore8(q0, sl, dbg_ptr); vstore8(q1, sl + 8, dbg_ptr);
   }
   rmin = hmin_s8(min(q0, q1));
   uint8 k0 = (convert_uint8(convert_int8(s0)) << 8) | uidx0;
   uint8 k1 = (convert_uint8(convert_int8(s1)) << 8) | uidx1;
   lkey = hmin_u8(min(k0, k1));
   if ((flags & 4) && (pos + 1 < stop)) { nc0 = vload8(sl, c_ptr + step_elems); nc1 = vload8(sl + 8, c_ptr + step_elems); }
   if ((flags & 2) && (pos + 1 < stop) && sl == 0) prefetch(c_ptr + step_elems, 128);
  }
  int need_sgm_bar = (pos + 1 < stop) || debug || need_save_min;
  // Barrier 1 publishes all 128 scores; barrier 2 protects leader neighbor reads before next row overwrites.
  vstore8(s0, sl, score[sg_id]);
  vstore8(s1, sl + 8, score[sg_id]);
  wkey_sh[lid] = lkey;
  if (need_sgm_bar) {
   halo_L[slot][v0] = q0.s0; halo_R[slot][v0] = q0.s7;
   halo_L[slot][v1] = q1.s0; halo_R[slot][v1] = q1.s7;
   red[slot][lid] = rmin;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  uint best_key = red_sub_u32(&wkey_sh[sg_base], 8);
  int best = (int)(best_key & 255u), mc = (int)(best_key >> 8);
  if (need_sgm_bar) {
   m = red_sub_s16(&red[slot][sg_base], 8);
   short sent = m + p2mp1;
   left_h0 = (sl > 0) ? halo_R[slot][v0 - 1] : sent; right_h0 = halo_L[slot][v0 + 1];
   left_h1 = halo_R[slot][v1 - 1]; right_h1 = (sl + 1 < 8) ? halo_L[slot][v1 + 1] : sent;
   if (debug && active && sl == 0) debugMin[(size_t)2 * H * N + (size_t)pos * N + line] = (int)m;
   slot ^= 1;
  }

  int lcomp = 2147483647;
  int a = 0, b = 0;
  if (active) {
   int8 b_lo = (int8)(best - 1), b_hi = (int8)(best + 1);
   int8 s0i = convert_int8(s0), s1i = convert_int8(s1);
   int8 c0_cand = select(inf8, s0i, (idx0 < b_lo) | (idx0 > b_hi));
   int8 c1_cand = select(inf8, s1i, (idx1 < b_lo) | (idx1 > b_hi));
   lcomp = hmin_i8(min(c0_cand, c1_cand));
   if (sl == 0 && best > 0 && best < 127) {
    a = (int)score[sg_id][best - 1];
    b = (int)score[sg_id][best + 1];
   }
  }
  wcomp_sh[lid] = lcomp;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (active && sl == 0) {
   int competitor = red_sub_i32(&wcomp_sh[sg_base], 8);
   short invalid = (short)((mind - 1) * 16);
   short raw = (short)((best + mind) * 16);
   short v = invalid;
   if (competitor == 2147483647 || competitor * (100 - uniqueness) >= mc * 100) {
    int sub = 0;
    if (best > 0 && best + 1 < 128) {
     int den = max(1, a + b - 2 * mc);
     sub = clamp((a - b) * 8 / den, -8, 8);
    }
    v = (short)(raw + sub);
   }
   size_t row_off = (size_t)(rowBase + pos) * W;
   size_t out_idx = row_off + (size_t)(x0_col + line);
   out[out_idx] = v;
   if (diag_wta) rawOut[out_idx] = raw;
   if ((flags & 8) && line < (W - N)) {
    size_t inv_idx = row_off + (size_t)((line < x0_col) ? line : (N + line));
    out[inv_idx] = invalid;
    if (diag_wta) rawOut[inv_idx] = invalid;
   }
  }
  c_ptr += step_elems; s_ptr += step_elems; if (debug) dbg_ptr += step_elems;
 }
 if (save_rolling && active) {
  __global short* r_ptr = rolling + (size_t)line * 128;
  vstore8(q0, sl, r_ptr); vstore8(q1, sl + 8, r_ptr);
  if (use_rmin && sl == 0) rollingMin[line] = (int)m;
 }
}
