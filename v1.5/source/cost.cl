// Packed (row, valid-x, disparity), disparity contiguous. Arithmetic is integer exact.
inline int dist(int v,int lo,int hi){return max(lo,v)-min(hi,v);}
inline uchar cost_at(__global const uchar*a,__global const uchar*b,int ai,int bi,int p){
 int iv=min(dist(a[ai],b[p+bi],b[2*p+bi]),dist(b[bi],a[p+ai],a[2*p+ai]));
 int gv=min(dist(a[3*p+ai],b[4*p+bi],b[5*p+bi]),dist(b[3*p+bi],a[4*p+ai],a[5*p+ai]));
 return (uchar)(gv+iv/4);
}
inline uchar bt_sample(__global const uchar*a,__global const uchar*b,int W,int H,int x0,int mind,int y,int x,int d,int reverse){
 int tx=x0+x,ai=y*W+tx,bi=y*W+(reverse?tx-mind:W-1-tx+mind);
 return cost_at(a,b,ai,bi+(reverse?-d:d),W*H);
}
// Exact CPU feature rule: clamped 3x3 Sobel-x integer expression; cap then offset.
// Planes: intensity center/low/high, gradient center/low/high. low/high are
// truncated integer interpolation bounds with C++ nonnegative division semantics.
__kernel void feature_center(__global const uchar*src,__global uchar*out,int W,int H,int cap){
 size_t i=get_global_id(0);if(i>=(size_t)W*H)return;int x=(int)(i%W),y=(int)(i/W);
 int xm=max(0,x-1),xp=min(W-1,x+1),ym=max(0,y-1),yp=min(H-1,y+1);
 int v=(int)src[i];
 int g=2*((int)src[(size_t)y*W+min(W-1,x+1)]-(int)src[(size_t)y*W+max(0,x-1)])+
       (int)src[(size_t)max(0,y-1)*W+min(W-1,x+1)]-(int)src[(size_t)max(0,y-1)*W+max(0,x-1)]+
       (int)src[(size_t)min(H-1,y+1)*W+min(W-1,x+1)]-(int)src[(size_t)min(H-1,y+1)*W+max(0,x-1)];
 int gv=clamp(g,-cap,cap)+cap;
 out[i]=(uchar)v;out[3*(size_t)W*H+i]=(uchar)gv;
}
__kernel void feature_bounds(__global uchar*features,int W,int H){
 size_t i=get_global_id(0);size_t pixels=(size_t)W*H;if(i>=pixels)return;
 int x=(int)(i%W),y=(int)(i/W);int v=features[i],g=features[3*pixels+i];
 int left=features[(size_t)y*W+max(0,x-1)],right=features[(size_t)y*W+min(W-1,x+1)];
 int gl=features[3*pixels+(size_t)y*W+max(0,x-1)],gr=features[3*pixels+(size_t)y*W+min(W-1,x+1)];
 int il=(v+left)/2,ih=(v+right)/2,bl=(g+gl)/2,bh=(g+gr)/2;
 features[pixels+i]=(uchar)min(v,min(il,ih));features[2*pixels+i]=(uchar)max(v,max(il,ih));
 features[4*pixels+i]=(uchar)min(g,min(bl,bh));features[5*pixels+i]=(uchar)max(g,max(bl,bh));
}
__kernel void bt(__global const uchar*a,__global const uchar*b,__global uchar*out,
 int W,int H,int N,int D,int x0,int mind,int y0,int rows,int radius,int chunk,int reverse){
 size_t gid=get_global_id(0);int groups=(D+chunk-1)/chunk;
 size_t pix=gid/groups;int start=(gid%groups)*chunk;
 if(pix>=(size_t)rows*N)return;
 int yy=(int)(pix/N),x=(int)(pix%N)+x0;
 int y=clamp(y0-radius+yy,0,H-1),ai=y*W+x,bi=y*W+(reverse?x-mind:W-1-x+mind);
 for(int d=start;d<min(D,start+chunk);++d)out[pix*D+d]=cost_at(a,b,ai,bi+(reverse?-d:d),W*H);
}

// Optional AI1 experiment: one work-item owns four adjacent disparities.
// D must be divisible by four.  The public raw volume remains uchar and keeps
// the existing pixel-major, disparity-contiguous layout.
inline short4 dist4(short4 v,short4 lo,short4 hi){return max(lo,v)-min(hi,v);}
inline uchar4 cost4(__global const uchar*a,__global const uchar*b,int ai,int bi,int p){
 short4 av=(short4)(a[ai]),al=(short4)(a[p+ai]),ah=(short4)(a[2*p+ai]);
 short4 ag=(short4)(a[3*p+ai]),agl=(short4)(a[4*p+ai]),agh=(short4)(a[5*p+ai]);
 short4 bv=convert_short4(vload4(0,b+bi));
 short4 bl=convert_short4(vload4(0,b+p+bi));
 short4 bh=convert_short4(vload4(0,b+2*p+bi));
 short4 bg=convert_short4(vload4(0,b+3*p+bi));
 short4 bgl=convert_short4(vload4(0,b+4*p+bi));
 short4 bgh=convert_short4(vload4(0,b+5*p+bi));
 short4 iv=min(dist4(av,bl,bh),dist4(bv,al,ah));
 short4 gv=min(dist4(ag,bgl,bgh),dist4(bg,agl,agh));
 return convert_uchar4(gv+iv/(short4)(4));
}
__kernel void bt_vec4(__global const uchar*a,__global const uchar*b,__global uchar*out,
 int W,int H,int N,int D,int x0,int mind,int y0,int rows,int radius,int reverse){
 size_t gid=get_global_id(0);size_t groups=(size_t)D/4;
 size_t pix=gid/groups;int start=(int)(gid%groups)*4;
 if(pix>=(size_t)rows*N)return;
 int yy=(int)(pix/N),x=(int)(pix%N)+x0;
 int y=clamp(y0-radius+yy,0,H-1),ai=y*W+x;
 int bi=y*W+(reverse?x-mind:W-1-x+mind);
 if(!reverse)vstore4(cost4(a,b,ai,bi+start,W*H),0,out+pix*D+start);
 else {
  // The reverse walk is not contiguous in the stored target layout; retain
  // the scalar reference path for it rather than changing the memory contract.
  for(int lane=0;lane<4;++lane)out[pix*D+start+lane]=cost_at(a,b,ai,bi-start-lane,W*H);
 }
}

// A2 prototype: compute one raw BT value for every horizontal neighbor and
// immediately accumulate the horizontal box sum. This removes the separate
// raw-volume write/read and one kernel launch, at the cost of K BT evaluations
// per output (the baseline evaluates each raw BT value once).
__kernel void bt_box_h_fused(__global const uchar*a,__global const uchar*b,
 __global ushort*out,int W,int H,int N,int D,int x0,int mind,int y0,int rows,
 int radius,int reverse,int dstRow){
 size_t i=get_global_id(0);if(i>=(size_t)rows*N*D)return;
 int d=(int)(i%D),x=(int)((i/D)%N),row=(int)(i/(N*D));
 int y=clamp(y0-radius+row,0,H-1),sum=0;size_t p=(size_t)W*H;
 for(int dx=-radius;dx<=radius;++dx){
  int xx=clamp(x+dx,0,N-1),tx=x0+xx,ai=y*W+tx;
  int bi=y*W+(reverse?tx-mind:W-1-tx+mind);
  sum+=(int)cost_at(a,b,ai,bi+(reverse?-d:d),p);
 }
 size_t dst=(size_t)(dstRow+row)*N*D+(size_t)x*D+d;out[dst]=(ushort)sum;
}
// A3 prototype: a work-group cooperatively computes an 8-pixel BT tile plus
// its K=5 halo into local memory, then emits the horizontal sums. WG must be
// 16 and radius 2; this trades a small local tile/barrier for no raw-volume IO.
__kernel void bt_box_h_local8(__global const uchar*a,__global const uchar*b,
 __global ushort*out,int W,int H,int N,int D,int x0,int mind,int y0,int rows,
 int radius,int reverse,int dstRow){
 int lane=(int)get_local_id(0),blockCount=(N+7)/8;size_t group=get_group_id(0);
 int d=(int)(group%D),xb=(int)((group/D)%blockCount),row=(int)(group/(D*blockCount));
 int xBase=xb*8,xEnd=min(N,xBase+8),y=clamp(y0-radius+row,0,H-1);
 __local uchar tile[16];int rawCount=8+2*radius;
 if(lane<rawCount){int xx=clamp(xBase+lane-radius,0,N-1);tile[lane]=bt_sample(a,b,W,H,x0,mind,y,xx,d,reverse);}else tile[lane]=0;
 barrier(CLK_LOCAL_MEM_FENCE);
 if(lane<8&&xBase+lane<N){int sum=0;for(int j=0;j<2*radius+1;++j)sum+=(int)tile[lane+j];
  size_t dst=(size_t)(dstRow+row)*N*D+(size_t)(xBase+lane)*D+d;out[dst]=(ushort)sum;}
}
// A4 prototype: one work-item owns a small x stripe and keeps a five-byte BT
// window in scalar private registers. Only stripe halos are recomputed: for
// xBlock=16 and K=5 this evaluates (16+4)/16=1.25 BT samples per output.
// This remains an opt-in prototype; source-level duplication is not a speedup.
__kernel void bt_box_h_register(__global const uchar*a,__global const uchar*b,
 __global ushort*out,int W,int H,int N,int D,int x0,int mind,int y0,int rows,
 int radius,int reverse,int dstRow,int xBlock){
 size_t gid=get_global_id(0);int groups=(N+xBlock-1)/xBlock;
 if(gid>=(size_t)rows*groups*D)return;
 int d=(int)(gid%D),xb=(int)((gid/D)%groups),row=(int)(gid/(D*groups));
 int x0b=xb*xBlock,xend=min(N,x0b+xBlock),y=clamp(y0-radius+row,0,H-1);
 uchar b0=bt_sample(a,b,W,H,x0,mind,y,clamp(x0b-radius,0,N-1),d,reverse);
 uchar b1=bt_sample(a,b,W,H,x0,mind,y,clamp(x0b-radius+1,0,N-1),d,reverse);
 uchar b2=bt_sample(a,b,W,H,x0,mind,y,clamp(x0b-radius+2,0,N-1),d,reverse);
 uchar b3=bt_sample(a,b,W,H,x0,mind,y,clamp(x0b-radius+3,0,N-1),d,reverse);
 uchar b4=bt_sample(a,b,W,H,x0,mind,y,clamp(x0b-radius+4,0,N-1),d,reverse);
 int sum=(int)b0+b1+b2+b3+b4;
 for(int x=x0b;x<xend;++x){size_t dst=(size_t)(dstRow+row)*N*D+(size_t)x*D+d;out[dst]=(ushort)sum;
  if(x+1<xend){uchar entering=bt_sample(a,b,W,H,x0,mind,y,clamp(x+radius+1,0,N-1),d,reverse);sum+=(int)entering-(int)b0;b0=b1;b1=b2;b2=b3;b3=b4;b4=entering;}}
}

// Optional Block experiment: vectorize the horizontal K-tap sum across four
// adjacent disparity planes, preserving the same ushort intermediate volume.
__kernel void box_h_vec4(__global const uchar*raw,__global ushort*out,int N,int D,int rows,int radius){
 size_t i=get_global_id(0);size_t groups=(size_t)D/4;
 if(i>=(size_t)rows*N*groups)return;
 int d=(int)(i%groups)*4;size_t pixel=i/groups;
 int x=(int)(pixel%N);size_t base=(pixel/N)*(size_t)N*D;
 ushort4 sum=(ushort4)(0);
 for(int dx=-radius;dx<=radius;++dx){
  int xx=clamp(x+dx,0,N-1);
  sum+=convert_ushort4(vload4(0,raw+base+(size_t)xx*D+d));
 }
 vstore4(sum,0,out+pixel*D+d);
}
__kernel void box_h(__global const uchar*raw,__global ushort*out,int N,int D,int rows,int radius){
 size_t i=get_global_id(0);if(i>=(size_t)rows*N*D)return;
 int d=i%D,x=(i/D)%N;size_t base=(i/(N*D))*N*D;int sum=0;
 for(int dx=-radius;dx<=radius;++dx)sum+=(int)raw[base+clamp(x+dx,0,N-1)*D+d];
 out[i]=(ushort)sum;
}
__kernel void box_h_stream(__global const uchar*raw,__global ushort*out,int N,int D,int rows,int radius,int dstRow){
 size_t i=get_global_id(0);if(i>=(size_t)rows*N*D)return;
 int d=i%D,x=(i/D)%N;size_t srcBase=(i/(N*D))*N*D;size_t dstBase=(size_t)(dstRow+i/(N*D))*N*D;int sum=0;
 for(int dx=-radius;dx<=radius;++dx)sum+=(int)raw[srcBase+clamp(x+dx,0,N-1)*D+d];
 out[dstBase+x*D+d]=(ushort)sum;
}
// Existing vec4 Block candidate adapted to the streaming ring address contract.
__kernel void box_h_stream_vec4(__global const uchar*raw,__global ushort*out,
 int N,int D,int rows,int radius,int dstRow){
 size_t i=get_global_id(0);size_t groups=(size_t)D/4;
 if(i>=(size_t)rows*N*groups)return;
 int d=(int)(i%groups)*4;size_t pixel=i/groups;int x=(int)(pixel%N),row=(int)(pixel/N);
 size_t srcBase=(size_t)row*N*D,dstBase=(size_t)(dstRow+row)*N*D;ushort4 sum=(ushort4)(0);
 for(int dx=-radius;dx<=radius;++dx){int xx=clamp(x+dx,0,N-1);sum+=convert_ushort4(vload4(0,raw+srcBase+(size_t)xx*D+d));}
 vstore4(sum,0,out+dstBase+(size_t)x*D+d);
}
// Short per-work-item horizontal scans for the streaming ring path. A work-item
// owns one (row, disparity, x-block), initializes the clamped window once, then
// advances by subtracting the leaving byte and adding the entering byte.
// D remains the contiguous work-item dimension and output layout is unchanged.
__kernel void box_h_stream_slide(__global const uchar*raw,__global ushort*out,
 int N,int D,int rows,int radius,int dstRow,int xBlock){
 size_t gid=get_global_id(0);int groups=(N+xBlock-1)/xBlock;
 if(gid>=(size_t)rows*groups*D)return;
 int d=(int)(gid%D),xb=(int)((gid/D)%groups),row=(int)(gid/(D*groups));
 int x0=xb*xBlock,xend=min(N,x0+xBlock);size_t srcBase=(size_t)row*N*D;
 size_t dstBase=(size_t)(dstRow+row)*N*D;int sum=0;
 for(int dx=-radius;dx<=radius;++dx)
  sum+=(int)raw[srcBase+(size_t)clamp(x0+dx,0,N-1)*D+d];
 for(int x=x0;x<xend;++x){
  out[dstBase+(size_t)x*D+d]=(ushort)sum;
  if(x+1<xend){
   sum-=(int)raw[srcBase+(size_t)clamp(x-radius,0,N-1)*D+d];
   sum+=(int)raw[srcBase+(size_t)clamp(x+radius+1,0,N-1)*D+d];
  }
 }
}
__kernel void box_v(__global const ushort*h,__global uchar*out,int N,int D,int rows,int radius,int compact){
 size_t i=get_global_id(0);if(i>=(size_t)rows*N*D)return;
 int sum=0;for(int dy=0;dy<2*radius+1;++dy)sum+=(int)h[i+(size_t)dy*N*D];if(compact)((__global ushort*)out)[i]=(ushort)sum;else((__global int*)out)[i]=sum;
}
// Streaming vertical rolling sum. Each work-item owns one (x,d,y-block),
// initializes one K-row sum, then advances through a short y stripe.
__kernel void box_v_stream_slide(__global const ushort*h,__global uchar*out,
 int N,int D,int rows,int radius,int yBlock,int compact){
 size_t gid=get_global_id(0);int groups=(rows+yBlock-1)/yBlock;
 if(gid>=(size_t)groups*N*D)return;
 int d=(int)(gid%D),x=(int)((gid/D)%N),yb=(int)(gid/(D*N));
 int y0=yb*yBlock,yend=min(rows,y0+yBlock),K=2*radius+1,sum=0;
 size_t column=(size_t)x*D+d;
 for(int dy=0;dy<K;++dy)sum+=(int)h[(size_t)(y0+dy)*N*D+column];
 for(int y=y0;y<yend;++y){size_t i=(size_t)y*N*D+column;
  if(compact)((__global ushort*)out)[i]=(ushort)sum;else((__global int*)out)[i]=sum;
  if(y+1<yend){sum-=(int)h[(size_t)y*N*D+column];sum+=(int)h[(size_t)(y+K)*N*D+column];}
 }
}
// N5 G2: aligned ushort4 vertical sliding window with 5-row register window.
// Requires compact==1, radius==2, (D%4)==0, yBlock>=1.
// Alignment: clCreateBuffer base >=128B; row stride N*D4 is exact in ushort4 units.
// Overflow safety: K=5, max horizontal sum <= 5*189=945, max vertical sum <= 4725 <= 65535;
// sum >= r0 so sum - r0 never underflows unsigned short.
__kernel void box_v_stream_slide_vec4(__global const ushort4*h,__global ushort4*out,
 int N,int D4,int rows,int yBlock){
 size_t gid=get_global_id(0);int groups=(rows+yBlock-1)/yBlock;
 size_t nd4=(size_t)N*(size_t)D4;
 if(gid>=(size_t)groups*nd4)return;
 size_t col=gid%nd4;int yb=(int)(gid/nd4);
 int y0=yb*yBlock,yend=min(rows,y0+yBlock);
 size_t idx=(size_t)y0*nd4+col;
 ushort4 r0=h[idx];idx+=nd4;
 ushort4 r1=h[idx];idx+=nd4;
 ushort4 r2=h[idx];idx+=nd4;
 ushort4 r3=h[idx];idx+=nd4;
 ushort4 r4=h[idx];idx+=nd4;
 ushort4 sum=r0+r1+r2+r3+r4;
 size_t out_idx=(size_t)y0*nd4+col;
 out[out_idx]=sum;
 for(int y=y0+1;y<yend;++y){
  ushort4 entering=h[idx];idx+=nd4;
  sum=sum-r0+entering;
  r0=r1;r1=r2;r2=r3;r3=r4;r4=entering;
  out_idx+=nd4;
  out[out_idx]=sum;
 }
}
