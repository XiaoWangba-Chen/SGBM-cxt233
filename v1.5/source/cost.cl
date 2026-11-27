// Packed (row, valid-x, disparity), disparity contiguous. Arithmetic is integer exact.
inline int dist(int v,int lo,int hi){return max(lo,v)-min(hi,v);}
inline uchar cost_at(__global const uchar*a,__global const uchar*b,int ai,int bi,int p){
 int iv=min(dist(a[ai],b[p+bi],b[2*p+bi]),dist(b[bi],a[p+ai],a[2*p+ai]));
 int gv=min(dist(a[3*p+ai],b[4*p+bi],b[5*p+bi]),dist(b[3*p+bi],a[4*p+ai],a[5*p+ai]));
 return (uchar)(gv+iv/4);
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
__kernel void box_v(__global const ushort*h,__global uchar*out,int N,int D,int rows,int radius,int compact){
 size_t i=get_global_id(0);if(i>=(size_t)rows*N*D)return;
 int sum=0;for(int dy=0;dy<2*radius+1;++dy)sum+=(int)h[i+(size_t)dy*N*D];if(compact)((__global ushort*)out)[i]=(ushort)sum;else((__global int*)out)[i]=sum;
}
