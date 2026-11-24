// Packed (row, valid-x, disparity), disparity contiguous. Arithmetic is integer exact.
inline int dist(int v,int lo,int hi){return max(lo,v)-min(hi,v);}
inline uchar cost_at(__global const uchar*a,__global const uchar*b,int ai,int bi,int p){
 int iv=min(dist(a[ai],b[p+bi],b[2*p+bi]),dist(b[bi],a[p+ai],a[2*p+ai]));
 int gv=min(dist(a[3*p+ai],b[4*p+bi],b[5*p+bi]),dist(b[3*p+bi],a[4*p+ai],a[5*p+ai]));
 return (uchar)(gv+iv/4);
}
__kernel void bt(__global const uchar*a,__global const uchar*b,__global uchar*out,
 int W,int H,int N,int D,int x0,int mind,int y0,int rows,int radius,int chunk){
 size_t gid=get_global_id(0);int groups=(D+chunk-1)/chunk;
 size_t pix=gid/groups;int start=(gid%groups)*chunk;
 if(pix>=(size_t)rows*N)return;
 int yy=(int)(pix/N),x=(int)(pix%N)+x0;
 int y=clamp(y0-radius+yy,0,H-1),ai=y*W+x,bi=y*W+W-1-x+mind;
 for(int d=start;d<min(D,start+chunk);++d)out[pix*D+d]=cost_at(a,b,ai,bi+d,W*H);
}
__kernel void box_h(__global const uchar*raw,__global ushort*out,int N,int D,int rows,int radius){
 size_t i=get_global_id(0);if(i>=(size_t)rows*N*D)return;
 int d=i%D,x=(i/D)%N;size_t base=(i/(N*D))*N*D;int sum=0;
 for(int dx=-radius;dx<=radius;++dx)sum+=(int)raw[base+clamp(x+dx,0,N-1)*D+d];
 out[i]=(ushort)sum;
}
__kernel void box_v(__global const ushort*h,__global uchar*out,int N,int D,int rows,int radius,int compact){
 size_t i=get_global_id(0);if(i>=(size_t)rows*N*D)return;
 int sum=0;for(int dy=0;dy<2*radius+1;++dy)sum+=(int)h[i+(size_t)dy*N*D];if(compact)((__global ushort*)out)[i]=(ushort)sum;else((__global int*)out)[i]=sum;
}
