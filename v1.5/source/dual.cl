#ifdef ENABLE_V2
__kernel void path_ud_wta8_v2(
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
 const int8 d_off = (int8)(0, 1, 2, 3, 4, 5, 6, 7);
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
   // Only a lane whose minimum was excluded needs another reduction.
   lcomp = (int)(lkey >> 8);
   if (abs((int)(lkey & 255u) - best) <= 1u) {
    short8 keep0 = convert_short8(abs(idx0 - best) > 1u);
    short8 keep1 = convert_short8(abs(idx1 - best) > 1u);
    lcomp = hmin_s8(min(select((short8)(32767), s0, keep0),
                        select((short8)(32767), s1, keep1)));
   }
   // Each owner writes exactly one value per requested neighbor.
   if (best > 0 && best < 127) {
    int a = best - 1, b = best + 1;
    if (((a >> 3) & 7) == sl) sub_ab[sg_id][0] = (a < 64 ? s0 : s1)[a & 7];
    if (((b >> 3) & 7) == sl) sub_ab[sg_id][1] = (b < 64 ? s0 : s1)[b & 7];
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
#endif

#ifdef ENABLE_PAIR
// C0 only. x is a real right coordinate, j is its local disparity index.
// Natural feature planes, reverse=1 in bt_sample already subtracts j.
inline int reusable(int x, int j, int W) {
 int xl=x+128-j;
 return j>0 && x>=2 && x<W-130 && xl>=129 && xl<W-2;
}
// 16 x 16 skew tile. For fixed k, x=(k+t) mod 16, j=j0+t,
// hence xL=x+128-j is constant on either side of the wrap.
// The local permutation turns those two contiguous reads into contiguous stores.
__kernel void pair_gather(__global const short *left, __global short *right,
                          int W,int rows,__global uint *counts,int base) {
 __local short stage[16][16];
 int n=W-128,blocks=(n+15)/16;
 size_t group=get_group_id(0);
 int y=group/(8*blocks),x0=((group/8)%blocks)*16;
 int t=get_local_id(0)%16,k=get_local_id(0)/16,j=(group%8)*16+t;
 int u=(k+t)&15,x=x0+u;
 stage[u][t]=reusable(x,j,W)?left[((size_t)y*(n+1)+x+128-j-127)*128+128-j]:0;
 barrier(CLK_LOCAL_MEM_FENCE);
 x=x0+k;
 if(x>=n)return;
 int copy=reusable(x,j,W);
 size_t col=(size_t)x*128+j;
 if(copy)right[(size_t)y*n*128+col]=stage[k][t];
 // Audit only. The domain is independent of y. One writer per column per tile.
 if(counts && y==0)counts[col]=(base?counts[col]:0)+(copy?rows:0);
}
// The complement only. Slide vertically so one new horizontal sum suffices per row.
__kernel void pair_patch(__global const uchar *right, __global const uchar *left,
                         __global short *dst,int W,int H,int base,int rows,__global uint *counts) {
 size_t i=get_global_id(0);
 int n=W-128,x=i/128,j=i%128;
 if(x>=n)return;
 int patch=!reusable(x,j,W);
 if(counts){
  size_t q=(size_t)n*128+i;
  counts[q]=(base?counts[q]:0)+(patch?rows:0);
 }
 if(!patch)return;
 uint samples=0;
 int h0=0,h1=0,h2=0,h3=0;
 for(int t=-2;t<rows+2;t++){
  int y=clamp(base+t,0,H-1),h=0;
  for(int k=-2;k<=2;k++){
   ++samples;
   h+=bt_sample(right,left,W,H,0,-128,y,clamp(x+k,0,n-1),j,1);
  }
  if(t>=2)dst[(size_t)(t-2)*n*128+i]=(short)(h0+h1+h2+h3+h);
  h0=h1;h1=h2;h2=h3;h3=h;
 }
 if(counts)atomic_add(counts+2*n*128,samples);
}
#endif

#ifdef ENABLE_PAIR
// Each work item handles one segment on one extended row. The left S
// scratch can be overwritten after the left paths and halo save.
__kernel void pair_patch_v2(__global const uchar *right, __global const uchar *left,
 __global ushort *tmp,int W,int H,int base,int rows,__global uint *counts,
 __global const int2 *segments,int ns) {
 int id=get_global_id(0), row=id/ns;
 if(row>=rows+4)return;
 int2 s=segments[id%ns];
 int n=W-128,y=clamp(base+row-2,0,H-1),x=s.x/128,j=s.x%128;
 int a=0,b=0,c=0,d=0,e=0,sum=0,samples=0;
 for(int t=0;t<s.y+4;++t){
  int v=bt_sample(right,left,W,H,0,-128,y,clamp(x+t-2,0,n-1),j,1);
  ++samples;
  sum+=v-a; a=b;b=c;c=d;d=e;e=v;
  if(t>=4)tmp[(size_t)row*n*128+s.x+(t-4)*128]=(ushort)sum;
 }
 if(counts)atomic_add(counts+2*n*128,(uint)samples);
}
__kernel void pair_patch_v2_vertical(__global const ushort *tmp,__global short *dst,
 int stride,int rows,__global uint *counts,__global const int *columns,int nc) {
 int id=get_global_id(0);
 if(id>=nc)return;
 int col=columns[id];
 int a=0,b=0,c=0,d=0;
 for(int t=0;t<rows+4;++t){
  int v=tmp[(size_t)t*stride+col];
  if(t>=4){
   dst[(size_t)(t-4)*stride+col]=(short)(a+b+c+d+v);
   if(counts)atomic_inc(counts+stride+col);
  }
  a=b;b=c;c=d;d=v;
 }
}
#endif
