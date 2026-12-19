#pragma once
#ifndef SGM_OPT_ARGMIN
#define SGM_OPT_ARGMIN 1
#endif
#ifndef SGM_OPT_CACHE_MIN
#define SGM_OPT_CACHE_MIN 0
#endif
#ifndef SGM_OPT_FUSE
#define SGM_OPT_FUSE 0
#endif
#ifndef SGM_OPT_SHARED_FEATURES
#define SGM_OPT_SHARED_FEATURES 0
#endif
#ifndef SGM_OPT_WINDOW
#define SGM_OPT_WINDOW 0
#endif

#ifndef SGM_AVX_PATH
#define SGM_AVX_PATH 1
#endif
#ifndef SGM_AVX_WINDOW
#define SGM_AVX_WINDOW 1
#endif
#ifndef SGM_AVX_SELECT
#define SGM_AVX_SELECT 1
#endif
#ifndef SGM_AVX_SHIFT
#define SGM_AVX_SHIFT 0
#endif
#ifndef SGM_RING16
#define SGM_RING16 0
#endif
#ifndef SGM_PATH3
#define SGM_PATH3 0
#endif
#ifndef SGM_FINAL_ARGMIN
#define SGM_FINAL_ARGMIN 0
#endif
#ifndef SGM_WINDOW_EDGES
#define SGM_WINDOW_EDGES 0
#endif
#ifndef SGM_WINDOW_REUSE
#define SGM_WINDOW_REUSE 0
#endif
#ifndef SGM_AVX_FULL_BOUNDARY
#define SGM_AVX_FULL_BOUNDARY 1
#endif
#ifndef SGM_AVX_ROW
#define SGM_AVX_ROW 0
#endif
#ifndef SGM_AVX_ARGMIN16
#define SGM_AVX_ARGMIN16 0
#endif
#ifndef SGM_AVX_ALIGNED
#if defined(__x86_64__) || defined(__i386__)
#define SGM_AVX_ALIGNED 1
#else
#define SGM_AVX_ALIGNED 0
#endif
#endif
#ifndef SGM_AVX_SELECT_ROW
#define SGM_AVX_SELECT_ROW 0
#endif

// Fourth-stage experiments are opt-in in both standalone and application builds.
#ifndef SGM4_LAYOUT
#define SGM4_LAYOUT 0
#endif
#ifndef SGM4_SPECIALIZE
#define SGM4_SPECIALIZE 0
#endif
#ifndef SGM4_FINAL
#define SGM4_FINAL 0
#endif
#ifndef SGM4_WTA
#define SGM4_WTA 0
#endif
#ifndef SGM4_WINDOW
#define SGM4_WINDOW 0
#endif
// Reuse the previously verified recurrence/packed-key fusion, as one independently
// measured experiment. No default is promoted by these aliases.
#if SGM4_FINAL
#undef SGM_OPT_FUSE
#define SGM_OPT_FUSE 1
#undef SGM_FINAL_ARGMIN
#define SGM_FINAL_ARGMIN 1
#endif

// RK3576 diagnostic candidates; all remain opt-in.
#ifndef SGM_NEON_BT16
#define SGM_NEON_BT16 0
#endif
#ifndef SGM_NEON_WINDOW
#define SGM_NEON_WINDOW 0
#endif

#ifndef SGM_NEON_NARROW_WINDOW
#define SGM_NEON_NARROW_WINDOW 0
#endif

// N4 total-compute experiments; all remain opt-in (default OFF).
#ifndef SGM_NEON_PATH_SLIDE
#define SGM_NEON_PATH_SLIDE 0
#endif
#ifndef SGM_CL_UD_NEIGHBOR_LOCAL
#define SGM_CL_UD_NEIGHBOR_LOCAL 0
#endif

// N5 total-compute experiments; all remain opt-in (default OFF).
#ifndef SGM_NEON_FINAL_ARGMIN
#define SGM_NEON_FINAL_ARGMIN 0
#endif
#ifndef SGM_CL_BOX_V_VEC4
#define SGM_CL_BOX_V_VEC4 0
#endif

// N6 CPU total-compute experiments; all remain opt-in (default OFF).
#ifndef SGM_NEON_RAW8_WINDOW
#define SGM_NEON_RAW8_WINDOW 0
#endif
