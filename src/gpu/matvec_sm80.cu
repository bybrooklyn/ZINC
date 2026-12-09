// Kernels for compute 8.0+ (Ampere, Ada): int8 mma m16n8k32, cp.async. Loaded beside
// matvec.ptx on cc >= 8.0 (gpu.zig); rebuild matvec_sm80.ptx with `zig build ptx`.
#include <cuda_fp16.h>

#define T8_S 80 // a 64-byte smem row + 16: ldmatrix's 8 rows hit distinct banks

__device__ __forceinline__ size_t q8RowBytes(unsigned cols) { return ((size_t)cols + cols / 32 + 15) & ~(size_t)15; }

// global -> shared, 16 or 4 bytes; zero-filled when !ok
__device__ __forceinline__ void cpa16(void *s, const void *g, bool ok) {
    unsigned a = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(g), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cpa4(void *s, const void *g, bool ok) {
    unsigned a = (unsigned)__cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(a), "l"(g), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cpaCommit() { asm volatile("cp.async.commit_group;"); }
template <int N> __device__ __forceinline__ void cpaWait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

__device__ __forceinline__ void ldsm4(unsigned *r, const void *p) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void mma16832(int *d, const unsigned *a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// int -> float, exact for |i| < 2^22, without the quarter-rate convert
__device__ __forceinline__ float i2f(int i) { return __int_as_float(i + 0x4B400000) - 12582912.f; }

// mm_q8q8 (matvec.cu) on m16n8k32: BM rows x BN tokens a block, 8 warps of WMN x (8/WMN),
// ST stages of one 64-column group through cp.async. Same int32 sums, same scale order:
// the same floats. A 1-D grid; GR row tiles side by side walk the tokens (L2 reuse).
template <int BM, int BN, int ST, int WMN>
__device__ __forceinline__ void gemm80(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                       unsigned rows, unsigned cols, unsigned n) {
    constexpr int WM = BM / WMN, WN = BN / (8 / WMN), MI = WM / 16, NJ = WN / 8;
    constexpr unsigned GR = 8;
    __shared__ __align__(16) signed char sW[ST][BM * T8_S];
    __shared__ __align__(16) signed char sX[ST][BN * T8_S];
    __shared__ unsigned sws[ST][BM]; // the f16 scale pair holding group g's
    __shared__ float sxs[ST][BN];
    unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    unsigned nr = (rows + BM - 1) / BM, nt = (n + BN - 1) / BN, pid = blockIdx.x;
    unsigned grp = pid / (GR * nt), fr = grp * GR, gs = min(GR, nr - fr), in = pid - grp * GR * nt;
    unsigned r0 = (fr + in % gs) * BM, t0 = in / gs * BN;
    unsigned wr = (wp % WMN) * WM, wt = (wp / WMN) * WN;
    size_t rb = q8RowBytes(cols);
    unsigned ng = cols / 64;
    auto load = [&](unsigned g, int s) {
#pragma unroll
        for (int i = tid; i < BM * 4; i += 256) {
            unsigned r = i >> 2, c = (i & 3) * 16;
            bool ok = r0 + r < rows;
            cpa16(sW[s] + r * T8_S + c, w + (size_t)(ok ? r0 + r : 0) * rb + g * 64 + c, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += 256) {
            unsigned t = i >> 2, c = (i & 3) * 16;
            bool ok = t0 + t < n;
            cpa16(sX[s] + t * T8_S + c, xq + (size_t)(ok ? t0 + t : 0) * cols + g * 64 + c, ok);
        }
        if (tid < BM) {
            bool ok = r0 + tid < rows;
            cpa4(&sws[s][tid], w + (size_t)(ok ? r0 + tid : 0) * rb + cols + (g & ~1u) * 2, ok);
        } else if (tid - BM < BN) {
            unsigned t = tid - BM;
            bool ok = t0 + t < n;
            cpa4(&sxs[s][t], xs + (size_t)(ok ? t0 + t : 0) * ng + g, ok);
        }
    };
    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
#pragma unroll
    for (int s = 0; s < ST - 1; s++) {
        if (s < ng) load(s, s);
        cpaCommit();
    }
    // ldmatrix lanes: A row l%8 + 8((l/8)&1), byte 16(l/16); B token l%8 + 8(l/16), byte 16((l/8)&1)
    unsigned la = ((lane & 7) + 8 * ((lane >> 3) & 1)) * T8_S + 16 * (lane >> 4);
    unsigned lb = ((lane & 7) + 8 * (lane >> 4)) * T8_S + 16 * ((lane >> 3) & 1);
    for (unsigned g = 0; g < ng; g++) {
        int s = g % ST;
        cpaWait<ST - 2>();
        __syncthreads();
        if (g + ST - 1 < ng) load(g + ST - 1, (g + ST - 1) % ST);
        cpaCommit();
        int ci[MI][NJ][4];
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int j = 0; j < NJ; j++)
#pragma unroll
                for (int e = 0; e < 4; e++) ci[i][j][e] = 0;
#pragma unroll
        for (int k = 0; k < 2; k++) {
            unsigned fa[MI][4], fb[NJ / 2][4];
#pragma unroll
            for (int i = 0; i < MI; i++) ldsm4(fa[i], sW[s] + (wr + 16 * i) * T8_S + la + 32 * k);
#pragma unroll
            for (int j = 0; j < NJ / 2; j++) ldsm4(fb[j], sX[s] + (wt + 16 * j) * T8_S + lb + 32 * k);
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) mma16832(ci[i][j], fa[i], fb[j / 2][2 * (j & 1)], fb[j / 2][2 * (j & 1) + 1]);
        }
        // C fragment: rows lane/4 (+8), tokens 2(lane%4) (+1)
        unsigned sh = (g & 1) * 16;
#pragma unroll
        for (int i = 0; i < MI; i++) {
            float s0 = __half2float(__ushort_as_half((unsigned short)(sws[s][wr + 16 * i + (lane >> 2)] >> sh)));
            float s1 = __half2float(__ushort_as_half((unsigned short)(sws[s][wr + 16 * i + 8 + (lane >> 2)] >> sh)));
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                float x0 = sxs[s][wt + 8 * j + 2 * (lane & 3)], x1 = sxs[s][wt + 8 * j + 2 * (lane & 3) + 1];
                acc[i][j][0] += i2f(ci[i][j][0]) * s0 * x0;
                acc[i][j][1] += i2f(ci[i][j][1]) * s0 * x1;
                acc[i][j][2] += i2f(ci[i][j][2]) * s1 * x0;
                acc[i][j][3] += i2f(ci[i][j][3]) * s1 * x1;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                unsigned row = r0 + wr + 16 * i + (lane >> 2) + 8 * (e >> 1), t = t0 + wt + 8 * j + 2 * (lane & 3) + (e & 1);
                if (row < rows && t < n) y[(size_t)t * rows + row] = acc[i][j][e];
            }
}

// 128 x 128 tiles (1024+ rows); blocks: ceil(rows/128) * ceil(n/128)
extern "C" __global__ void __launch_bounds__(256) mm_q8q8_tc80(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                               unsigned rows, unsigned cols, unsigned n) {
    gemm80<128, 128, 2, 4>(w, xq, xs, y, rows, cols, n);
}

// 64 x 128 tiles (fewer rows: more blocks); blocks: ceil(rows/64) * ceil(n/128)
extern "C" __global__ void __launch_bounds__(256) mm_q8q8_tc80s(const unsigned char *w, const signed char *xq, const float *xs, float *y,
                                                                unsigned rows, unsigned cols, unsigned n) {
    gemm80<64, 128, 3, 2>(w, xq, xs, y, rows, cols, n);
}

// ---- bf16 weights on f16 mma m16n8k16 (prefill GEMMs over a bf16 trunk) ----

// x [n][cols] to F16 times 2^(15-e), e the exponent of the row's largest |x| (which lands in
// [2^14, 2^15)); xs[t] = 2^(e-15). A block a row; cols a multiple of 4.
extern "C" __global__ void __launch_bounds__(256) k_f16_rows(const float *x, __half *xh, float *xs, unsigned cols) {
    __shared__ float red[8];
    const float4 *r = (const float4 *)(x + (size_t)blockIdx.x * cols);
    unsigned q = cols / 4, tid = threadIdx.x;
    float4 v[8]; // up to 8192 columns stay in registers
    float m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        v[i] = tid + 256 * i < q ? r[tid + 256 * i] : make_float4(0.f, 0.f, 0.f, 0.f);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
    }
    for (unsigned j = tid + 2048; j < q; j += 256) {
        float4 u = r[j];
        m = fmaxf(m, fmaxf(fmaxf(fabsf(u.x), fabsf(u.y)), fmaxf(fabsf(u.z), fabsf(u.w))));
    }
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((tid & 31) == 0) red[tid >> 5] = m;
    __syncthreads();
    m = red[0];
    for (int i = 1; i < 8; i++) m = fmaxf(m, red[i]);
    int e = 0;
    if (m > 0.f && m <= 3.4e38f) frexpf(m, &e);
    e = max(e, -100);
    float up = ldexpf(1.f, 15 - e);
    if (tid == 0) xs[blockIdx.x] = ldexpf(1.f, e - 15);
    __half2 *o = (__half2 *)(xh + (size_t)blockIdx.x * cols);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        unsigned j = tid + 256 * i;
        if (j < q) o[2 * j] = __floats2half2_rn(v[i].x * up, v[i].y * up), o[2 * j + 1] = __floats2half2_rn(v[i].z * up, v[i].w * up);
    }
    for (unsigned j = tid + 2048; j < q; j += 256) {
        float4 u = r[j];
        o[2 * j] = __floats2half2_rn(u.x * up, u.y * up), o[2 * j + 1] = __floats2half2_rn(u.z * up, u.w * up);
    }
}

__device__ __forceinline__ void mmaH(float *d, const unsigned *a, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// two BF16 to two F16, exact in F16's normal range
__device__ __forceinline__ unsigned bf2h(unsigned u) {
    __half2 h = __floats2half2_rn(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
    return *(unsigned *)&h;
}

// y = W x for BF16 W [rows][cols] and k_f16_rows' x: gemm80's tiles and pipeline, 32 columns a
// stage, the weights to F16 in registers, F32 sums; y[t] times xs[t]. cols a multiple of 32.
template <int BM, int BN, int ST, int WMN>
__device__ __forceinline__ void gemmBf(const unsigned short *w, const __half *xh, const float *xs, float *y,
                                       unsigned rows, unsigned cols, unsigned n) {
    constexpr int WM = BM / WMN, WN = BN / (8 / WMN), MI = WM / 16, NJ = WN / 8;
    constexpr unsigned GR = 8;
    __shared__ __align__(16) unsigned char sW[ST][BM * T8_S];
    __shared__ __align__(16) unsigned char sX[ST][BN * T8_S];
    unsigned tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    unsigned nr = (rows + BM - 1) / BM, nt = (n + BN - 1) / BN, pid = blockIdx.x;
    unsigned grp = pid / (GR * nt), fr = grp * GR, gs = min(GR, nr - fr), in = pid - grp * GR * nt;
    unsigned r0 = (fr + in % gs) * BM, t0 = in / gs * BN;
    unsigned wr = (wp % WMN) * WM, wt = (wp / WMN) * WN;
    unsigned ng = cols / 32;
    auto load = [&](unsigned g, int s) {
#pragma unroll
        for (int i = tid; i < BM * 4; i += 256) {
            unsigned r = i >> 2, c = (i & 3) * 8;
            bool ok = r0 + r < rows;
            cpa16(sW[s] + r * T8_S + 2 * c, w + (size_t)(ok ? r0 + r : 0) * cols + g * 32 + c, ok);
        }
#pragma unroll
        for (int i = tid; i < BN * 4; i += 256) {
            unsigned t = i >> 2, c = (i & 3) * 8;
            bool ok = t0 + t < n;
            cpa16(sX[s] + t * T8_S + 2 * c, xh + (size_t)(ok ? t0 + t : 0) * cols + g * 32 + c, ok);
        }
    };
    float acc[MI][NJ][4];
#pragma unroll
    for (int i = 0; i < MI; i++)
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
#pragma unroll
    for (int s = 0; s < ST - 1; s++) {
        if (s < ng) load(s, s);
        cpaCommit();
    }
    unsigned la = ((lane & 7) + 8 * ((lane >> 3) & 1)) * T8_S + 16 * (lane >> 4);
    unsigned lb = ((lane & 7) + 8 * (lane >> 4)) * T8_S + 16 * ((lane >> 3) & 1);
    for (unsigned g = 0; g < ng; g++) {
        int s = g % ST;
        cpaWait<ST - 2>();
        __syncthreads();
        if (g + ST - 1 < ng) load(g + ST - 1, (g + ST - 1) % ST);
        cpaCommit();
#pragma unroll
        for (int k = 0; k < 2; k++) {
            unsigned fa[MI][4], fb[NJ / 2][4];
#pragma unroll
            for (int i = 0; i < MI; i++) {
                ldsm4(fa[i], sW[s] + (wr + 16 * i) * T8_S + la + 32 * k);
#pragma unroll
                for (int e = 0; e < 4; e++) fa[i][e] = bf2h(fa[i][e]);
            }
#pragma unroll
            for (int j = 0; j < NJ / 2; j++) ldsm4(fb[j], sX[s] + (wt + 16 * j) * T8_S + lb + 32 * k);
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NJ; j++) mmaH(acc[i][j], fa[i], fb[j / 2][2 * (j & 1)], fb[j / 2][2 * (j & 1) + 1]);
        }
    }
#pragma unroll
    for (int j = 0; j < NJ; j++) {
        unsigned tb = t0 + wt + 8 * j + 2 * (lane & 3);
        float x0 = tb < n ? xs[tb] : 0.f, x1 = tb + 1 < n ? xs[tb + 1] : 0.f;
#pragma unroll
        for (int i = 0; i < MI; i++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                unsigned row = r0 + wr + 16 * i + (lane >> 2) + 8 * (e >> 1), t = tb + (e & 1);
                if (row < rows && t < n) y[(size_t)t * rows + row] = acc[i][j][e] * (e & 1 ? x1 : x0);
            }
    }
}

// 128 x 128 tiles (1024+ rows); blocks: ceil(rows/128) * ceil(n/128)
extern "C" __global__ void __launch_bounds__(256) mm_bf16_tc80(const unsigned short *w, const __half *xh, const float *xs, float *y,
                                                               unsigned rows, unsigned cols, unsigned n) {
    gemmBf<128, 128, 2, 2>(w, xh, xs, y, rows, cols, n);
}

// 64 x 128 tiles; blocks: ceil(rows/64) * ceil(n/128)
extern "C" __global__ void __launch_bounds__(256) mm_bf16_tc80s(const unsigned short *w, const __half *xh, const float *xs, float *y,
                                                                unsigned rows, unsigned cols, unsigned n) {
    gemmBf<64, 128, 3, 2>(w, xh, xs, y, rows, cols, n);
}

// ---- prefill attention (pf_attn.zig) on f16 mma m16n8k16 ----

// BF16 to F16 in place (pf_attn's device K/V for k_pf_attend_tc), saturated
extern "C" __global__ void k_bf16_f16(unsigned short *p, unsigned long long n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = __half_as_ushort(__float2half_rn(fminf(fmaxf(__uint_as_float((unsigned)p[i] << 16), -65504.f), 65504.f)));
}

__device__ __forceinline__ void ldsm4t(unsigned *r, const void *p) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
// rows 8-15 of A zero
__device__ __forceinline__ void mma16816(float *d, unsigned a0, unsigned a2, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned h2(float a, float b) {
    __half2 v = __floats2half2_rn(a, b);
    return *(unsigned *)&v;
}

#define PA_K 16 // keys a tile
// a K or V row of 256 halves: 32 chunks of 16 bytes, chunk c of row r at c ^ (r & 7)
__device__ __forceinline__ unsigned paOff(unsigned r, unsigned c) { return r * 512 + ((c ^ (r & 7)) << 4); }

// k_pf_attend (matvec.cu) for 8 query heads a KV head and hd 256 on the tensor cores: block
// (token t, KV head g), 4 warps; the heads are rows 0-7 of an m16 tile. Warp w takes dims
// 64w..64w+63: its part of S = Q K^T over a 16-key tile, summed across warps in shared
// memory, the online softmax (each warp the same), its dims of O += P V. Q and P in F16, K
// and V F16 rows (k_bf16_f16), F32 sums. Tiles through cp.async, two stages. toff: as
// k_pf_attend's (gathered K/V).
extern "C" __global__ void __launch_bounds__(128) k_pf_attend_tc(const float *q, const float *gate,
    const unsigned short *K, const unsigned short *V, const unsigned *sel, float *out, unsigned p0,
    unsigned nh, unsigned nkv, unsigned hd, unsigned gsz, unsigned kb, float scale, unsigned toff) {
    __shared__ __align__(16) unsigned char sk[2][PA_K * 512], sv[2][PA_K * 512];
    __shared__ float ss[4][32][9];
    unsigned t = blockIdx.x, g = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    unsigned r = lane >> 2, c = lane & 3, kvd = nkv * 256;
    unsigned n_tok = p0 + t + 1, ng = n_tok / gsz, ns = min(ng, kb), ts = ng * gsz, nsg = ns * gsz;
    unsigned nvis = nsg + n_tok - ts, tiles = (nvis + PA_K - 1) / PA_K;
    const unsigned *st = sel + (size_t)t * kb;
    // Q row r (head 8g + r), this warp's dims, scale and log2(e) folded in (exp2 below)
    const float *qr = q + ((size_t)t * nh + g * 8 + r) * 256 + 64 * w;
    float qs = scale * 1.4426950408889634f;
    unsigned fq[4][2];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        fq[k][0] = h2(qr[16 * k + 2 * c] * qs, qr[16 * k + 2 * c + 1] * qs);
        fq[k][1] = h2(qr[16 * k + 8 + 2 * c] * qs, qr[16 * k + 9 + 2 * c] * qs);
    }
    auto load = [&](unsigned tile, int s) { // a warp a key row of 512 bytes
#pragma unroll
        for (int i = 0; i < PA_K * 32 / 128; i++) {
            unsigned e = tid + 128 * i, kr = e >> 5, ch = e & 31, j = tile * PA_K + kr;
            bool ok = j < nvis;
            unsigned row = ok ? (j < nsg ? st[j / gsz] * gsz + j % gsz : ts + j - nsg + toff) : 0;
            size_t o = (size_t)row * kvd + g * 256 + ch * 8;
            cpa16(sk[s] + paOff(kr, ch), K + o, ok);
            cpa16(sv[s] + paOff(kr, ch), V + o, ok);
        }
    };
    float o[8][4], m = -INFINITY, l = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
    load(0, 0);
    cpaCommit();
    // ldmatrix lanes: K key l%8 + 8(l/16), chunk + (l/8)&1; V (trans) key l%8 + 8((l/8)&1), chunk + l/16
    unsigned kk = (lane & 7) + 8 * (lane >> 4), kc = (lane >> 3) & 1;
    unsigned vk = (lane & 7) + 8 * ((lane >> 3) & 1), vc = lane >> 4;
    for (unsigned i = 0; i < tiles; i++) {
        int s = i & 1;
        if (i + 1 < tiles) load(i + 1, s ^ 1);
        cpaCommit();
        cpaWait<1>();
        __syncthreads();
        float sp[2][4] = {};
#pragma unroll
        for (int k = 0; k < 4; k++) { // keys 0-7 and 8-15 over dims 64w + 16k
            unsigned b[4];
            ldsm4(b, sk[s] + paOff(kk, 8 * w + 2 * k + kc));
            mma16816(sp[0], fq[k][0], fq[k][1], b[0], b[1]);
            mma16816(sp[1], fq[k][0], fq[k][1], b[2], b[3]);
        }
#pragma unroll
        for (int e = 0; e < 4; e++) ss[w][lane][e] = sp[0][e], ss[w][lane][4 + e] = sp[1][e];
        __syncthreads();
        // row r's keys 2c, 2c+1, 8+2c, 9+2c: the P fragment's
        float sc[4], p[4], ps = 0.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            int x = (e >> 1) * 4 + (e & 1);
            float v = ss[0][lane][x] + ss[1][lane][x] + ss[2][lane][x] + ss[3][lane][x];
            sc[e] = i * PA_K + 8 * (e >> 1) + 2 * c + (e & 1) < nvis ? v : -INFINITY;
        }
        float mt = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
        mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
        float mn = fmaxf(m, mt), cr = exp2f(m - mn);
#pragma unroll
        for (int e = 0; e < 4; e++) ps += p[e] = exp2f(sc[e] - mn);
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        l = l * cr + ps;
        m = mn;
        unsigned pa0 = h2(p[0], p[1]), pa2 = h2(p[2], p[3]);
#pragma unroll
        for (int j = 0; j < 8; j += 2) { // dims 64w + 8j: two n-tiles a ldmatrix
            unsigned b[4];
            ldsm4t(b, sv[s] + paOff(vk, 8 * w + j + vc));
#pragma unroll
            for (int e = 0; e < 4; e++) o[j][e] *= cr, o[j + 1][e] *= cr;
            mma16816(o[j], pa0, pa2, b[0], b[1]);
            mma16816(o[j + 1], pa0, pa2, b[2], b[3]);
        }
        __syncthreads();
    }
    size_t ob = ((size_t)t * nh + g * 8 + r) * 256 + 64 * w + 2 * c; // O row r: dims 8j + 2c, +1
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            size_t i = ob + 8 * j + e;
            out[i] = o[j][e] / l * (1.f / (1.f + expf(-gate[i])));
        }
}

