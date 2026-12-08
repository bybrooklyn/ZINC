/* Expert kernels for aarch64, included by gemv_neon*.c with SFX (name suffix), DOT (4-wide
 * int8 dot) and MMLA (1: SMMLA for token pairs). Bit for bit the oracles: integer dots, then
 * per half y_h += (as ws) (dot - zp sum) with no fused ops; y = y_0 + y_1.
 * Tiles are decoded a row pair at a time into 16 int8 codes (row a cols 0-7, row b cols 0-7).
 * BP2/BP3 decode to minus the code (TBL + CMTST + MLA), Q8 to code - 128 (+128 sum after). */
#include <arm_neon.h>
#include <string.h>
#include "../quant/quant_bp3.h"
#include "../quant/quant_q4.h"
#include "../quant/quant_q8.h"

#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#define F(name) CAT(name, SFX)

typedef const int8_t *const *Aq;
typedef const int32_t *const *Sums;
typedef const float *const *Scales;
typedef float *const *Ys;

enum { K_BP2, K_BP3, K_Q4, K_Q8 };
enum { MAXG = 32 }; /* gemm: one row tile decoded, up to 4096 cols */

typedef struct { const uint8_t *data; const uint16_t *sc, *zr; size_t rows, ng, nrt; } M;

static inline size_t tbytes(int k) { return k == K_BP2 ? 256 : k == K_BP3 ? 384 : k == K_Q4 ? 512 : 1024; }
static inline float zp0(int k) { return k == K_BP2 ? 1.5f : k == K_BP3 ? 3.5f : k == K_Q4 ? 7.5f : 127.0f; }

/* the 4 row pairs of step s of a tile, as codes (see the top) */
static inline void decode(int k, const uint8_t *t, int s, int8x16_t c[4]) {
    if (k == K_Q8) {
        const uint8x16_t x80 = vdupq_n_u8(0x80);
        for (int p = 0; p < 4; p++) c[p] = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(t + s * 64 + p * 16), x80));
    } else if (k == K_Q4) {
        const uint8x16_t m = vdupq_n_u8(0x0F);
        for (int h = 0; h < 2; h++) {
            uint8x16_t v = vld1q_u8(t + s * 32 + h * 16), lo = vandq_u8(v, m), hi = vshrq_n_u8(v, 4);
            c[2 * h] = vreinterpretq_s8_u8(vzip1q_u8(lo, hi));
            c[2 * h + 1] = vreinterpretq_s8_u8(vzip2q_u8(lo, hi));
        }
    } else {
        /* byte j of row-pair p, plane q: the plane byte of row (j < 8 ? a : b), bit j % 8 */
        static const uint8_t bits[16] = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
        const uint8x16_t bm = vld1q_u8(bits);
        const int np = k == K_BP3 ? 3 : 2, sb = k == K_BP3 ? 24 : 16, hb = k == K_BP3 ? 12 : 8;
        for (int h = 0; h < 2; h++) {
            uint8x16_t tb = vld1q_u8(t + s * sb + h * hb); /* BP3 reads 4 past the step */
            for (int pp = 0; pp < 2; pp++) {
                uint8x16_t acc = vdupq_n_u8(0);
                for (int q = np - 1; q >= 0; q--) {
                    uint8_t i0 = (uint8_t)(4 * q + 2 * pp), i1 = (uint8_t)(i0 + 1);
                    const uint8_t ix[16] = { i0, i0, i0, i0, i0, i0, i0, i0, i1, i1, i1, i1, i1, i1, i1, i1 };
                    uint8x16_t m = vtstq_u8(vqtbl1q_u8(tb, vld1q_u8(ix)), bm); /* 0xFF where set */
                    acc = vmlaq_u8(m, acc, vdupq_n_u8(2)); /* m + 2 acc: minus the code, mod 256 */
                }
                c[2 * h + pp] = vreinterpretq_s8_u8(acc);
            }
        }
    }
}

/* int32 row dots of 4 rows from 2 row-pair sums ([a 0-3, a 4-7, b 0-3, b 4-7] each) */
static inline int32x4_t rows4(int32x4_t p, int32x4_t q) { return vpaddq_s32(p, q); }

/* dot -> what the oracle's integer dot is: BP negated, Q8 + 128 sum */
static inline int32x4_t fix(int k, int32x4_t d, int32_t sum) {
    if (k == K_Q8) return vaddq_s32(d, vdupq_n_s32(128 * sum));
    if (k == K_Q4) return d;
    return vnegq_s32(d);
}

static inline float32x4_t f16x4(const uint16_t *p) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))); }

/* y += (as ws) (dot - zp sum) for 4 rows */
static inline float32x4_t epi(int32x4_t dot, const uint16_t *sb, const uint16_t *zb, float zp, float as, int32_t sum, float32x4_t y) {
    float s = (float)sum;
    float32x4_t off = zb ? vmulq_n_f32(f16x4(zb), s) : vdupq_n_f32(zp * s);
    float32x4_t t = vsubq_f32(vcvtq_f32_s32(dot), off);
    return vaddq_f32(y, vmulq_f32(vmulq_n_f32(f16x4(sb), as), t));
}

static inline void store8(float *y, size_t r0, size_t rows, float32x4_t a, float32x4_t b) {
    if (r0 + 8 <= rows) { vst1q_f32(y + r0, a); vst1q_f32(y + r0 + 4, b); return; }
    float tmp[8];
    vst1q_f32(tmp, a);
    vst1q_f32(tmp + 4, b);
    memcpy(y + r0, tmp, (rows - r0) * sizeof(float));
}

/* one 64-value half of group g: 8 rows' oracle dots (lo: rows 0-3, hi: rows 4-7) */
static inline void half_dots(int k, const uint8_t *t, const int8_t *ag, int h, int32_t sum, int32x4_t *lo, int32x4_t *hi) {
    int32x4_t a[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
    if (k == K_Q4) { /* lanes are rows: low nibbles x even cols, high x odd */
        static const uint8_t ev[16] = { 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6 };
        static const uint8_t od[16] = { 1, 3, 5, 7, 1, 3, 5, 7, 1, 3, 5, 7, 1, 3, 5, 7 };
        const uint8x16_t m = vdupq_n_u8(0x0F), ie = vld1q_u8(ev), io = vld1q_u8(od);
        for (int s = 8 * h; s < 8 * h + 8; s++) {
            int8x16_t x = vcombine_s8(vld1_s8(ag + s * 8), vdup_n_s8(0));
            int8x16_t xe = vqtbl1q_s8(x, ie), xo = vqtbl1q_s8(x, io);
            for (int q = 0; q < 2; q++) {
                uint8x16_t v = vld1q_u8(t + s * 32 + q * 16);
                a[q] = DOT(a[q], vreinterpretq_s8_u8(vandq_u8(v, m)), xe);
                a[q] = DOT(a[q], vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), xo);
            }
        }
        *lo = a[0];
        *hi = a[1];
        return;
    }
    for (int s = 8 * h; s < 8 * h + 8; s++) {
        int8x16_t c[4], x = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *)(ag + s * 8)));
        decode(k, t, s, c);
        for (int p = 0; p < 4; p++) a[p] = DOT(a[p], c[p], x);
    }
    *lo = fix(k, rows4(a[0], a[1]), sum);
    *hi = fix(k, rows4(a[2], a[3]), sum);
}

static void gemv(int k, M m, const int8_t *aq, const int32_t *sum, const float *scale, float *y) {
    const size_t tb = tbytes(k), ng = m.ng;
    const float zp = zp0(k);
    for (size_t rt = 0; rt < m.nrt; rt++) {
        float32x4_t y0[2] = { vdupq_n_f32(0), vdupq_n_f32(0) }, y1[2] = { vdupq_n_f32(0), vdupq_n_f32(0) };
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *t = m.data + (rt * ng + g) * tb;
            const size_t si = (rt * ng + g) * 8;
            const uint16_t *zb = m.zr ? m.zr + si : 0;
            for (int h = 0; h < 2; h++) {
                int32x4_t lo, hi;
                half_dots(k, t, aq + g * 128, h, sum[2 * g + h], &lo, &hi);
                float as = scale[2 * g + h];
                int32_t sm = sum[2 * g + h];
                y0[h] = epi(lo, m.sc + si, zb, zp, as, sm, y0[h]);
                y1[h] = epi(hi, m.sc + si + 4, zb ? zb + 4 : 0, zp, as, sm, y1[h]);
            }
        }
        store8(y, rt * 8, m.rows, vaddq_f32(y0[0], y0[1]), vaddq_f32(y1[0], y1[1]));
    }
}

/* nt tokens: each row tile decoded once, then every token (two at a time with SMMLA) */
static void gemm(int k, M m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    const size_t tb = tbytes(k), ng = m.ng;
    const float zp = zp0(k);
    int8x16_t dec[MAXG * 16 * 4];
    for (size_t rt = 0; rt < m.nrt; rt++) {
        for (size_t g = 0; g < ng; g++)
            for (int s = 0; s < 16; s++) decode(k, m.data + (rt * ng + g) * tb, s, dec + (g * 16 + s) * 4);
        size_t t = 0;
#if MMLA
        for (; t + 2 <= nt; t += 2) {
            float32x4_t y0[2][2], y1[2][2];
            for (int u = 0; u < 2; u++) for (int h = 0; h < 2; h++) y0[u][h] = y1[u][h] = vdupq_n_f32(0);
            for (size_t g = 0; g < ng; g++) {
                const size_t si = (rt * ng + g) * 8;
                const uint16_t *zb = m.zr ? m.zr + si : 0;
                for (int h = 0; h < 2; h++) {
                    int32x4_t a[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
                    for (int s = 8 * h; s < 8 * h + 8; s++) {
                        int8x16_t x = vcombine_s8(vld1_s8(aq[t] + g * 128 + s * 8), vld1_s8(aq[t + 1] + g * 128 + s * 8));
                        for (int p = 0; p < 4; p++) a[p] = vmmlaq_s32(a[p], dec[(g * 16 + s) * 4 + p], x);
                    }
                    /* a[p] = [A t0, A t1, B t0, B t1] */
                    for (int u = 0; u < 2; u++) {
                        int32_t sm = sum[t + u][2 * g + h];
                        float as = scale[t + u][2 * g + h];
                        int32x4_t lo = u ? vuzp2q_s32(a[0], a[1]) : vuzp1q_s32(a[0], a[1]);
                        int32x4_t hi = u ? vuzp2q_s32(a[2], a[3]) : vuzp1q_s32(a[2], a[3]);
                        y0[u][h] = epi(fix(k, lo, sm), m.sc + si, zb, zp, as, sm, y0[u][h]);
                        y1[u][h] = epi(fix(k, hi, sm), m.sc + si + 4, zb ? zb + 4 : 0, zp, as, sm, y1[u][h]);
                    }
                }
            }
            for (int u = 0; u < 2; u++)
                store8(y[t + u], rt * 8, m.rows, vaddq_f32(y0[u][0], y0[u][1]), vaddq_f32(y1[u][0], y1[u][1]));
        }
#endif
        for (; t < nt; t++) {
            float32x4_t y0[2] = { vdupq_n_f32(0), vdupq_n_f32(0) }, y1[2] = { vdupq_n_f32(0), vdupq_n_f32(0) };
            for (size_t g = 0; g < ng; g++) {
                const size_t si = (rt * ng + g) * 8;
                const uint16_t *zb = m.zr ? m.zr + si : 0;
                for (int h = 0; h < 2; h++) {
                    int32x4_t a[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
                    for (int s = 8 * h; s < 8 * h + 8; s++) {
                        int8x16_t x = vreinterpretq_s8_s64(vld1q_dup_s64((const int64_t *)(aq[t] + g * 128 + s * 8)));
                        for (int p = 0; p < 4; p++) a[p] = DOT(a[p], dec[(g * 16 + s) * 4 + p], x);
                    }
                    int32_t sm = sum[t][2 * g + h];
                    float as = scale[t][2 * g + h];
                    y0[h] = epi(fix(k, rows4(a[0], a[1]), sm), m.sc + si, zb, zp, as, sm, y0[h]);
                    y1[h] = epi(fix(k, rows4(a[2], a[3]), sm), m.sc + si + 4, zb ? zb + 4 : 0, zp, as, sm, y1[h]);
                }
            }
            store8(y[t], rt * 8, m.rows, vaddq_f32(y0[0], y0[1]), vaddq_f32(y1[0], y1[1]));
        }
    }
}

#define MAT(k, P, mm) ((M){ (const uint8_t *)(mm)->P, (mm)->scales_f16, (mm)->zeros_f16, (mm)->rows, (mm)->n_groups, (mm)->n_row_tiles })

void F(zinc_gemv_bp2_)(const QuarryBp2Matrix *m, const int8_t *aq, const int32_t *s, const float *c, float *y) { gemv(K_BP2, MAT(K_BP2, planes, m), aq, s, c, y); }
void F(zinc_gemv_bp3_)(const QuarryBp3Matrix *m, const int8_t *aq, const int32_t *s, const float *c, float *y) { gemv(K_BP3, MAT(K_BP3, planes, m), aq, s, c, y); }
void F(zinc_gemv_q4_)(const ZincQ4Matrix *m, const int8_t *aq, const int32_t *s, const float *c, float *y) { gemv(K_Q4, MAT(K_Q4, nibbles, m), aq, s, c, y); }
void F(zinc_gemv_q8_)(const ZincQ8Matrix *m, const int8_t *aq, const int32_t *s, const float *c, float *y) { gemv(K_Q8, MAT(K_Q8, codes, m), aq, s, c, y); }

#define GEMM(name, k, P, T, gv)                                                                \
    void F(name)(const T *m, size_t nt, Aq aq, Sums s, Scales c, Ys y) {                       \
        if (m->n_groups > MAXG) { for (size_t t = 0; t < nt; t++) gv(m, aq[t], s[t], c[t], y[t]); return; } \
        gemm(k, MAT(k, P, m), nt, aq, s, c, y);                                                 \
    }
GEMM(zinc_gemm_bp2_, K_BP2, planes, QuarryBp2Matrix, F(zinc_gemv_bp2_))
GEMM(zinc_gemm_bp3_, K_BP3, planes, QuarryBp3Matrix, F(zinc_gemv_bp3_))
GEMM(zinc_gemm_q4_, K_Q4, nibbles, ZincQ4Matrix, F(zinc_gemv_q4_))
GEMM(zinc_gemm_q8_, K_Q8, codes, ZincQ8Matrix, F(zinc_gemv_q8_))

/* zinc_quantize_act_g64 (quant_bp3.c), 4 lanes at a time: same rounding, same sums */
void F(zinc_quantize_act_g64_)(const float *x, size_t cols, int8_t *aq, int32_t *sum, float *scale) {
    const size_t na = 2 * ((cols + 127) / 128);
    memset(aq, 0, na * 64);
    for (size_t g = 0; g < na; g++) {
        size_t s = g * 64, n = s < cols ? cols - s : 0;
        if (n > 64) n = 64;
        if (n < 64) { /* the tail: as the scalar code */
            float m = 0.0f;
            for (size_t i = 0; i < n; i++) m = __builtin_fabsf(x[s + i]) > m ? __builtin_fabsf(x[s + i]) : m;
            float inv = m == 0.0f ? 0.0f : 127.0f / m;
            int32_t t = 0;
            for (size_t i = 0; i < n; i++) {
                float q = __builtin_roundf(x[s + i] * inv);
                q = q < -127.0f ? -127.0f : q > 127.0f ? 127.0f : q;
                aq[s + i] = (int8_t)q;
                t += (int32_t)q;
            }
            sum[g] = t;
            scale[g] = m / 127.0f;
            continue;
        }
        float32x4_t mx = vdupq_n_f32(0);
        for (int i = 0; i < 64; i += 4) mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(x + s + i)));
        float m = vmaxvq_f32(mx), inv = m == 0.0f ? 0.0f : 127.0f / m;
        const float32x4_t lo = vdupq_n_f32(-127.0f), hi = vdupq_n_f32(127.0f);
        int32x4_t t = vdupq_n_s32(0);
        for (int i = 0; i < 64; i += 8) {
            int32x4_t q0 = vcvtq_s32_f32(vminq_f32(vmaxq_f32(vrndaq_f32(vmulq_n_f32(vld1q_f32(x + s + i), inv)), lo), hi));
            int32x4_t q1 = vcvtq_s32_f32(vminq_f32(vmaxq_f32(vrndaq_f32(vmulq_n_f32(vld1q_f32(x + s + i + 4), inv)), lo), hi));
            t = vaddq_s32(t, vaddq_s32(q0, q1));
            int16x8_t w = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
            vst1_s8(aq + s + i, vmovn_s16(w));
        }
        sum[g] = vaddvq_s32(t);
        scale[g] = m / 127.0f;
    }
}
