/* Batched BP3 / Q4 / tcq3 kernels: each 8x128 tile is decoded once and applied to nt tokens,
 * with the arithmetic of gemv_bp3_avx512.c / gemv_q4_avx512.c / gemv_tcq_avx512.c, so each
 * token's y equals the gemv's. */
#include "../quant/quant_q4.h"
#include "../quant/quant_bp3.h"
#include "../quant/quant_tcq.h"

typedef const int8_t *const *Aq;
typedef const int32_t *const *Sums;
typedef const float *const *Scales;
typedef float *const *Ys;

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__GFNI__) && defined(__F16C__)
#include <immintrin.h>

enum { NB = 8, MAXG = 32 };

#include "act64.h"

/* nr row tiles (w: per tile ng groups x 16 steps of decoded codes) against nb tokens; each
 * (tile, token) sums steps 0-7 and 8-15 apart (a group's two 64-value halves), in ns dpbusd
 * chains a half: the integer sums do not depend on how they are split. */
static inline __attribute__((always_inline)) void tile(const __m512i *w, size_t ng, int nr, int nb, int ns, int sh5, float zp,
        const uint16_t *sb, const uint16_t *zb, Aq aq, Sums sum, Scales scale, Ys y, size_t r0, size_t rows) {
    __m512 yv[2][NB];
    for (int r = 0; r < nr; r++) for (int t = 0; t < nb; t++) yv[r][t] = _mm512_setzero_ps();
    for (size_t g = 0; g < ng; g++) {
        __m512i acc[2][NB][4];
        for (int r = 0; r < nr; r++) for (int t = 0; t < nb; t++) for (int k = 0; k < 2 * ns; k++) acc[r][t][k] = _mm512_setzero_si512();
        for (int h = 0; h < 2; h++) {
            for (int s = 0; s < 8; s += ns) {
                for (int k = 0; k < ns; k++) {
                    const int st = 8 * h + s + k;
                    __m512i wr[2];
                    for (int r = 0; r < nr; r++) wr[r] = _mm512_load_si512(w + (size_t)r * ng * 16 + g * 16 + st);
                    for (int t = 0; t < nb; t++) {
                        __m512i a = _mm512_broadcastq_epi64(_mm_loadl_epi64((const __m128i *)(aq[t] + g * 128 + st * 8)));
                        for (int r = 0; r < nr; r++) acc[r][t][h * ns + k] = _mm512_dpbusd_epi32(acc[r][t][h * ns + k], wr[r], a);
                    }
                }
            }
        }
        if (ns == 2) for (int r = 0; r < nr; r++) for (int t = 0; t < nb; t++) {
            acc[r][t][0] = _mm512_add_epi32(acc[r][t][0], acc[r][t][1]);
            acc[r][t][1] = _mm512_add_epi32(acc[r][t][2], acc[r][t][3]);
        }
        __m512 ws[2], zs[2];
        for (int r = 0; r < nr; r++) {
            ws[r] = ws16(sb + (size_t)r * ng * 8 + g * 8);
            zs[r] = zb ? ws16(zb + (size_t)r * ng * 8 + g * 8) : _mm512_set1_ps(zp);
        }
        for (int t = 0; t < nb; t++) {
            __m512 as = dup2f(scale[t] + 2 * g), s16 = dup2i(sum[t] + 2 * g);
            for (int r = 0; r < nr; r++) {
                __m512 tf = _mm512_cvtepi32_ps(fold16(acc[r][t][0], acc[r][t][1], sh5));
                __m512 gs = _mm512_mul_ps(as, ws[r]);
                __m512 off = _mm512_mul_ps(zs[r], s16);
                yv[r][t] = _mm512_add_ps(yv[r][t], _mm512_mul_ps(gs, _mm512_sub_ps(tf, off)));
            }
        }
    }
    for (int r = 0; r < nr; r++) {
        const size_t q = r0 + 8 * (size_t)r;
        for (int t = 0; t < nb; t++) {
            __m256 y8 = halves(yv[r][t]);
            if (q + 8 <= rows) _mm256_storeu_ps(y[t] + q, y8);
            else _mm256_mask_storeu_ps(y[t] + q, (__mmask8)((1u << (rows - q)) - 1), y8);
        }
    }
}

#define TILE(nr, nb, ns) tile(w, ng, nr, nb, ns, sh5, zp, sb, zb, aq + t, sum + t, scale + t, y + t, r0, rows)

/* All nt tokens through nr (1 or 2) decoded row tiles. */
static inline __attribute__((always_inline)) void tokens(const __m512i *w, size_t ng, int nr, int sh5, float zp, const uint16_t *sb, const uint16_t *zb,
                   size_t nt, Aq aq, Sums sum, Scales scale, Ys y, size_t r0, size_t rows) {
    size_t t = 0;
    if (nr == 2) {
        for (; t + 4 <= nt; t += 4) TILE(2, 4, 1);
        if (t + 2 <= nt) { TILE(2, 2, 2); t += 2; }
        if (t < nt) TILE(2, 1, 2);
        return;
    }
    for (; t + NB <= nt; t += NB) TILE(1, NB, 1);
    if (t + 4 <= nt) { TILE(1, 4, 2); t += 4; }
    if (t + 2 <= nt) { TILE(1, 2, 2); t += 2; }
    if (t < nt) TILE(1, 1, 2);
}

void zinc_gemm_bp3(const QuarryBp3Matrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    alignas(64) static const uint8_t SHUF[64] = {
         8,4,0, 0x80,0x80,0x80,0x80,0x80,   9,5,1, 0x80,0x80,0x80,0x80,0x80,
        10,6,2, 0x80,0x80,0x80,0x80,0x80,  11,7,3, 0x80,0x80,0x80,0x80,0x80,
         8,4,0, 0x80,0x80,0x80,0x80,0x80,   9,5,1, 0x80,0x80,0x80,0x80,0x80,
        10,6,2, 0x80,0x80,0x80,0x80,0x80,  11,7,3, 0x80,0x80,0x80,0x80,0x80,
    };
    const size_t ng = m->n_groups, nrt = m->n_row_tiles;
    if (ng > MAXG) {
        for (size_t t = 0; t < nt; t++) quarry_gemv_bp3_avx512(m, aq[t], sum[t], scale[t], y[t]);
        return;
    }
    const __m512i shuf = _mm512_load_si512(SHUF);
    const __m512i bsel = _mm512_set1_epi64((long long)0x8040201008040201ULL);
    alignas(64) __m512i w[2 * MAXG * 16];
    for (size_t rt = 0; rt < nrt; rt += 2) {
        const int nr = rt + 1 < nrt ? 2 : 1;
        const uint8_t *tb = m->planes + rt * ng * QUARRY_BP3_TILE_BYTES;
        for (size_t i = 0; i < nr * ng * 16; i++) { /* codes << 5, as the gemv's step8x8 */
            const uint8_t *p = tb + i * 24;
            __m256i lo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(p + 0)));
            __m256i hi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(p + 12)));
            __m512i q  = _mm512_shuffle_epi8(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), shuf);
            w[i] = _mm512_gf2p8affine_epi64_epi8(bsel, q, 0);
        }
        const uint16_t *zb = m->zeros_f16 ? m->zeros_f16 + rt * ng * 8 : 0;
        tokens(w, ng, nr, 1, 3.5f, m->scales_f16 + rt * ng * 8, zb, nt, aq, sum, scale, y, rt * 8, m->rows);
    }
}

void zinc_gemm_q4(const ZincQ4Matrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    const size_t ng = m->n_groups, nrt = m->n_row_tiles;
    if (ng > MAXG) {
        for (size_t t = 0; t < nt; t++) zinc_gemv_q4_avx512(m, aq[t], sum[t], scale[t], y[t]);
        return;
    }
    const __m512i mask_lo = _mm512_set1_epi16(0x000F);
    alignas(64) __m512i w[2 * MAXG * 16];
    for (size_t rt = 0; rt < nrt; rt += 2) {
        const int nr = rt + 1 < nrt ? 2 : 1;
        const uint8_t *tb = m->nibbles + rt * ng * ZINC_Q4_TILE_BYTES;
        for (size_t i = 0; i < nr * ng * 16; i++) {
            __m512i w16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(tb + i * 32)));
            __m512i hi  = _mm512_slli_epi16(_mm512_srli_epi16(w16, 4), 8);
            w[i] = _mm512_or_si512(_mm512_and_si512(w16, mask_lo), hi);
        }
        const uint16_t *zb = m->zeros_f16 ? m->zeros_f16 + rt * ng * 8 : 0;
        tokens(w, ng, nr, 0, 7.5f, m->scales_f16 + rt * ng * 8, zb, nt, aq, sum, scale, y, rt * 8, m->rows);
    }
}

#if defined(__AVX512VBMI__)
void zinc_gemm_tcq3(const ZincTcqMatrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    const size_t ng = m->n_groups, nrt = m->n_row_tiles;
    if (ng > MAXG) {
        for (size_t t = 0; t < nt; t++) zinc_gemv_tcq3_avx512(m, aq[t], sum[t], scale[t], y[t]);
        return;
    }
    uint8_t GI[64]; /* as the gemv's step: qword r = [step byte 3r - 1, bytes 3r..3r+2] */
    for (int r = 0; r < 8; r++)
        for (int j = 0; j < 8; j++) GI[r * 8 + j] = j == 0 ? (uint8_t)((3 * r + 23) % 24) : j < 4 ? (uint8_t)(3 * r + j - 1) : 0;
    uint64_t msq = 0;
    for (int j = 0; j < 8; j++) msq |= (uint64_t)(3 * j + 3) << (8 * j);
    const __m512i gi = _mm512_loadu_si512(GI), ms = _mm512_set1_epi64((long long)msq);
    const __m512i t0 = _mm512_loadu_si512(m->table), t1 = _mm512_loadu_si512(m->table + 64);
    alignas(64) __m512i w[2 * MAXG * 16];
    for (size_t rt = 0; rt < nrt; rt += 2) {
        const int nr = rt + 1 < nrt ? 2 : 1;
        const uint8_t *tb = m->tiles + rt * ng * 384;
        for (size_t i = 0; i < nr * ng * 16; i++) { /* table values (codebook + 128) */
            const __m512i raw = _mm512_maskz_permutexvar_epi8(0x0F0F0F0F0F0F0F0FULL, gi, _mm512_castsi256_si512(_mm256_maskz_loadu_epi8(0xFFFFFF, tb + i * 24)));
            w[i] = _mm512_permutex2var_epi8(t0, _mm512_multishift_epi64_epi8(ms, raw), t1);
        }
        tokens(w, ng, nr, 0, 128.0f, m->scales_f16 + rt * ng * 8, 0, nt, aq, sum, scale, y, rt * 8, m->rows);
    }
}
#else
void zinc_gemm_tcq3(const ZincTcqMatrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    for (size_t t = 0; t < nt; t++) zinc_gemv_tcq3_avx512(m, aq[t], sum[t], scale[t], y[t]);
}
#endif
#else
/* no AVX-512 + GFNI: one gemv a token (bpx.zig does not call these then) */
void zinc_gemm_bp3(const QuarryBp3Matrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    for (size_t t = 0; t < nt; t++) quarry_gemv_bp3_avx512(m, aq[t], sum[t], scale[t], y[t]);
}
void zinc_gemm_q4(const ZincQ4Matrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    for (size_t t = 0; t < nt; t++) zinc_gemv_q4_avx512(m, aq[t], sum[t], scale[t], y[t]);
}
void zinc_gemm_tcq3(const ZincTcqMatrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    for (size_t t = 0; t < nt; t++) zinc_gemv_tcq3_avx512(m, aq[t], sum[t], scale[t], y[t]);
}
#endif
