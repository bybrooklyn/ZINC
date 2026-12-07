/* Batched BP3 / Q4 kernels: each 8x128 tile is decoded once and applied to nt tokens, with the
 * arithmetic of gemv_bp3_avx512.c / gemv_q4_avx512.c, so each token's y equals the gemv's. */
#include "../quant/quant_q4.h"
#include "../quant/quant_bp3.h"

typedef const int8_t *const *Aq;
typedef const int32_t *const *Sums;
typedef float *const *Ys;

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__GFNI__) && defined(__F16C__)
#include <immintrin.h>

enum { NB = 8, MAXG = 32 };

static inline __m256i fold8(__m512i acc, int sh5) {
    __m512i s = _mm512_add_epi32(acc, _mm512_shuffle_epi32(acc, (_MM_PERM_ENUM)0xB1));
    return _mm512_cvtepi64_epi32(sh5 ? _mm512_srai_epi32(s, 5) : s);
}

/* nr row tiles (w: per tile ng groups x 16 steps of decoded codes) against nb tokens, ns
 * dpbusd chains a (tile, token): the integer sums do not depend on how they are split. */
static inline __attribute__((always_inline)) void tile(const __m512i *w, size_t ng, int nr, int nb, int ns, int sh5, float zp,
        const uint16_t *sb, const uint16_t *zb, Aq aq, Sums sum, const float *scale, Ys y, size_t r0, size_t rows) {
    __m256 yv[2][NB];
    for (int r = 0; r < nr; r++) for (int t = 0; t < nb; t++) yv[r][t] = _mm256_setzero_ps();
    for (size_t g = 0; g < ng; g++) {
        __m512i acc[2][NB][2];
        for (int r = 0; r < nr; r++) for (int t = 0; t < nb; t++) for (int k = 0; k < ns; k++) acc[r][t][k] = _mm512_setzero_si512();
        for (int s = 0; s < 16; s += ns) {
            for (int k = 0; k < ns; k++) {
                __m512i wr[2];
                for (int r = 0; r < nr; r++) wr[r] = _mm512_load_si512(w + (size_t)r * ng * 16 + g * 16 + s + k);
                for (int t = 0; t < nb; t++) {
                    __m512i a = _mm512_broadcastq_epi64(_mm_loadl_epi64((const __m128i *)(aq[t] + g * 128 + (s + k) * 8)));
                    for (int r = 0; r < nr; r++) acc[r][t][k] = _mm512_dpbusd_epi32(acc[r][t][k], wr[r], a);
                }
            }
        }
        for (int r = 0; r < nr; r++) {
            const size_t si = (size_t)r * ng * 8 + g * 8;
            __m256 sc = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(sb + si)));
            for (int t = 0; t < nb; t++) {
                __m512i a = ns == 2 ? _mm512_add_epi32(acc[r][t][0], acc[r][t][1]) : acc[r][t][0];
                __m256 tf = _mm256_cvtepi32_ps(fold8(a, sh5));
                __m256 gs = _mm256_mul_ps(_mm256_set1_ps(scale[t]), sc);
                __m256 off = zb
                    ? _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(zb + si))), _mm256_set1_ps((float)sum[t][g]))
                    : _mm256_set1_ps(zp * (float)sum[t][g]);
                yv[r][t] = _mm256_add_ps(yv[r][t], _mm256_mul_ps(gs, _mm256_sub_ps(tf, off)));
            }
        }
    }
    for (int r = 0; r < nr; r++) {
        const size_t q = r0 + 8 * (size_t)r;
        for (int t = 0; t < nb; t++) {
            if (q + 8 <= rows) _mm256_storeu_ps(y[t] + q, yv[r][t]);
            else _mm256_mask_storeu_ps(y[t] + q, (__mmask8)((1u << (rows - q)) - 1), yv[r][t]);
        }
    }
}

#define TILE(nr, nb, ns) tile(w, ng, nr, nb, ns, sh5, zp, sb, zb, aq + t, sum + t, scale + t, y + t, r0, rows)

/* All nt tokens through nr (1 or 2) decoded row tiles. */
static void tokens(const __m512i *w, size_t ng, int nr, int sh5, float zp, const uint16_t *sb, const uint16_t *zb,
                   size_t nt, Aq aq, Sums sum, const float *scale, Ys y, size_t r0, size_t rows) {
    size_t t = 0;
    if (nr == 2) {
        for (; t + 4 <= nt; t += 4) TILE(2, 4, 1);
        if (t + 2 <= nt) { TILE(2, 2, 2); t += 2; }
        if (t < nt) TILE(2, 1, 2);
        return;
    }
    for (; t + NB <= nt; t += NB) TILE(1, NB, 2);
    if (t + 4 <= nt) { TILE(1, 4, 2); t += 4; }
    if (t + 2 <= nt) { TILE(1, 2, 2); t += 2; }
    if (t < nt) TILE(1, 1, 2);
}

void qwen4_gemm_bp3(const QuarryBp3Matrix *m, size_t nt, Aq aq, Sums sum, const float *scale, Ys y) {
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

void qwen4_gemm_q4(const Qwen4Q4Matrix *m, size_t nt, Aq aq, Sums sum, const float *scale, Ys y) {
    const size_t ng = m->n_groups, nrt = m->n_row_tiles;
    if (ng > MAXG) {
        for (size_t t = 0; t < nt; t++) qwen4_gemv_q4_avx512(m, aq[t], sum[t], scale[t], y[t]);
        return;
    }
    const __m512i mask_lo = _mm512_set1_epi16(0x000F);
    alignas(64) __m512i w[2 * MAXG * 16];
    for (size_t rt = 0; rt < nrt; rt += 2) {
        const int nr = rt + 1 < nrt ? 2 : 1;
        const uint8_t *tb = m->nibbles + rt * ng * QWEN4_Q4_TILE_BYTES;
        for (size_t i = 0; i < nr * ng * 16; i++) {
            __m512i w16 = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *)(tb + i * 32)));
            __m512i hi  = _mm512_slli_epi16(_mm512_srli_epi16(w16, 4), 8);
            w[i] = _mm512_or_si512(_mm512_and_si512(w16, mask_lo), hi);
        }
        const uint16_t *zb = m->zeros_f16 ? m->zeros_f16 + rt * ng * 8 : 0;
        tokens(w, ng, nr, 0, 7.5f, m->scales_f16 + rt * ng * 8, zb, nt, aq, sum, scale, y, rt * 8, m->rows);
    }
}
#else
/* no AVX-512 + GFNI: one gemv a token (bpx.zig does not call these then) */
void qwen4_gemm_bp3(const QuarryBp3Matrix *m, size_t nt, Aq aq, Sums sum, const float *scale, Ys y) {
    for (size_t t = 0; t < nt; t++) quarry_gemv_bp3_avx512(m, aq[t], sum[t], scale[t], y[t]);
}
void qwen4_gemm_q4(const Qwen4Q4Matrix *m, size_t nt, Aq aq, Sums sum, const float *scale, Ys y) {
    for (size_t t = 0; t < nt; t++) qwen4_gemv_q4_avx512(m, aq[t], sum[t], scale[t], y[t]);
}
#endif
