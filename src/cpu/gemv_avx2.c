/* AVX2 expert kernels (x86-64-v3 class: AVX2 + F16C): the scalar oracles' math in the same
 * order, so results are bit-identical. One 8-row tile at a time: dots in vector lanes (one
 * lane a row), scaled per group as the oracle scales them; per-64 activation halves keep
 * separate float accumulators and are summed at the end, exactly as the oracles do.
 * BP2/BP3 plane bytes are spread into epi16 lanes (one lane a row) with pshufb, codes formed
 * by shifting the planes down a bit a step, dotted with maddubs (codes <= 7: no saturation),
 * widened to epi32 every 4 steps (epi16 headroom: 4*8 bits*7*127 < 2^15). Q4 codes <= 15 go
 * the same route. Q8 codes reach 255, where maddubs would saturate, so they widen first and
 * use madd_epi16. */
#include "../quant/quant_bp3.h"
#include "../quant/quant_q4.h"
#include "../quant/quant_q8.h"
#include <math.h>
#include <string.h>
#if defined(__AVX2__) && defined(__F16C__)
#include <immintrin.h>
#endif

#if defined(__AVX2__) && defined(__F16C__)

/* BP3 step (24 B): half0 = planes 0,4,8 (rows 0-3); half1 in the load at sub+12 indexes byte
 * 12+4p+r, i.e. offsets 4p+r of that load. BP2 step (16 B): one load, half1 at 8+4p+r. */
static const uint8_t shf_bp3b[3][2][16] = {
    { { 0, -1, 1, -1, 2, -1, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1 }, { 0, -1, 1, -1, 2, -1, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1 } },
    { { 4, -1, 5, -1, 6, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1 }, { 4, -1, 5, -1, 6, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1 } },
    { { 8, -1, 9, -1, 10, -1, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1 }, { 8, -1, 9, -1, 10, -1, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1 } },
};
static const uint8_t shf_bp2b[2][2][16] = {
    { { 0, -1, 1, -1, 2, -1, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1 }, { 8, -1, 9, -1, 10, -1, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1 } },
    { { 4, -1, 5, -1, 6, -1, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1 }, { 12, -1, 13, -1, 14, -1, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1 } },
};

static inline __m128i shf3(int p, int rg) { return _mm_loadu_si128((const __m128i *)shf_bp3b[p][rg]); }
static inline __m128i shf2(int p, int rg) { return _mm_loadu_si128((const __m128i *)shf_bp2b[p][rg]); }

static inline __m256 apply_half(__m256 y, __m256i dots, const uint16_t *sc, const uint16_t *ze,
                                float as, float zp, int32_t sum) {
    const __m256 ws = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)sc));
    const __m256 gs = _mm256_mul_ps(_mm256_set1_ps(as), ws);
    __m256 off;
    if (ze)
        off = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)ze)), _mm256_set1_ps((float)sum));
    else
        off = _mm256_mul_ps(_mm256_set1_ps(zp), _mm256_set1_ps((float)sum));
    return _mm256_add_ps(y, _mm256_mul_ps(gs, _mm256_sub_ps(_mm256_cvtepi32_ps(dots), off)));
}

static inline void store8(__m256 y, float *out, size_t r0, size_t rows) {
    if (r0 + 8 <= rows) {
        _mm256_storeu_ps(out + r0, y);
    } else {
        float tmp[8];
        _mm256_storeu_ps(tmp, y);
        for (size_t k = 0; r0 + k < rows; k++) out[r0 + k] = tmp[k];
    }
}

/* one bitplane style (nb = 2 or 3 planes) over a whole matrix: per64 halves
 * (act_scale/sum_a are the per-64 arrays) or one scale and sum a group (BP2 quarry).
 * 256-bit form: epi16 lanes [rows 0-3 (lo128) | rows 4-7 (hi128)] per plane byte, codes by
 * shifting a bit a step, dotted with madd_epi16 against the epi32 broadcast activation
 * (madd pairs (code,0) lanes, so each epi32 lane is one row's running dot). */
static inline __m256i spread256(__m128i lo, __m128i hi, int p, int nb, int shift) {
    __m128i a = _mm_shuffle_epi8(lo, nb == 3 ? shf3(p, 0) : shf2(p, 0));
    __m128i b = _mm_shuffle_epi8(hi, nb == 3 ? shf3(p, 1) : shf2(p, 1));
    if (shift) { a = _mm_slli_epi16(a, shift); b = _mm_slli_epi16(b, shift); }
    return _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
}

static void bits_gemv(const uint8_t *planes, const uint16_t *scales, const uint16_t *zeros,
                      size_t rows, size_t ng, size_t nrt, size_t tb, int nb, int per64,
                      const int8_t *aq, const int32_t *sum_a, const float *act_scale, float zp_def,
                      float *out_y) {
    const __m256i m1 = _mm256_set1_epi16(1), m2 = _mm256_set1_epi16(2), m4 = _mm256_set1_epi16(4);
    for (size_t rt = 0; rt < nrt; rt++) {
        __m256 ylo = _mm256_setzero_ps(), yhi = _mm256_setzero_ps();
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = planes + (rt * ng + g) * tb;
            const int8_t *ag = aq + g * 128;
            const size_t si = (rt * ng + g) * 8;
            __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
            for (size_t s = 0; s < 16; s++) {
                const uint8_t *sub = tile + s * (nb == 3 ? 24 : 16);
                const __m128i l0 = _mm_loadu_si128((const __m128i *)sub);
                // sub+12+16 overruns the last sub-step by 4 B, but the shuffle only
                // indexes bytes 0..11 of l1 (plane bytes 12..23 of the step), so on
                // the last step copy those 12 in-tile bytes and zero-fill the rest.
                __m128i l1 = l0;
                if (nb == 3) {
                    if (s == 15) {
                        uint8_t tail[16] = {0};
                        memcpy(tail, sub + 12, 12);
                        l1 = _mm_loadu_si128((const __m128i *)tail);
                    } else {
                        l1 = _mm_loadu_si128((const __m128i *)(sub + 12));
                    }
                }
                __m256i e0 = spread256(l0, l1, 0, nb, 0);
                __m256i e1 = spread256(l0, l1, 1, nb, 1);
                __m256i e2 = nb == 3 ? spread256(l0, l1, 2, nb, 2) : e0;
                __m256i a = per64 ? (s < 8 ? acc0 : acc1) : acc0;
                for (int b = 0; b < 8; b++) {
                    /* codes in epi16 lanes (odd lanes zero): maddubs against the epi8
                     * broadcast pairs (code,0) into epi16 row products, widened per row. */
                    __m256i ab = _mm256_set1_epi8(ag[s * 8 + b]);
                    __m256i c = _mm256_or_si256(_mm256_and_si256(e0, m1), _mm256_and_si256(e1, m2));
                    if (nb == 3) c = _mm256_or_si256(c, _mm256_and_si256(e2, m4));
                    __m256i prod = _mm256_maddubs_epi16(c, ab);
                    __m256i wide = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_cvtepi16_epi32(_mm256_castsi256_si128(prod))),
                        _mm_cvtepi16_epi32(_mm256_extracti128_si256(prod, 1)), 1);
                    a = _mm256_add_epi32(a, wide);
                    e0 = _mm256_srli_epi16(e0, 1);
                    e1 = _mm256_srli_epi16(e1, 1);
                    if (nb == 3) e2 = _mm256_srli_epi16(e2, 1);
                }
                if (per64 && s >= 8) acc1 = a; else acc0 = a;
            }
            const uint16_t *ze = zeros ? zeros + si : 0;
            if (per64) {
                ylo = apply_half(ylo, acc0, scales + si, ze, act_scale[2 * g], zp_def, sum_a[2 * g]);
                yhi = apply_half(yhi, acc1, scales + si, ze, act_scale[2 * g + 1], zp_def, sum_a[2 * g + 1]);
            } else {
                ylo = apply_half(ylo, acc0, scales + si, ze, act_scale[0], zp_def, sum_a[g]);
            }
        }
        store8(per64 ? _mm256_add_ps(ylo, yhi) : ylo, out_y, rt * 8, rows);
    }
}

void quarry_gemv_bp3_avx2(const QuarryBp3Matrix *mat, const int8_t *aq, const int32_t *sum_a,
                          const float *act_scale, float *out_y) {
    bits_gemv(mat->planes, mat->scales_f16, mat->zeros_f16, mat->rows, mat->n_groups, mat->n_row_tiles,
              QUARRY_BP3_TILE_BYTES, 3, 1, aq, sum_a, act_scale, 3.5f, out_y);
}

void quarry_gemv_bp2_avx2(const QuarryBp2Matrix *mat, const int8_t *aq, const int32_t *sum_a,
                          float act_scale, float *out_y) {
    const float as = act_scale;
    bits_gemv(mat->planes, mat->scales_f16, mat->zeros_f16, mat->rows, mat->n_groups, mat->n_row_tiles,
              QUARRY_BP2_TILE_BYTES, 2, 0, aq, sum_a, &as, mat->ternary ? 1.0f : 1.5f, out_y);
}

void zinc_gemv_bp2g_avx2(const QuarryBp2Matrix *mat, const int8_t *aq, const int32_t *sum_a,
                         const float *scale, float *out_y) {
    bits_gemv(mat->planes, mat->scales_f16, 0, mat->rows, mat->n_groups, mat->n_row_tiles,
              QUARRY_BP2_TILE_BYTES, 2, 1, aq, sum_a, scale, 1.5f, out_y);
}

/* Q4: codes <= 15 plain maddubs. chunk acc lanes: [r c0-3, r c4-7] pairs. */
static inline __m256i q4_combine(__m256i lo, __m256i hi) {
    const __m256i ev256 = _mm256_permutevar8x32_epi32(lo, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6));
    const __m256i od256 = _mm256_permutevar8x32_epi32(lo, _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7));
    const __m256i evh256 = _mm256_permutevar8x32_epi32(hi, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6));
    const __m256i odh256 = _mm256_permutevar8x32_epi32(hi, _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7));
    const __m128i ev = _mm256_castsi256_si128(_mm256_add_epi32(ev256, od256));
    const __m128i evh = _mm256_castsi256_si128(_mm256_add_epi32(evh256, odh256));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(ev), evh, 1);
}

void zinc_gemv_q4_avx2(const ZincQ4Matrix *mat, const int8_t *aq, const int32_t *sum_a,
                       const float *act_scale, float *out_y) {
    const size_t rows = mat->rows, ng = mat->n_groups, nrt = mat->n_row_tiles;
    const __m256i lo16 = _mm256_set1_epi16(0x000F), ones = _mm256_set1_epi16(1);
    for (size_t rt = 0; rt < nrt; rt++) {
        __m256 ylo = _mm256_setzero_ps(), yhi = _mm256_setzero_ps();
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = mat->nibbles + (rt * ng + g) * ZINC_Q4_TILE_BYTES;
            const int8_t *ag = aq + g * 128;
            const size_t si = (rt * ng + g) * 8;
            __m256i acc[2][2] = {};
            for (size_t s = 0; s < 16; s++) {
                const int ah = (int)(s >> 3);
                const __m256i act = _mm256_set1_epi64x((long long)(*(const int64_t *)(ag + s * 8)));
                for (int half = 0; half < 2; half++) {
                    const __m128i raw = _mm_loadu_si128((const __m128i *)(tile + s * 32 + half * 16));
                    const __m256i w = _mm256_cvtepu8_epi16(raw);
                    const __m256i c = _mm256_or_si256(_mm256_and_si256(w, lo16),
                                                      _mm256_slli_epi16(_mm256_srli_epi16(w, 4), 8));
                    acc[ah][half] = _mm256_add_epi32(acc[ah][half],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(c, act), ones));
                }
            }
            const uint16_t *ze = mat->zeros_f16 ? mat->zeros_f16 + si : 0;
            ylo = apply_half(ylo, q4_combine(acc[0][0], acc[0][1]), mat->scales_f16 + si, ze,
                             act_scale[2 * g], 7.5f, sum_a[2 * g]);
            yhi = apply_half(yhi, q4_combine(acc[1][0], acc[1][1]), mat->scales_f16 + si, ze,
                             act_scale[2 * g + 1], 7.5f, sum_a[2 * g + 1]);
        }
        store8(_mm256_add_ps(ylo, yhi), out_y, rt * 8, rows);
    }
}

/* Q8: codes to epi16 first (maddubs would saturate at code 255). acc[half][row pair]:
 * epi32 lanes [r0: 4 col pairs, r1: 4 col pairs]. */
void zinc_gemv_q8_avx2(const ZincQ8Matrix *mat, const int8_t *aq, const int32_t *sum_a,
                       const float *act_scale, float *out_y) {
    const size_t rows = mat->rows, ng = mat->n_groups, nrt = mat->n_row_tiles;
    for (size_t rt = 0; rt < nrt; rt++) {
        __m256 ylo = _mm256_setzero_ps(), yhi = _mm256_setzero_ps();
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = mat->codes + (rt * ng + g) * ZINC_Q8_TILE_BYTES;
            const int8_t *ag = aq + g * 128;
            const size_t si = (rt * ng + g) * 8;
            __m256i acc[2][4] = {};
            for (size_t s = 0; s < 16; s++) {
                const int ah = (int)(s >> 3);
                const __m256i acts = _mm256_cvtepi8_epi16(_mm_set1_epi64x((long long)(*(const int64_t *)(ag + s * 8))));
                for (int rp = 0; rp < 4; rp++) {
                    const __m256i codes = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(tile + s * 64 + rp * 16)));
                    acc[ah][rp] = _mm256_add_epi32(acc[ah][rp], _mm256_madd_epi16(codes, acts));
                }
            }
            __m256i dots[2];
            for (int ah = 0; ah < 2; ah++) {
                int32_t all[8] = {};
                for (int rp = 0; rp < 4; rp++) {
                    int32_t tmp[8];
                    _mm256_storeu_si256((__m256i *)tmp, acc[ah][rp]);
                    all[2 * rp] = tmp[0] + tmp[1] + tmp[2] + tmp[3];
                    all[2 * rp + 1] = tmp[4] + tmp[5] + tmp[6] + tmp[7];
                }
                dots[ah] = _mm256_loadu_si256((const __m256i *)all);
            }
            ylo = apply_half(ylo, dots[0], mat->scales_f16 + si, 0, act_scale[2 * g], 127.0f, sum_a[2 * g]);
            yhi = apply_half(yhi, dots[1], mat->scales_f16 + si, 0, act_scale[2 * g + 1], 127.0f, sum_a[2 * g + 1]);
        }
        store8(_mm256_add_ps(ylo, yhi), out_y, rt * 8, rows);
    }
}

/* Activation quantization (per 64), as zinc_quantize_act_g64: exact round half away from
 * zero by floor(|x|+0.5) with the sign put back (round_ps would be nearest-even). */
void zinc_quantize_act_g64_avx2(const float *x, size_t cols, int8_t *aq, int32_t *sum, float *scale) {
    const size_t na = 2 * ((cols + 127) / 128);
    memset(aq, 0, na * 64);
    const __m256i sign = _mm256_set1_epi32((int32_t)0x80000000u);
    for (size_t g = 0; g < na; g++) {
        const size_t s = g * 64;
        size_t n = s < cols ? cols - s : 0;
        if (n > 64) n = 64;
        if (n < 64) {
            float m = 0.0f;
            for (size_t i = 0; i < n; i++) {
                const float ax = fabsf(x[s + i]);
                m = ax > m ? ax : m;
            }
            const float inv = m == 0.0f ? 0.0f : 127.0f / m;
            int32_t t = 0;
            for (size_t i = 0; i < n; i++) {
                float q = roundf(x[s + i] * inv);
                q = q < -127.0f ? -127.0f : q > 127.0f ? 127.0f : q;
                aq[s + i] = (int8_t)q;
                t += (int32_t)q;
            }
            sum[g] = t;
            scale[g] = m / 127.0f;
            continue;
        }
        __m256 mx = _mm256_setzero_ps();
        for (int i = 0; i < 64; i += 8) {
            const __m256 v = _mm256_loadu_ps(x + s + i);
            mx = _mm256_max_ps(mx, _mm256_andnot_ps(_mm256_castsi256_ps(sign), v));
        }
        __m128 lo = _mm256_castps256_ps128(mx), hi = _mm256_extractf128_ps(mx, 1);
        __m128 m2 = _mm_max_ps(lo, hi);
        m2 = _mm_max_ps(m2, _mm_shuffle_ps(m2, m2, 0x4E));
        m2 = _mm_max_ps(m2, _mm_shuffle_ps(m2, m2, 0xB1));
        const float m = _mm_cvtss_f32(m2);
        const float inv = m == 0.0f ? 0.0f : 127.0f / m;
        const __m256 invv = _mm256_set1_ps(inv);
        const __m256 halfv = _mm256_set1_ps(0.5f);
        const __m256 lov = _mm256_set1_ps(-127.0f), hiv = _mm256_set1_ps(127.0f);
        __m256i tot = _mm256_setzero_si256();
        __m256i qv[8];
        for (int j = 0; j < 8; j++) {
            const __m256 v = _mm256_loadu_ps(x + s + j * 8);
            const __m256 prod = _mm256_mul_ps(v, invv);
            const __m256 ax = _mm256_andnot_ps(_mm256_castsi256_ps(sign), prod);
            __m256 rmag = _mm256_floor_ps(_mm256_add_ps(ax, halfv));
            rmag = _mm256_min_ps(rmag, _mm256_set1_ps(127.0f));
            const __m256 sgn = _mm256_and_ps(prod, _mm256_castsi256_ps(sign));
            __m256 q = _mm256_or_ps(rmag, sgn);
            q = _mm256_max_ps(q, lov);
            q = _mm256_min_ps(q, hiv);
            qv[j] = _mm256_cvtps_epi32(q);
            tot = _mm256_add_epi32(tot, qv[j]);
        }
        /* packs_epi32 leaves [lo128, hi128] interleave; store the four 128-bit pieces of
         * each 16-wide pack in order: 0-15 from qv0-3's low halves, 16-31 their high halves
         * is wrong -- p0 = [qv0.lo, qv1.lo, qv0.hi, qv1.hi] as epi16; storing p0,p1,p2,p3
         * epi16 packs in group order then fixing lanes is fragile, so store per 8 instead. */
        for (int j = 0; j < 8; j++) {
            int32_t qi[8];
            _mm256_storeu_si256((__m256i *)qi, qv[j]);
            for (int k = 0; k < 8; k++) aq[s + j * 8 + k] = (int8_t)qi[k];
        }
        const __m128i tlo = _mm256_castsi256_si128(tot), thi = _mm256_extracti128_si256(tot, 1);
        const __m128i ts = _mm_add_epi32(tlo, thi);
        const __m128i th = _mm_add_epi32(ts, _mm_shuffle_epi32(ts, 0x4E));
        sum[g] = _mm_cvtsi128_si32(_mm_add_epi32(th, _mm_shuffle_epi32(th, 0xB1)));
        scale[g] = m / 127.0f;
    }
}

typedef const int8_t *const *Aq;
typedef const int32_t *const *Sums;
typedef const float *const *Scales;
typedef float *const *Ys;

/* Batched forms: one gemv a token (each tile read once a token). The AVX-512 builds decode
 * each tile once for the whole batch; on AVX2 the weights are the smaller cost next to the
 * per-token unpack, so gemv a token is the honest form (bit-identical by construction). */
void zinc_gemm_bp3_avx2(const QuarryBp3Matrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    for (size_t t = 0; t < nt; t++) quarry_gemv_bp3_avx2(m, aq[t], sum[t], scale[t], y[t]);
}
void zinc_gemm_q4_avx2(const ZincQ4Matrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    for (size_t t = 0; t < nt; t++) zinc_gemv_q4_avx2(m, aq[t], sum[t], scale[t], y[t]);
}
void zinc_gemm_bp2g_avx2(const QuarryBp2Matrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    for (size_t t = 0; t < nt; t++) zinc_gemv_bp2g_avx2(m, aq[t], sum[t], scale[t], y[t]);
}
void zinc_gemm_q8_avx2(const ZincQ8Matrix *m, size_t nt, Aq aq, Sums sum, Scales scale, Ys y) {
    for (size_t t = 0; t < nt; t++) zinc_gemv_q8_avx2(m, aq[t], sum[t], scale[t], y[t]);
}

#else
/* non-AVX2 targets (aarch64): the avx2 table is never built there, but the
 * symbols must exist for the x86 builds' link and stay absent here harmlessly:
 * provide oracle fallbacks so any stray reference resolves to scalar math. */
#include "../oracle/gemv_oracle_avx2_fallback.h"
#endif
