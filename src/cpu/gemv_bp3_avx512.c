#include "../quant/quant_bp3.h"

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__GFNI__) && defined(__F16C__)
#include <immintrin.h>

#include "act64.h"

static inline __m512i step8x8(const uint8_t * restrict p, __m512i act8, __m512i shuf, __m512i bsel, __m512i acc) {
    __m256i lo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(p + 0)));
    __m256i hi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(p + 12)));
    __m512i q  = _mm512_shuffle_epi8(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), shuf);
    return _mm512_dpbusd_epi32(acc, _mm512_gf2p8affine_epi64_epi8(bsel, q, 0), act8);
}

/* one group of a row tile: y += (as ws) (dot - zp sum) in 16 lanes */
static inline __m512 group(__m512i lo, __m512i hi, const uint16_t *sb, const uint16_t *zb, __m512 as, __m512 s16, __m512 off, __m512 y) {
    __m512 tf = _mm512_cvtepi32_ps(fold16(lo, hi, 1));
    __m512 gs = _mm512_mul_ps(as, ws16(sb));
    if (zb) off = _mm512_mul_ps(ws16(zb), s16);
    return _mm512_add_ps(y, _mm512_mul_ps(gs, _mm512_sub_ps(tf, off)));
}

void quarry_gemv_bp3_avx512(const QuarryBp3Matrix *mat,
                            const int8_t * restrict aq,
                            const int32_t * restrict sum_a,
                            const float * restrict act_scale,
                            float * restrict out_y) {
    alignas(64) static const uint8_t SHUF[64] = {
         8,4,0, 0x80,0x80,0x80,0x80,0x80,   9,5,1, 0x80,0x80,0x80,0x80,0x80,
        10,6,2, 0x80,0x80,0x80,0x80,0x80,  11,7,3, 0x80,0x80,0x80,0x80,0x80,
         8,4,0, 0x80,0x80,0x80,0x80,0x80,   9,5,1, 0x80,0x80,0x80,0x80,0x80,
        10,6,2, 0x80,0x80,0x80,0x80,0x80,  11,7,3, 0x80,0x80,0x80,0x80,0x80,
    };
    const __m512i shuf = _mm512_load_si512(SHUF);
    const __m512i bsel = _mm512_set1_epi64((long long)0x8040201008040201ULL);
    const __m512  zp   = _mm512_set1_ps(3.5f);

    const size_t rows = mat->rows, ng = mat->n_groups, nrt = mat->n_row_tiles;
    const uint8_t  * restrict planes = mat->planes;
    const uint16_t * restrict scales = mat->scales_f16;
    const uint16_t * restrict zeros  = mat->zeros_f16;

    size_t rt = 0;
    for (; (rt + 4) * 8 <= rows; rt += 4) {
        const uint8_t *tb[4] = { planes + (rt+0)*ng*384, planes + (rt+1)*ng*384, planes + (rt+2)*ng*384, planes + (rt+3)*ng*384 };
        __m512 y[4] = { _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps() };
        for (size_t g = 0; g < ng; g++) {
            const int64_t *ag64 = (const int64_t *)(aq + g * 128);
            __m512i lo[4], hi[4];
            for (int k = 0; k < 4; k++) lo[k] = hi[k] = _mm512_setzero_si512();
            for (size_t s = 0; s < 8; s++) {
                __m512i a8 = _mm512_set1_epi64(ag64[s]);
                for (int k = 0; k < 4; k++) lo[k] = step8x8(tb[k] + g*384 + s*24, a8, shuf, bsel, lo[k]);
            }
            for (size_t s = 8; s < 16; s++) {
                __m512i a8 = _mm512_set1_epi64(ag64[s]);
                for (int k = 0; k < 4; k++) hi[k] = step8x8(tb[k] + g*384 + s*24, a8, shuf, bsel, hi[k]);
            }
            __m512 as = dup2f(act_scale + 2 * g), s16 = dup2i(sum_a + 2 * g), off = _mm512_mul_ps(zp, s16);
            for (int k = 0; k < 4; k++) {
                const size_t si = ((rt + k) * ng + g) * 8;
                y[k] = group(lo[k], hi[k], scales + si, zeros ? zeros + si : 0, as, s16, off, y[k]);
            }
        }
        for (int k = 0; k < 4; k++) _mm256_storeu_ps(out_y + (rt + k) * 8, halves(y[k]));
    }

    for (; rt < nrt; rt++) {
        __m512 y = _mm512_setzero_ps();
        for (size_t g = 0; g < ng; g++) {
            const int64_t *ag64 = (const int64_t *)(aq + g * 128);
            const uint8_t *p = planes + (rt * ng + g) * 384;
            __m512i lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();
            for (size_t s = 0; s < 8; s++) lo = step8x8(p + s * 24, _mm512_set1_epi64(ag64[s]), shuf, bsel, lo);
            for (size_t s = 8; s < 16; s++) hi = step8x8(p + s * 24, _mm512_set1_epi64(ag64[s]), shuf, bsel, hi);
            __m512 as = dup2f(act_scale + 2 * g), s16 = dup2i(sum_a + 2 * g);
            const size_t si = (rt * ng + g) * 8;
            y = group(lo, hi, scales + si, zeros ? zeros + si : 0, as, s16, _mm512_mul_ps(zp, s16), y);
        }
        size_t r0 = rt * 8;
        __m256 y8 = halves(y);
        if (r0 + 8 <= rows) _mm256_storeu_ps(out_y + r0, y8);
        else _mm256_mask_storeu_ps(out_y + r0, (__mmask8)((1u << (rows - r0)) - 1), y8);
    }
}
#elif defined(__AVX2__) && defined(__F16C__)
#include <immintrin.h>

void quarry_gemv_bp3_avx512(const QuarryBp3Matrix *mat,
                            const int8_t * restrict aq,
                            const int32_t * restrict sum_a,
                            const float * restrict act_scale,
                            float * restrict out_y) {
    const size_t ng = mat->n_groups;
    const __m128i ones = _mm_set1_epi16(1);
    for (size_t r = 0; r < mat->rows; r++) {
        size_t rt = r / 8, rr = r % 8, half = rr >> 2, lr = rr & 3;
        float acc[2] = { 0.0f, 0.0f };
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = mat->planes + (rt * ng + g) * QUARRY_BP3_TILE_BYTES;
            const int8_t  *ag   = aq + g * 128;
            for (size_t h = 0; h < 2; h++) {
                __m128i vsum = _mm_setzero_si128();
                for (size_t step = 8 * h; step < 8 * h + 8; step++) {
                    const uint8_t *sub = tile + step * 24 + half * 12;
                    uint8_t p0 = sub[lr], p1 = sub[4 + lr], p2 = sub[8 + lr];
                    uint8_t w8[8];
                    for (unsigned b = 0; b < 8; b++)
                        w8[b] = (uint8_t)(((p0 >> b) & 1u) + 2u * ((p1 >> b) & 1u) + 4u * ((p2 >> b) & 1u));
                    __m128i vw = _mm_loadl_epi64((const __m128i *)w8);
                    __m128i va = _mm_loadl_epi64((const __m128i *)(ag + step * 8));
                    vsum = _mm_add_epi32(vsum, _mm_madd_epi16(_mm_maddubs_epi16(vw, va), ones));
                }
                int32_t tmp[4];
                _mm_storeu_si128((__m128i *)tmp, vsum);
                int32_t dot = tmp[0] + tmp[1];
                size_t si = (rt * ng + g) * 8 + rr;
                float ws = quarry_f16_to_f32(mat->scales_f16[si]);
                float zp = mat->zeros_f16 ? quarry_f16_to_f32(mat->zeros_f16[si]) : 3.5f;
                acc[h] = acc[h] + (act_scale[2 * g + h] * ws) * ((float)dot - zp * (float)sum_a[2 * g + h]);
            }
        }
        out_y[r] = acc[0] + acc[1];
    }
}
#else
void quarry_gemv_bp3_avx512(const QuarryBp3Matrix *mat, const int8_t *aq,
                            const int32_t *sum_a, const float *act_scale, float *out_y) {
    quarry_gemv_bp3_oracle(mat, aq, sum_a, act_scale, out_y);
}
#endif
