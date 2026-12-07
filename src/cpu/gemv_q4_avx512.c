#include "../quant/quant_q4.h"
#include "../quant/quant_bp3.h"

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__F16C__)
#include <immintrin.h>

#include "act64.h"

/* Unpack 32 bytes (8 rows x 8 nibbles) -> 64 unsigned bytes [c0,c1,...,c7] per row, then 1 vpdpbusd! */
static inline __m512i step_q4_8x8(const uint8_t * restrict p, __m512i act8, __m512i mask_lo, __m512i acc) {
    __m256i raw = _mm256_loadu_si256((const __m256i *)p);
    __m512i w16 = _mm512_cvtepu8_epi16(raw);                           // [b0, 0, b1, 0, ...]
    __m512i hi  = _mm512_slli_epi16(_mm512_srli_epi16(w16, 4), 8);     // [0, hi0, 0, hi1, ...]
    __m512i c   = _mm512_or_si512(_mm512_and_si512(w16, mask_lo), hi); // [lo0, hi0, lo1, hi1, ...]
    return _mm512_dpbusd_epi32(acc, c, act8);
}

/* one group of a row tile: y += (as ws) (dot - zp sum) in 16 lanes */
static inline __m512 group(__m512i lo, __m512i hi, const uint16_t *sb, const uint16_t *zb, __m512 as, __m512 s16, __m512 off, __m512 y) {
    __m512 tf = _mm512_cvtepi32_ps(fold16(lo, hi, 0));
    __m512 gs = _mm512_mul_ps(as, ws16(sb));
    if (zb) off = _mm512_mul_ps(ws16(zb), s16);
    return _mm512_add_ps(y, _mm512_mul_ps(gs, _mm512_sub_ps(tf, off)));
}

void zinc_gemv_q4_avx512(const ZincQ4Matrix *mat,
                          const int8_t * restrict aq,
                          const int32_t * restrict sum_a,
                          const float * restrict act_scale,
                          float * restrict out_y) {
    const __m512i mask_lo = _mm512_set1_epi16(0x000F);
    const __m512  zp      = _mm512_set1_ps(7.5f);

    const size_t rows = mat->rows, ng = mat->n_groups, nrt = mat->n_row_tiles;
    const uint8_t  * restrict nib    = mat->nibbles;
    const uint16_t * restrict scales = mat->scales_f16;
    const uint16_t * restrict zeros  = mat->zeros_f16;

    size_t rt = 0;
    for (; (rt + 4) * 8 <= rows; rt += 4) {
        const uint8_t *tb[4] = { nib + (rt+0)*ng*512, nib + (rt+1)*ng*512, nib + (rt+2)*ng*512, nib + (rt+3)*ng*512 };
        __m512 y[4] = { _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps() };
        for (size_t g = 0; g < ng; g++) {
            const int64_t *ag64 = (const int64_t *)(aq + g * 128);
            __m512i lo[4], hi[4];
            for (int k = 0; k < 4; k++) lo[k] = hi[k] = _mm512_setzero_si512();
            for (size_t s = 0; s < 8; s++) {
                __m512i a8 = _mm512_set1_epi64(ag64[s]);
                for (int k = 0; k < 4; k++) lo[k] = step_q4_8x8(tb[k] + g*512 + s*32, a8, mask_lo, lo[k]);
            }
            for (size_t s = 8; s < 16; s++) {
                __m512i a8 = _mm512_set1_epi64(ag64[s]);
                for (int k = 0; k < 4; k++) hi[k] = step_q4_8x8(tb[k] + g*512 + s*32, a8, mask_lo, hi[k]);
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
            const uint8_t *p = nib + (rt * ng + g) * 512;
            __m512i lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();
            for (size_t s = 0; s < 8; s++) lo = step_q4_8x8(p + s * 32, _mm512_set1_epi64(ag64[s]), mask_lo, lo);
            for (size_t s = 8; s < 16; s++) hi = step_q4_8x8(p + s * 32, _mm512_set1_epi64(ag64[s]), mask_lo, hi);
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

void zinc_gemv_q4_avx512(const ZincQ4Matrix *mat,
                          const int8_t * restrict aq,
                          const int32_t * restrict sum_a,
                          const float * restrict act_scale,
                          float * restrict out_y) {
    const size_t ng = mat->n_groups;
    const __m128i ones = _mm_set1_epi16(1);
    for (size_t r = 0; r < mat->rows; r++) {
        size_t rt = r / 8, rr = r % 8;
        float acc[2] = { 0.0f, 0.0f };
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *tile = mat->nibbles + (rt * ng + g) * 512;
            const int8_t  *ag   = aq + g * 128;
            for (size_t h = 0; h < 2; h++) {
                __m128i vsum = _mm_setzero_si128();
                for (size_t step = 8 * h; step < 8 * h + 8; step++) {
                    const uint8_t *sub = tile + step * 32 + rr * 4;
                    uint8_t w8[8] = {
                        (uint8_t)(sub[0] & 0xF), (uint8_t)(sub[0] >> 4),
                        (uint8_t)(sub[1] & 0xF), (uint8_t)(sub[1] >> 4),
                        (uint8_t)(sub[2] & 0xF), (uint8_t)(sub[2] >> 4),
                        (uint8_t)(sub[3] & 0xF), (uint8_t)(sub[3] >> 4),
                    };
                    __m128i vw = _mm_loadl_epi64((const __m128i *)w8);
                    __m128i va = _mm_loadl_epi64((const __m128i *)(ag + step * 8));
                    vsum = _mm_add_epi32(vsum, _mm_madd_epi16(_mm_maddubs_epi16(vw, va), ones));
                }
                int32_t tmp[4];
                _mm_storeu_si128((__m128i *)tmp, vsum);
                int32_t dot = tmp[0] + tmp[1];
                size_t si = (rt * ng + g) * 8 + rr;
                float ws = quarry_f16_to_f32(mat->scales_f16[si]);
                float zp = mat->zeros_f16 ? quarry_f16_to_f32(mat->zeros_f16[si]) : 7.5f;
                acc[h] = acc[h] + (act_scale[2 * g + h] * ws) * ((float)dot - zp * (float)sum_a[2 * g + h]);
            }
        }
        out_y[r] = acc[0] + acc[1];
    }
}
#else
void zinc_gemv_q4_avx512(const ZincQ4Matrix *mat, const int8_t *aq,
                          const int32_t *sum_a, const float *act_scale, float *out_y) {
    zinc_gemv_q4_oracle(mat, aq, sum_a, act_scale, out_y);
}
#endif
