/* Per-64 activation scales in the AVX-512 kernels: a group's two 64-value halves keep their
 * own int32 dots (lo, hi), worked on as 16 lanes: rows 0-7 of lo, then rows 0-7 of hi.
 * y8 = lanes 0-7 + lanes 8-15 at the end, as the oracles do. */
#include <immintrin.h>

/* lo, hi: dpbusd sums of 8 rows (2 lanes a row) -> 16 dots, >> 5 for BP3's shifted codes */
static inline __m512i fold16(__m512i lo, __m512i hi, int sh5) {
    const __m512i ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    __m512i a = _mm512_add_epi32(lo, _mm512_shuffle_epi32(lo, (_MM_PERM_ENUM)0xB1));
    __m512i b = _mm512_add_epi32(hi, _mm512_shuffle_epi32(hi, (_MM_PERM_ENUM)0xB1));
    __m512i s = _mm512_permutex2var_epi32(a, ev, b);
    return sh5 ? _mm512_srai_epi32(s, 5) : s;
}

/* [p[0] x8, p[1] x8] */
static inline __m512 dup2(__m128 v) {
    return _mm512_permutexvar_ps(_mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1), _mm512_castps128_ps512(v));
}
static inline __m512 dup2f(const float *p) { return dup2(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i *)p))); }
static inline __m512 dup2i(const int32_t *p) { return dup2(_mm_cvtepi32_ps(_mm_loadl_epi64((const __m128i *)p))); }

/* 8 f16 scales, twice */
static inline __m512 ws16(const uint16_t *p) {
    return _mm512_cvtph_ps(_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)p)));
}

static inline __m256 halves(__m512 y) {
    return _mm256_add_ps(_mm512_castps512_ps256(y), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(y), 1)));
}
