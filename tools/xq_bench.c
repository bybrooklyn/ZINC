// Expert gemv decode bench: real BP3 (zen5 asm, C) and Q4 kernels against candidate formats
// (BP3 + LUT levels, BP3 + zero points, trellis TCQ8 / TCQ7), 1 and N threads, hot and cold.
// Checks the TCQ kernels against a scalar reference first. Args: threads (8), cold pool MB (1536).
// clang -std=c23 -O3 -march=native -pthread tools/xq_bench.c src/cpu/gemv_bp3_zen5.S
//   src/cpu/gemv_{bp3,q4}_avx512.c src/quant/quant_{bp3,q4}.c src/oracle/gemv_{bp3,q4}_oracle.c -lm
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "../src/cpu/act64.h"
#include "../src/quant/quant_bp3.h"
#include "../src/quant/quant_q4.h"

void quarry_gemv_bp3_zen5_asm(const QuarryBp3Matrix *, const int8_t *, const int32_t *, const float *, float *);
void quarry_gemv_bp3_avx512(const QuarryBp3Matrix *, const int8_t *, const int32_t *, const float *, float *);
void zinc_gemv_q4_avx512(const ZincQ4Matrix *, const int8_t *, const int32_t *, const float *, float *);

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// ---- BP3 + LUT: codes land in bits 0-2 (shuffle puts the planes in bytes 5-7), then vpshufb
static inline __m512i lut_step(const uint8_t *p, __m512i a8, __m512i shuf, __m512i bsel, __m512i lut, __m512i acc) {
    __m256i lo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(p + 0)));
    __m256i hi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(p + 12)));
    __m512i q = _mm512_shuffle_epi8(_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), shuf);
    __m512i c = _mm512_gf2p8affine_epi64_epi8(bsel, q, 0);
    return _mm512_dpbusd_epi32(acc, _mm512_shuffle_epi8(lut, c), a8);
}

static inline __m512 grp(__m512i lo, __m512i hi, const uint16_t *sb, __m512 as, __m512 off, __m512 y) {
    __m512 tf = _mm512_cvtepi32_ps(fold16(lo, hi, 0));
    return _mm512_add_ps(y, _mm512_mul_ps(_mm512_mul_ps(as, ws16(sb)), _mm512_sub_ps(tf, off)));
}

static void gemv_bp3_lut(const QuarryBp3Matrix *m, const int8_t *aq, const int32_t *sum, const float *asc, float *y) {
    static const uint8_t SH[64] = {0x80,0x80,0x80,0x80,0x80,8,4,0, 0x80,0x80,0x80,0x80,0x80,9,5,1, 0x80,0x80,0x80,0x80,0x80,10,6,2, 0x80,0x80,0x80,0x80,0x80,11,7,3,
                                   0x80,0x80,0x80,0x80,0x80,8,4,0, 0x80,0x80,0x80,0x80,0x80,9,5,1, 0x80,0x80,0x80,0x80,0x80,10,6,2, 0x80,0x80,0x80,0x80,0x80,11,7,3};
    uint8_t L[64];
    for (int i = 0; i < 64; i++) L[i] = (uint8_t)((i & 7) * 36 + 2); // any 8 u8 levels
    const __m512i shuf = _mm512_loadu_si512(SH), lut = _mm512_loadu_si512(L);
    const __m512i bsel = _mm512_set1_epi64((long long)0x8040201008040201ULL);
    const __m512 zp = _mm512_set1_ps(128.0f);
    const size_t ng = m->n_groups;
    for (size_t rt = 0; rt + 4 <= m->n_row_tiles; rt += 4) {
        __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        for (size_t g = 0; g < ng; g++) {
            const int64_t *a64 = (const int64_t *)(aq + g * 128);
            __m512i lo[4], hi[4];
            for (int k = 0; k < 4; k++) lo[k] = hi[k] = _mm512_setzero_si512();
            for (size_t s = 0; s < 16; s++) {
                __m512i a8 = _mm512_set1_epi64(a64[s]);
                for (int k = 0; k < 4; k++) {
                    const uint8_t *p = m->planes + ((rt + k) * ng + g) * 384 + s * 24;
                    if (s < 8) lo[k] = lut_step(p, a8, shuf, bsel, lut, lo[k]);
                    else hi[k] = lut_step(p, a8, shuf, bsel, lut, hi[k]);
                }
            }
            __m512 as = dup2f(asc + 2 * g), off = _mm512_mul_ps(zp, dup2i(sum + 2 * g));
            for (int k = 0; k < 4; k++) acc[k] = grp(lo[k], hi[k], m->scales_f16 + ((rt + k) * ng + g) * 8, as, off, acc[k]);
        }
        for (int k = 0; k < 4; k++) _mm256_storeu_ps(y + (rt + k) * 8, halves(acc[k]));
    }
}

// ---- TCQ: bitshift trellis, 3 new bits a weight, state = the last L bits (8: 256-entry u8
// table by two vpermi2b + bit-7 blend; 7: 128 entries, one vpermi2b). Tile = 8 rows x 128:
// step s holds row r's 24 bits at bytes 24s + 3r; a weight's state spans the previous step's
// last byte, so step 0 wraps to step 15 (tail-biting). 384 bytes a tile, as BP3.
static uint8_t TB[256]; // the codebook (u8, zero point 128)

static inline __m512i tcq_dec(__m512i raw, __m512i ms, const __m512i *T, int L8) {
    __m512i st = _mm512_multishift_epi64_epi8(ms, raw);
    __m512i a = _mm512_permutex2var_epi8(T[0], st, T[1]);
    if (!L8) return a;
    __m512i b = _mm512_permutex2var_epi8(T[2], st, T[3]);
    return _mm512_mask_blend_epi8(_mm512_movepi8_mask(st), a, b);
}

static void gemv_tcq(const QuarryBp3Matrix *m, const int8_t *aq, const int32_t *sum, const float *asc, float *y, int L8) {
    // qword r of the gathered vector: [prev byte of row r, its 3 bytes of this step, 0...]
    uint8_t G1[64], G0[64];
    for (int r = 0; r < 8; r++)
        for (int j = 0; j < 8; j++) {
            int k = r * 8 + j;
            G1[k] = j == 0 ? (uint8_t)(2 + 3 * r) : j < 4 ? (uint8_t)(24 + 3 * r + j - 1) : 0;
            G0[k] = j == 0 ? (uint8_t)(64 + 362 - 336 + 3 * r) : j < 4 ? (uint8_t)(3 * r + j - 1) : 0; // a = tile, b = tile + 336
        }
    uint64_t msq = 0;
    for (int j = 0; j < 8; j++) msq |= (uint64_t)(3 * j + 3) << (8 * j);
    const __m512i g1 = _mm512_loadu_si512(G1), g0 = _mm512_loadu_si512(G0), ms = _mm512_set1_epi64((long long)msq);
    const __mmask64 keep = 0x0F0F0F0F0F0F0F0FULL;
    const __m512i T[4] = {_mm512_loadu_si512(TB), _mm512_loadu_si512(TB + 64), _mm512_loadu_si512(TB + 128), _mm512_loadu_si512(TB + 192)};
    const __m512 zp = _mm512_set1_ps(128.0f);
    const size_t ng = m->n_groups;
    for (size_t rt = 0; rt + 4 <= m->n_row_tiles; rt += 4) {
        __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        for (size_t g = 0; g < ng; g++) {
            const int64_t *a64 = (const int64_t *)(aq + g * 128);
            __m512i lo[4], hi[4];
            for (int k = 0; k < 4; k++) lo[k] = hi[k] = _mm512_setzero_si512();
            {
                __m512i a8 = _mm512_set1_epi64(a64[0]);
                for (int k = 0; k < 4; k++) {
                    const uint8_t *t = m->planes + ((rt + k) * ng + g) * 384;
                    __m512i raw = _mm512_maskz_permutex2var_epi8(keep, _mm512_loadu_si512(t), g0, _mm512_loadu_si512(t + 336));
                    lo[k] = _mm512_dpbusd_epi32(lo[k], tcq_dec(raw, ms, T, L8), a8);
                }
            }
            for (size_t s = 1; s < 16; s++) {
                __m512i a8 = _mm512_set1_epi64(a64[s]);
                for (int k = 0; k < 4; k++) {
                    const uint8_t *t = m->planes + ((rt + k) * ng + g) * 384 + s * 24 - 24;
                    __m512i raw = _mm512_maskz_permutexvar_epi8(keep, g1, _mm512_loadu_si512(t));
                    __m512i w = tcq_dec(raw, ms, T, L8);
                    if (s < 8) lo[k] = _mm512_dpbusd_epi32(lo[k], w, a8);
                    else hi[k] = _mm512_dpbusd_epi32(hi[k], w, a8);
                }
            }
            __m512 as = dup2f(asc + 2 * g), off = _mm512_mul_ps(zp, dup2i(sum + 2 * g));
            for (int k = 0; k < 4; k++) acc[k] = grp(lo[k], hi[k], m->scales_f16 + ((rt + k) * ng + g) * 8, as, off, acc[k]);
        }
        for (int k = 0; k < 4; k++) _mm256_storeu_ps(y + (rt + k) * 8, halves(acc[k]));
    }
}
// scalar reference: weight i of row r in a tile has state = stream bits [3i-5, 3i+3) mod 384,
// stream bit 24s + b at byte 24s + 3r + b/8
static int tcq_state(const uint8_t *tile, int r, int i, int L8) {
    int st = 0;
    for (int k = 0; k < 8; k++) {
        int b = ((3 * i - 5 + k) % 384 + 384) % 384, s = b / 24, o = b % 24;
        st |= ((tile[24 * s + 3 * r + o / 8] >> (o % 8)) & 1) << k;
    }
    return L8 ? st : st & 127;
}
static float tcq_ref_row(const QuarryBp3Matrix *m, const int8_t *aq, const int32_t *sum, const float *asc, size_t row, int L8) {
    float y = 0;
    for (size_t g = 0; g < m->n_groups; g++) {
        const uint8_t *t = m->planes + ((row / 8) * m->n_groups + g) * 384;
        float ws = _cvtsh_ss(m->scales_f16[((row / 8) * m->n_groups + g) * 8 + row % 8]);
        for (int h = 0; h < 2; h++) {
            int dot = 0;
            for (int i = 64 * h; i < 64 * h + 64; i++) dot += TB[tcq_state(t, (int)(row % 8), i, L8)] * aq[g * 128 + i];
            y += asc[2 * g + h] * ws * ((float)dot - 128.0f * (float)sum[2 * g + h]);
        }
    }
    return y;
}

static void gemv_tcq8(const QuarryBp3Matrix *m, const int8_t *a, const int32_t *s, const float *c, float *y) { gemv_tcq(m, a, s, c, y, 1); }
static void gemv_tcq7(const QuarryBp3Matrix *m, const int8_t *a, const int32_t *s, const float *c, float *y) { gemv_tcq(m, a, s, c, y, 0); }

// ---- TCQS: the same trellis, but each 8-row x 8-column step is its own tail-biting sequence of
// 64 weights (row-major in the step), so GPTQ can still feed errors forward every 8 columns.
// qword r: [step byte 3r-1 mod 24, bytes 3r..3r+2]; state of weight (r, j): bits [3(8r+j)-5, +L)
static int tcqs_state(const uint8_t *step, int pos, int L8) {
    int st = 0;
    for (int k = 0; k < 8; k++) {
        int b = ((3 * pos - 5 + k) % 192 + 192) % 192;
        st |= ((step[b / 8] >> (b % 8)) & 1) << k;
    }
    return L8 ? st : st & 127;
}
static float tcqs_ref_row(const QuarryBp3Matrix *m, const int8_t *aq, const int32_t *sum, const float *asc, size_t row, int L8) {
    float y = 0;
    for (size_t g = 0; g < m->n_groups; g++) {
        const uint8_t *t = m->planes + ((row / 8) * m->n_groups + g) * 384;
        float ws = _cvtsh_ss(m->scales_f16[((row / 8) * m->n_groups + g) * 8 + row % 8]);
        for (int h = 0; h < 2; h++) {
            int dot = 0;
            for (int i = 64 * h; i < 64 * h + 64; i++) dot += TB[tcqs_state(t + 24 * (i / 8), (int)(row % 8) * 8 + i % 8, L8)] * aq[g * 128 + i];
            y += asc[2 * g + h] * ws * ((float)dot - 128.0f * (float)sum[2 * g + h]);
        }
    }
    return y;
}
static void gemv_tcqs(const QuarryBp3Matrix *m, const int8_t *aq, const int32_t *sum, const float *asc, float *y, int L8) {
    uint8_t GI[64];
    for (int r = 0; r < 8; r++)
        for (int j = 0; j < 8; j++) GI[r * 8 + j] = j == 0 ? (uint8_t)((3 * r + 23) % 24) : j < 4 ? (uint8_t)(3 * r + j - 1) : 0;
    uint64_t msq = 0;
    for (int j = 0; j < 8; j++) msq |= (uint64_t)(3 * j + 3) << (8 * j);
    const __m512i gi = _mm512_loadu_si512(GI), ms = _mm512_set1_epi64((long long)msq);
    const __mmask64 keep = 0x0F0F0F0F0F0F0F0FULL;
    const __m512i T[4] = {_mm512_loadu_si512(TB), _mm512_loadu_si512(TB + 64), _mm512_loadu_si512(TB + 128), _mm512_loadu_si512(TB + 192)};
    const __m512 zp = _mm512_set1_ps(128.0f);
    const size_t ng = m->n_groups;
    for (size_t rt = 0; rt + 4 <= m->n_row_tiles; rt += 4) {
        __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        for (size_t g = 0; g < ng; g++) {
            const int64_t *a64 = (const int64_t *)(aq + g * 128);
            __m512i lo[4], hi[4];
            for (int k = 0; k < 4; k++) lo[k] = hi[k] = _mm512_setzero_si512();
            for (size_t s = 0; s < 16; s++) {
                __m512i a8 = _mm512_set1_epi64(a64[s]);
                for (int k = 0; k < 4; k++) {
                    const uint8_t *t = m->planes + ((rt + k) * ng + g) * 384 + s * 24;
                    __m512i raw = _mm512_maskz_permutexvar_epi8(keep, gi, _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)t)));
                    __m512i w = tcq_dec(raw, ms, T, L8);
                    if (s < 8) lo[k] = _mm512_dpbusd_epi32(lo[k], w, a8);
                    else hi[k] = _mm512_dpbusd_epi32(hi[k], w, a8);
                }
            }
            __m512 as = dup2f(asc + 2 * g), off = _mm512_mul_ps(zp, dup2i(sum + 2 * g));
            for (int k = 0; k < 4; k++) acc[k] = grp(lo[k], hi[k], m->scales_f16 + ((rt + k) * ng + g) * 8, as, off, acc[k]);
        }
        for (int k = 0; k < 4; k++) _mm256_storeu_ps(y + (rt + k) * 8, halves(acc[k]));
    }
}
static void gemv_tcqs8(const QuarryBp3Matrix *m, const int8_t *a, const int32_t *s, const float *c, float *y) { gemv_tcqs(m, a, s, c, y, 1); }
static void gemv_tcqs7(const QuarryBp3Matrix *m, const int8_t *a, const int32_t *s, const float *c, float *y) { gemv_tcqs(m, a, s, c, y, 0); }

// ---- Q4 + LUT: 16 any u8 levels, one vpshufb after the nibble unpack
static void gemv_q4_lut(const ZincQ4Matrix *m, const int8_t *aq, const int32_t *sum, const float *asc, float *y) {
    uint8_t L[64];
    for (int i = 0; i < 64; i++) L[i] = (uint8_t)((i & 15) * 16 + 7);
    const __m512i lut = _mm512_loadu_si512(L), mask_lo = _mm512_set1_epi16(0x000F);
    const __m512 zp = _mm512_set1_ps(128.0f);
    const size_t ng = m->n_groups;
    for (size_t rt = 0; rt + 4 <= m->n_row_tiles; rt += 4) {
        __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        for (size_t g = 0; g < ng; g++) {
            const int64_t *a64 = (const int64_t *)(aq + g * 128);
            __m512i lo[4], hi[4];
            for (int k = 0; k < 4; k++) lo[k] = hi[k] = _mm512_setzero_si512();
            for (size_t s = 0; s < 16; s++) {
                __m512i a8 = _mm512_set1_epi64(a64[s]);
                for (int k = 0; k < 4; k++) {
                    __m256i raw = _mm256_loadu_si256((const __m256i *)(m->nibbles + ((rt + k) * ng + g) * 512 + s * 32));
                    __m512i w16 = _mm512_cvtepu8_epi16(raw);
                    __m512i c = _mm512_or_si512(_mm512_and_si512(w16, mask_lo), _mm512_slli_epi16(_mm512_srli_epi16(w16, 4), 8));
                    __m512i w = _mm512_shuffle_epi8(lut, c);
                    if (s < 8) lo[k] = _mm512_dpbusd_epi32(lo[k], w, a8);
                    else hi[k] = _mm512_dpbusd_epi32(hi[k], w, a8);
                }
            }
            __m512 as = dup2f(asc + 2 * g), off = _mm512_mul_ps(zp, dup2i(sum + 2 * g));
            for (int k = 0; k < 4; k++) acc[k] = grp(lo[k], hi[k], m->scales_f16 + ((rt + k) * ng + g) * 8, as, off, acc[k]);
        }
        for (int k = 0; k < 4; k++) _mm256_storeu_ps(y + (rt + k) * 8, halves(acc[k]));
    }
}

// ---- harness
enum { BP3_ASM, BP3_C, BP3_ZP, BP3_LUT, TCQ8, TCQ7, TCQS8, TCQS7, Q4, Q4_LUT, NK };
static const char *NAME[NK] = {"bp3 zen5 asm", "bp3 C", "bp3 C + zero pts", "bp3 + LUT", "tcq8 (L=8)", "tcq7 (L=7)", "tcqs8 (step seqs)", "tcqs7 (step seqs)", "q4 (down shape)", "q4 + LUT"};

typedef struct { size_t rows, cols, data, scales; } Shape;
static Shape shape(int k) {
    int q4 = k == Q4 || k == Q4_LUT;
    Shape s = q4 ? (Shape){2048, 512, 0, 0} : (Shape){1024, 2048, 0, 0};
    s.data = s.rows * s.cols * (q4 ? 4 : 3) / 8;
    s.scales = s.rows * s.cols / 128 * 2;
    return s;
}
static size_t mbytes(int k) { Shape s = shape(k); return (s.data + s.scales + 64 + 4095) & ~(size_t)4095; }

static uint8_t *pool_;
static size_t pool_bytes;
static int8_t aq[2048];
static int32_t sums[32];
static float ascl[32];

static void run1(int k, uint8_t *base) {
    Shape s = shape(k);
    float y[2048];
    uint16_t *sc = (uint16_t *)(base + s.data + 64);
    QuarryBp3Matrix b = {s.rows, s.cols, s.cols / 128, s.rows / 8, base, sc, 0};
    switch (k) {
    case BP3_ASM: quarry_gemv_bp3_zen5_asm(&b, aq, sums, ascl, y); break;
    case BP3_C: quarry_gemv_bp3_avx512(&b, aq, sums, ascl, y); break;
    case BP3_ZP: b.zeros_f16 = sc; quarry_gemv_bp3_avx512(&b, aq, sums, ascl, y); break; // zeros: the scales' bytes, for cost only
    case BP3_LUT: gemv_bp3_lut(&b, aq, sums, ascl, y); break;
    case TCQ8: gemv_tcq8(&b, aq, sums, ascl, y); break;
    case TCQ7: gemv_tcq7(&b, aq, sums, ascl, y); break;
    case TCQS8: gemv_tcqs8(&b, aq, sums, ascl, y); break;
    case TCQS7: gemv_tcqs7(&b, aq, sums, ascl, y); break;
    case Q4_LUT: { ZincQ4Matrix q = {s.rows, s.cols, s.cols / 128, s.rows / 8, base, sc, 0}; gemv_q4_lut(&q, aq, sums, ascl, y); } break;
    case Q4: { ZincQ4Matrix q = {s.rows, s.cols, s.cols / 128, s.rows / 8, base, sc, 0}; zinc_gemv_q4_avx512(&q, aq, sums, ascl, y); } break;
    }
    __asm__ volatile("" ::"r"(y[0]) : "memory");
}

typedef struct { int k, tid, nt, cold, reps; pthread_barrier_t *bar; double *t; } Job;
static void *worker(void *p) {
    Job *j = p;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(j->tid, &cs);
    pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    size_t mb = mbytes(j->k), nm = pool_bytes / mb, per = nm / j->nt;
    size_t *ord = malloc(per * sizeof *ord);
    for (size_t i = 0; i < per; i++) ord[i] = j->tid * per + i;
    unsigned x = 12345u + j->tid;
    for (size_t i = per; i > 1; i--) { x = x * 1103515245u + 12345u; size_t r = x % i, t = ord[i - 1]; ord[i - 1] = ord[r]; ord[r] = t; }
    size_t n = j->cold ? per : 64;
    for (int r = 0; r < j->reps; r++) {
        pthread_barrier_wait(j->bar);
        double t0 = now();
        for (size_t i = 0; i < n; i++) run1(j->k, pool_ + (j->cold ? ord[i] : ord[0]) * mb);
        double dt = now() - t0;
        pthread_barrier_wait(j->bar);
        if (j->tid == 0 || dt > j->t[r]) j->t[r] = dt;
        pthread_barrier_wait(j->bar);
    }
    free(ord);
    return 0;
}

// seconds per matrix (min over reps of the slowest thread), all threads at once
static double measure(int k, int nt, int cold, int reps) {
    pthread_t th[64];
    Job jb[64];
    double t[64] = {0};
    pthread_barrier_t bar;
    pthread_barrier_init(&bar, 0, nt);
    for (int i = 0; i < nt; i++) { jb[i] = (Job){k, i, nt, cold, reps, &bar, t}; pthread_create(&th[i], 0, worker, &jb[i]); }
    for (int i = 0; i < nt; i++) pthread_join(th[i], 0);
    pthread_barrier_destroy(&bar);
    double best = 1e9;
    for (int r = 0; r < reps; r++) if (t[r] < best) best = t[r];
    size_t per = pool_bytes / mbytes(k) / nt, n = cold ? per : 64;
    return best / n;
}

int main(int argc, char **argv) {
    int nt = argc > 1 ? atoi(argv[1]) : 8;
    size_t mb = argc > 2 ? (size_t)atoi(argv[2]) : 1536;
    pool_bytes = mb << 20;
    pool_ = aligned_alloc(4096, pool_bytes + 4096);
    for (size_t i = 0; i < pool_bytes + 4096; i += 8) { uint64_t v = i * 0x9E3779B97F4A7C15ULL; v ^= v >> 29; memcpy(pool_ + i, &v, 8); }
    for (size_t i = 0; i < pool_bytes; i += 2) *(uint16_t *)(pool_ + i) &= 0x3BFF; // finite f16 scales anywhere
    for (int i = 0; i < 2048; i++) aq[i] = (int8_t)(i * 7 % 255 - 127);
    for (int i = 0; i < 32; i++) { sums[i] = 100 + i; ascl[i] = 0.01f; }
    for (int i = 0; i < 256; i++) TB[i] = (uint8_t)(i * 167 + 13);
    { // the TCQ kernels against the scalar reference
        Shape sh = shape(TCQ8);
        uint16_t *sc = (uint16_t *)(pool_ + sh.data + 64);
        QuarryBp3Matrix b = {sh.rows, sh.cols, sh.cols / 128, sh.rows / 8, pool_, sc, 0};
        static float y[1024];
        for (int L8 = 0; L8 < 2; L8++) {
            gemv_tcq(&b, aq, sums, ascl, y, L8);
            double md = 0;
            for (size_t r = 0; r < 64; r++) { double d = fabs(y[r] - tcq_ref_row(&b, aq, sums, ascl, r, L8)) / (fabs(y[r]) + 1); if (d > md) md = d; }
            printf("tcq%d kernel vs scalar reference: max rel diff %.2e\n", L8 ? 8 : 7, md);
            gemv_tcqs(&b, aq, sums, ascl, y, L8);
            md = 0;
            for (size_t r = 0; r < 64; r++) { double d = fabs(y[r] - tcqs_ref_row(&b, aq, sums, ascl, r, L8)) / (fabs(y[r]) + 1); if (d > md) md = d; }
            printf("tcqs%d kernel vs scalar reference: max rel diff %.2e\n", L8 ? 8 : 7, md);
        }
    }
    printf("expert gemv, %d threads, cold pool %zu MB; us a matrix (GB/s of weights+scales, all threads)\n", nt, mb);
    printf("%-18s %16s %16s %16s %16s\n", "kernel", "hot 1T", "hot NT", "cold 1T", "cold NT");
    double res[NK][4];
    for (int round = 0; round < 3; round++)
        for (int k = 0; k < NK; k++) {
            int cfg[4][2] = {{1, 0}, {nt, 0}, {1, 1}, {nt, 1}};
            for (int c = 0; c < 4; c++) {
                double s = measure(k, cfg[c][0], cfg[c][1], cfg[c][1] ? 2 : 20);
                if (round == 0 || s < res[k][c]) res[k][c] = s;
            }
        }
    for (int k = 0; k < NK; k++) {
        printf("%-18s", NAME[k]);
        Shape s = shape(k);
        int ths[4] = {1, nt, 1, nt};
        for (int c = 0; c < 4; c++) printf("  %7.1f (%5.1f)", res[k][c] * 1e6, (s.data + s.scales) * ths[c] / res[k][c] / 1e9);
        printf("\n");
    }
    return 0;
}
