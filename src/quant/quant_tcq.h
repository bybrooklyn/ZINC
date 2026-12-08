#pragma once
#include <stddef.h>
#include <stdint.h>

/* tcq3 experts (xmat.Kind.tcq3, docs/30 "tcqs7"): BP3-sized tiles (8 rows x 128 weights,
 * 384 bytes, f16 scale a row and group). Step s (columns 8s..8s+7) is the 24 bytes at 24 s, a
 * tail-biting 192-bit stream: weight (r, j) is at position p = 8 r + j and its 7-bit state is
 * bits [3p - 5, 3p + 2) mod 192 (bit b in byte b / 8). w = s (table[state] - 128). */
typedef struct {
    size_t rows;
    size_t cols;
    size_t n_groups;
    size_t n_row_tiles;
    const uint8_t *tiles;
    const uint16_t *scales_f16;
    const uint8_t *table; /* 128 entries: the codebook + 128 */
} ZincTcqMatrix;

void zinc_gemv_tcq3_oracle(const ZincTcqMatrix *m, const int8_t *aq, const int32_t *sum_a, const float *act_scale, float *out_y);
void zinc_gemv_tcq3_avx512(const ZincTcqMatrix *m, const int8_t *aq, const int32_t *sum_a, const float *act_scale, float *out_y);
