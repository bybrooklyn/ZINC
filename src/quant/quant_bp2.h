#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "quant_bp3.h"

#define QUARRY_BP2_GROUP_SIZE 128
#define QUARRY_BP2_GROUP_BYTES 32
#define QUARRY_BP2_ROW_TILE 8
#define QUARRY_BP2_TILE_BYTES (QUARRY_BP2_ROW_TILE * QUARRY_BP2_GROUP_BYTES) /* 256 B */

typedef struct {
    size_t    rows;
    size_t    cols;
    size_t    n_groups;
    size_t    n_row_tiles;
    bool      ternary;      /* true: {-1,0,+1} (zp=1.0), false: 4-level {0..3} (zp=1.5) */
    uint8_t  *planes;
    uint16_t *scales_f16;
    uint16_t *zeros_f16;
} QuarryBp2Matrix;

void quarry_bp2_set_code(QuarryBp2Matrix *mat, size_t r, size_t c, uint8_t code);
void quarry_bp2_quantize_matrix(const float *w, size_t rows, size_t cols, bool ternary,
                                uint8_t *planes, uint16_t *scales_f16, uint16_t *zeros_f16);

void quarry_gemv_bp2_oracle(const QuarryBp2Matrix *mat, const int8_t *aq,
                            const int32_t *sum_a, float act_scale, float *out_y);
void quarry_gemv_bp2_avx512(const QuarryBp2Matrix *mat, const int8_t *aq,
                            const int32_t *sum_a, float act_scale, float *out_y);
