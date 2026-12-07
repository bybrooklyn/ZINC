#ifndef ZINC_QUANT_Q8_H
#define ZINC_QUANT_Q8_H

#include <stddef.h>
#include <stdint.h>
#include "quant_bp2.h"

/*
 * 8-row x 128-col tiles of 8-bit codes (1 KiB a tile): step s (8 cols) at tile + s * 64,
 * row r at bytes r * 8 .. r * 8 + 7 (col s*8 + b at byte b). w = scale (code - 127).
 */
#define ZINC_Q8_TILE_BYTES 1024u

typedef struct {
    size_t    rows, cols, n_groups, n_row_tiles;
    uint8_t  *codes;
    uint16_t *scales_f16;
    uint16_t *zeros_f16; // must be null (zp 127)
} ZincQ8Matrix;

/* Activations as int8 with a sum and a scale per 64 values (bpx.quantAct). */
void zinc_gemv_q8_oracle(const ZincQ8Matrix *m, const int8_t *aq, const int32_t *sum, const float *scale, float *y);
void zinc_gemv_q8_avx512(const ZincQ8Matrix *m, const int8_t *aq, const int32_t *sum, const float *scale, float *y);
void zinc_gemm_q8(const ZincQ8Matrix *m, size_t nt, const int8_t *const *aq, const int32_t *const *sum,
                  const float *const *scale, float *const *y);

/* BP2 (zp 1.5, no zeros) with per-64 activations: the expert kernels' form of gemv_bp2. */
void zinc_gemv_bp2g_oracle(const QuarryBp2Matrix *m, const int8_t *aq, const int32_t *sum, const float *scale, float *y);
void zinc_gemv_bp2g_avx512(const QuarryBp2Matrix *m, const int8_t *aq, const int32_t *sum, const float *scale, float *y);

#endif
