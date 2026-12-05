#ifndef QWEN4_QUANT_Q4_H
#define QWEN4_QUANT_Q4_H

#include <stddef.h>
#include <stdint.h>

#define QWEN4_Q4_GROUP_SIZE  128u
#define QWEN4_Q4_GROUP_BYTES 64u   // 128 x 4-bit nibbles = 64 bytes (4.000 bpw)
#define QWEN4_Q4_ROW_TILE    8u
#define QWEN4_Q4_TILE_BYTES  (QWEN4_Q4_ROW_TILE * QWEN4_Q4_GROUP_BYTES) // 512 B = 8 cache lines

static inline size_t qwen4_q4_num_groups(size_t cols) { return (cols + 127u) / 128u; }
static inline size_t qwen4_q4_num_row_tiles(size_t rows) { return (rows + 7u) / 8u; }
static inline size_t qwen4_q4_data_bytes(size_t rows, size_t cols) {
    return qwen4_q4_num_row_tiles(rows) * qwen4_q4_num_groups(cols) * QWEN4_Q4_TILE_BYTES;
}
static inline size_t qwen4_q4_scales_count(size_t rows, size_t cols) {
    return qwen4_q4_num_row_tiles(rows) * qwen4_q4_num_groups(cols) * QWEN4_Q4_ROW_TILE;
}

/*
 * 8-row x 128-col tiled 4-bit nibble layout (512 B per tile):
 *   16 steps (s = 0..15, 8 cols per step = 64 weights per tile = 32 bytes/step):
 *   For step s at tile + s * 32, row r in 0..7 occupies 4 bytes:
 *     byte k (k=0..3): low nibble = col (s*8 + 2*k), high nibble = col (s*8 + 2*k + 1)
 */
typedef struct {
    size_t    rows, cols, n_groups, n_row_tiles;
    uint8_t  *nibbles;
    uint16_t *scales_f16;
    uint16_t *zeros_f16; // nullable -> symmetric zp = 7.5f
} Qwen4Q4Matrix;

void qwen4_q4_quantize_matrix(const float *w, size_t rows, size_t cols, bool asym,
                              uint8_t *out_nibbles, uint16_t *out_scales, uint16_t *out_zeros);

void qwen4_gemv_q4_oracle(const Qwen4Q4Matrix *mat, const int8_t *aq, const int32_t *sum_a, float act_scale, float *out_y);
void qwen4_gemv_q4_avx512(const Qwen4Q4Matrix *mat, const int8_t *aq, const int32_t *sum_a, float act_scale, float *out_y);

#endif
