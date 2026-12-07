#ifndef QUARRY_QUANT_BP3_H
#define QUARRY_QUANT_BP3_H

#include <stddef.h>
#include <stdint.h>

#define QUARRY_BP3_GROUP_SIZE  128u
#define QUARRY_BP3_GROUP_BYTES 48u
#define QUARRY_BP3_ROW_TILE    8u
#define QUARRY_BP3_TILE_BYTES  (QUARRY_BP3_ROW_TILE * QUARRY_BP3_GROUP_BYTES)

float    quarry_f16_to_f32(uint16_t h);
uint16_t quarry_f32_to_f16(float f);

static inline size_t quarry_bp3_num_groups(size_t cols) { return (cols + 127u) / 128u; }
static inline size_t quarry_bp3_num_row_tiles(size_t rows) { return (rows + 7u) / 8u; }
static inline size_t quarry_bp3_planes_bytes(size_t rows, size_t cols) {
    return quarry_bp3_num_row_tiles(rows) * quarry_bp3_num_groups(cols) * QUARRY_BP3_TILE_BYTES + 4u;
}
static inline size_t quarry_bp3_scales_count(size_t rows, size_t cols) {
    return quarry_bp3_num_row_tiles(rows) * quarry_bp3_num_groups(cols) * QUARRY_BP3_ROW_TILE;
}

typedef struct {
    size_t    rows, cols, n_groups, n_row_tiles;
    uint8_t  *planes;
    uint16_t *scales_f16;
    uint16_t *zeros_f16;
} QuarryBp3Matrix;

void    quarry_bp3_pack_group(const uint8_t codes[128], uint8_t out_planes[48]);
void    quarry_bp3_unpack_group(const uint8_t planes[48], uint8_t out_codes[128]);
void    quarry_bp3_set_code(QuarryBp3Matrix *mat, size_t r, size_t c, uint8_t code);
uint8_t quarry_bp3_get_code(const QuarryBp3Matrix *mat, size_t r, size_t c);
void    quarry_bp3_quantize_matrix(const float *w, size_t rows, size_t cols, bool asym,
                                   uint8_t *planes, uint16_t *scales, uint16_t *zeros);
void    quarry_bp3_dequantize_matrix(const QuarryBp3Matrix *mat, float *out_w);
float   quarry_quantize_act_i8(const float *x, size_t cols, int8_t *out_aq, int32_t *out_sum_a);
/* BP3 / Q4 activations: sum and scale per 64 values, 2 * n_groups of each */
void    zinc_quantize_act_g64(const float *x, size_t cols, int8_t *aq, int32_t *sum, float *scale);

void quarry_gemv_bp3_oracle(const QuarryBp3Matrix *mat, const int8_t *aq, const int32_t *sum_a, const float *act_scale, float *out_y);
void quarry_gemv_bp3_avx512(const QuarryBp3Matrix *mat, const int8_t *aq, const int32_t *sum_a, const float *act_scale, float *out_y);
void quarry_gemv_bp3_zen5_asm(const QuarryBp3Matrix *mat, const int8_t *aq, const int32_t *sum_a, const float *act_scale, float *out_y);

void quarry_fwht_f32_inplace(float *x, size_t n);
void quarry_fwht_ortho_f32_inplace(float *x, size_t n);

#endif
