// y = W x and Y[t] = W X[t]: float weights (bf16, f16, f32), int8 rows with f16 scales per
// 64 (q8) or per 2^gl (q8g), and int8 x int8 (q8q8). As matvec.cu.
enum { BF16, F16, F32 };

template <int E> static inline float elem(device const uchar *w, size_t i) {
    if (E == F32) return ((device const float *)w)[i];
    ushort b = ((device const ushort *)w)[i];
    return E == BF16 ? bf(b) : hf(b);
}

// partial dot of a row: elements t, t+n, ... (8 at a time when cols % 8 == 0)
template <int E> static inline float row_part(device const uchar *w, device const float *x, size_t row, uint cols, uint t, uint n) {
    float acc = 0.f;
    size_t base = row * cols;
    if (E != F32 && (cols & 7) == 0) {
        device const ushort *r = (device const ushort *)w + base;
        for (uint j = t; j < cols / 8; j += n) {
            for (uint k = 0; k < 8; k++) acc += (E == BF16 ? bf(r[8 * j + k]) : hf(r[8 * j + k])) * x[8 * j + k];
        }
    } else {
        for (uint j = t; j < cols; j += n) acc += elem<E>(w, base + j) * x[j];
    }
    return acc;
}

template <int E> static inline void warp_rows(device const uchar *w, device const float *x, device float *y, uint rows, uint cols, uint b, uint t, uint bd) {
    uint row = (b * bd + t) / 32, lane = t & 31;
    if (row >= rows) return;
    float s = simd_sum(row_part<E>(w, x, row, cols, lane, 32));
    if (lane == 0) y[row] = s;
}

template <int E> static inline void block_rows(device const uchar *w, device const float *x, device float *y, uint cols, uint b, uint t, uint bd, threadgroup float *part) {
    float s = block_sum(row_part<E>(w, x, b, cols, t, bd), part, t, bd);
    if (t == 0) y[b] = s;
}

#define NT 8
template <int E> static inline void warp_rows_n(device const uchar *w, device const float *x, device float *y, uint rows, uint cols, uint n, uint3 bid, uint t, uint bd) {
    uint row = (bid.x * bd + t) / 32, lane = t & 31, t0 = bid.y * NT;
    if (row >= rows || t0 >= n) return;
    uint nt = min(uint(NT), n - t0);
    float acc[NT];
    for (int k = 0; k < NT; k++) acc[k] = 0.f;
    size_t base = size_t(row) * cols;
    for (uint j = lane; j < cols; j += 32) {
        float wv = elem<E>(w, base + j);
        for (uint k = 0; k < nt; k++) acc[k] += wv * x[size_t(t0 + k) * cols + j];
    }
    for (uint k = 0; k < NT; k++) {
        float s = simd_sum(acc[k]);
        if (lane == 0 && k < nt) y[size_t(t0 + k) * rows + row] = s;
    }
}

// written out, not by macro: the HAL reads each signature from this text
kernel void mv_warp_bf16(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                           constant uint &r [[buffer(3)]], constant uint &c [[buffer(4)]], IDX) {
    warp_rows<BF16>(w, x, y, r, c, bid.x, tid.x, bdim.x);
}
kernel void mv_block_bf16(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                            constant uint &r [[buffer(3)]], constant uint &c [[buffer(4)]], IDX) {
    threadgroup float part[32];
    block_rows<BF16>(w, x, y, c, bid.x, tid.x, bdim.x, part);
}
kernel void mm_bf16(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                      constant uint &r [[buffer(3)]], constant uint &c [[buffer(4)]], constant uint &n [[buffer(5)]], IDX) {
    warp_rows_n<BF16>(w, x, y, r, c, n, bid, tid.x, bdim.x);
}
kernel void mv_warp_f16(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                           constant uint &r [[buffer(3)]], constant uint &c [[buffer(4)]], IDX) {
    warp_rows<F16>(w, x, y, r, c, bid.x, tid.x, bdim.x);
}
kernel void mv_block_f16(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                            constant uint &r [[buffer(3)]], constant uint &c [[buffer(4)]], IDX) {
    threadgroup float part[32];
    block_rows<F16>(w, x, y, c, bid.x, tid.x, bdim.x, part);
}
kernel void mm_f16(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                      constant uint &r [[buffer(3)]], constant uint &c [[buffer(4)]], constant uint &n [[buffer(5)]], IDX) {
    warp_rows_n<F16>(w, x, y, r, c, n, bid, tid.x, bdim.x);
}
kernel void mv_warp_f32(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                           constant uint &r [[buffer(3)]], constant uint &c [[buffer(4)]], IDX) {
    warp_rows<F32>(w, x, y, r, c, bid.x, tid.x, bdim.x);
}
kernel void mv_block_f32(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                            constant uint &r [[buffer(3)]], constant uint &c [[buffer(4)]], IDX) {
    threadgroup float part[32];
    block_rows<F32>(w, x, y, c, bid.x, tid.x, bdim.x, part);
}
kernel void mm_f32(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                      constant uint &r [[buffer(3)]], constant uint &c [[buffer(4)]], constant uint &n [[buffer(5)]], IDX) {
    warp_rows_n<F32>(w, x, y, r, c, n, bid, tid.x, bdim.x);
}

// int8 rows: cols bytes then f16 scales (one per 2^gl), padded to 16 bytes
static inline size_t q8g_row_bytes(uint cols, uint gl) { return (size_t(cols) + (cols >> gl) * 2 + 15) & ~size_t(15); }

static inline float row_part_q8(device const uchar *w, device const float *x, size_t row, uint cols, uint gl, uint t, uint n) {
    device const char *r = (device const char *)(w + row * q8g_row_bytes(cols, gl));
    device const ushort *sc = (device const ushort *)(w + row * q8g_row_bytes(cols, gl) + cols);
    float acc = 0.f;
    for (uint j = t; j < cols / 16; j += n) {
        float part = 0.f;
        for (uint k = 0; k < 16; k++) part += float(r[16 * j + k]) * x[16 * j + k];
        acc += hf(sc[(j << 4) >> gl]) * part;
    }
    return acc;
}

static inline void q8_rows_n(device const uchar *w, device const float *x, device float *y, uint rows, uint cols, uint n, uint gl, uint3 bid, uint t, uint bd) {
    uint row = (bid.x * bd + t) / 32, lane = t & 31, t0 = bid.y * NT;
    if (row >= rows || t0 >= n) return;
    uint nt = min(uint(NT), n - t0);
    device const char *r = (device const char *)(w + row * q8g_row_bytes(cols, gl));
    device const ushort *sc = (device const ushort *)(w + row * q8g_row_bytes(cols, gl) + cols);
    float acc[NT];
    for (int k = 0; k < NT; k++) acc[k] = 0.f;
    for (uint j = lane; j < cols / 16; j += 32) {
        float s = hf(sc[(j << 4) >> gl]);
        for (uint k = 0; k < nt; k++) {
            device const float *xx = x + size_t(t0 + k) * cols + 16 * j;
            float part = 0.f;
            for (uint i = 0; i < 16; i++) part += float(r[16 * j + i]) * xx[i];
            acc[k] += s * part;
        }
    }
    for (uint k = 0; k < NT; k++) {
        float s = simd_sum(acc[k]);
        if (lane == 0 && k < nt) y[size_t(t0 + k) * rows + row] = s;
    }
}

kernel void mv_warp_q8(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                       constant uint &rows [[buffer(3)]], constant uint &cols [[buffer(4)]], IDX) {
    uint row = (bid.x * bdim.x + tid.x) / 32, lane = tid.x & 31;
    if (row >= rows) return;
    float s = simd_sum(row_part_q8(w, x, row, cols, 6, lane, 32));
    if (lane == 0) y[row] = s;
}
kernel void mv_block_q8(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                        constant uint &rows [[buffer(3)]], constant uint &cols [[buffer(4)]], IDX) {
    threadgroup float part[32];
    float s = block_sum(row_part_q8(w, x, bid.x, cols, 6, tid.x, bdim.x), part, tid.x, bdim.x);
    if (tid.x == 0) y[bid.x] = s;
}
kernel void mm_q8(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                  constant uint &rows [[buffer(3)]], constant uint &cols [[buffer(4)]], constant uint &n [[buffer(5)]], IDX) {
    q8_rows_n(w, x, y, rows, cols, n, 6, bid, tid.x, bdim.x);
}
kernel void mv_warp_q8g(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                        constant uint &rows [[buffer(3)]], constant uint &cols [[buffer(4)]], constant uint &gl [[buffer(5)]], IDX) {
    uint row = (bid.x * bdim.x + tid.x) / 32, lane = tid.x & 31;
    if (row >= rows) return;
    float s = simd_sum(row_part_q8(w, x, row, cols, gl, lane, 32));
    if (lane == 0) y[row] = s;
}
kernel void mv_block_q8g(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                         constant uint &rows [[buffer(3)]], constant uint &cols [[buffer(4)]], constant uint &gl [[buffer(5)]], IDX) {
    threadgroup float part[32];
    float s = block_sum(row_part_q8(w, x, bid.x, cols, gl, tid.x, bdim.x), part, tid.x, bdim.x);
    if (tid.x == 0) y[bid.x] = s;
}
kernel void mm_q8g(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                   constant uint &rows [[buffer(3)]], constant uint &cols [[buffer(4)]], constant uint &n [[buffer(5)]],
                   constant uint &gl [[buffer(6)]], IDX) {
    q8_rows_n(w, x, y, rows, cols, n, gl, bid, tid.x, bdim.x);
}

// x as int8 with one f32 scale per 64 (a simdgroup a group, 2 values a lane)
kernel void k_quant_x(device const float *x [[buffer(0)]], device char *xq [[buffer(1)]], device float *xs [[buffer(2)]],
                      constant uint &cols [[buffer(3)]], IDX) {
    uint g = bid.x * (bdim.x / 32) + tid.x / 32, lane = tid.x & 31;
    if (g * 64 >= cols) return;
    float a = x[g * 64 + lane], b = x[g * 64 + 32 + lane];
    float m = simd_max(max(fabs(a), fabs(b)));
    float inv = m > 0.f ? 127.f / m : 0.f;
    xq[g * 64 + lane] = char(rint(a * inv));
    xq[g * 64 + 32 + lane] = char(rint(b * inv));
    if (lane == 0) xs[g] = m / 127.f;
}

static inline float row_part_q8q8(device const uchar *w, device const char *xq, device const float *xs, size_t row, uint cols, uint t, uint n) {
    device const char *r = (device const char *)(w + row * q8g_row_bytes(cols, 6));
    device const ushort *sc = (device const ushort *)(w + row * q8g_row_bytes(cols, 6) + cols);
    float acc = 0.f;
    for (uint j = t; j < cols / 16; j += n) {
        int d = 0;
        for (uint k = 0; k < 16; k++) d += int(r[16 * j + k]) * int(xq[16 * j + k]);
        acc += hf(sc[j / 4]) * xs[j / 4] * float(d);
    }
    return acc;
}
kernel void mv_warp_q8q8(device const uchar *w [[buffer(0)]], device const char *xq [[buffer(1)]], device const float *xs [[buffer(2)]],
                         device float *y [[buffer(3)]], constant uint &rows [[buffer(4)]], constant uint &cols [[buffer(5)]], IDX) {
    uint row = (bid.x * bdim.x + tid.x) / 32, lane = tid.x & 31;
    if (row >= rows) return;
    float s = simd_sum(row_part_q8q8(w, xq, xs, row, cols, lane, 32));
    if (lane == 0) y[row] = s;
}
kernel void mv_block_q8q8(device const uchar *w [[buffer(0)]], device const char *xq [[buffer(1)]], device const float *xs [[buffer(2)]],
                          device float *y [[buffer(3)]], constant uint &rows [[buffer(4)]], constant uint &cols [[buffer(5)]], IDX) {
    threadgroup float part[32];
    float s = block_sum(row_part_q8q8(w, xq, xs, bid.x, cols, tid.x, bdim.x), part, tid.x, bdim.x);
    if (tid.x == 0) y[bid.x] = s;
}
