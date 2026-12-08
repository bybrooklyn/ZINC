// Routed experts straight from the experts file's tiles (BP2, BP3, Q4, Q8: 8 rows x 128, an
// f16 scale a row and group), int8 activations with a sum and scale per 64 (bpx.quantAct).
// The arithmetic of the CPU oracles: per half y_h += (as ws) (dot - zp sum); y = y_0 + y_1.
// A simdgroup a row tile: lane = row (0-7) + 8 x quarter (steps q, q+4 of each half).

static inline uint tile_bytes(uint k) { return k == 2 ? 256 : k == 3 ? 384 : k == 4 ? 512 : 1024; }
static inline float zp_of(uint k) { return k == 2 ? 1.5f : k == 3 ? 3.5f : k == 4 ? 7.5f : 127.f; }

// row rr's 8 codes of step s, dotted with x[0..8)
static inline int step_dot(uint k, device const uchar *t, uint s, uint rr, device const char *x) {
    int d = 0;
    uint half_ = rr >> 2, lr = rr & 3;
    if (k == 8) {
        for (uint b = 0; b < 8; b++) d += int(t[s * 64 + rr * 8 + b]) * int(x[b]);
    } else if (k == 4) {
        for (uint b = 0; b < 8; b++) d += int((t[s * 32 + rr * 4 + b / 2] >> (4 * (b & 1))) & 15) * int(x[b]);
    } else {
        uint np = k == 3 ? 3 : 2;
        device const uchar *sub = t + s * (np * 8) + half_ * (np * 4);
        for (uint q = 0; q < np; q++) {
            uint p = sub[4 * q + lr];
            int e = 0;
            for (uint b = 0; b < 8; b++) e += ((p >> b) & 1) ? int(x[b]) : 0;
            d += e * int(1u << q);
        }
    }
    return d;
}

static inline void mx_tile(uint k, device const uchar *data, device const ushort *sc, device const char *aq, device const int *sum,
                           device const float *as, device float *y, uint rows, uint ng, uint rt, uint lane) {
    uint rr = lane & 7, qt = lane >> 3, tb = tile_bytes(k);
    float zp = zp_of(k), acc[2] = { 0.f, 0.f };
    for (uint g = 0; g < ng; g++) {
        device const uchar *t = data + (size_t(rt) * ng + g) * tb;
        float ws = hf(sc[(size_t(rt) * ng + g) * 8 + rr]);
        for (uint h = 0; h < 2; h++) {
            int d = 0;
            for (uint s = 8 * h + qt; s < 8 * h + 8; s += 4) d += step_dot(k, t, s, rr, aq + g * 128 + s * 8);
            d += simd_shuffle_xor(d, ushort(8));
            d += simd_shuffle_xor(d, ushort(16));
            float gs = as[2 * g + h] * ws;
            float off = zp * float(sum[2 * g + h]);
            float tv = float(d) - off;
            float add = gs * tv;
            acc[h] = acc[h] + add;
        }
    }
    uint r = rt * 8 + rr;
    if (lane < 8 && r < rows) y[r] = acc[0] + acc[1];
}

// one matrix: a threadgroup of 32 a row tile
kernel void k_mx(device const uchar *data [[buffer(0)]], device const ushort *sc [[buffer(1)]], device const char *aq [[buffer(2)]],
                 device const int *sum [[buffer(3)]], device const float *as [[buffer(4)]], device float *y [[buffer(5)]],
                 constant uint &kind [[buffer(6)]], constant uint &rows [[buffer(7)]], constant uint &ng [[buffer(8)]], IDX) {
    mx_tile(kind, data, sc, aq, sum, as, y, rows, ng, bid.x, tid.x);
}

// the selected experts of a layer (grid.y = slot): expert e's tiles at data + e * dstride,
// scales at sc + e * sstride (elements); slot i's activations at aq + i * astride (0: shared),
// its sums and scales at + i * astride / 64; y at + i * rows
kernel void k_mx_sel(device const uchar *data [[buffer(0)]], device const ushort *sc [[buffer(1)]], device const char *aq [[buffer(2)]],
                     device const int *sum [[buffer(3)]], device const float *as [[buffer(4)]], device float *y [[buffer(5)]],
                     device const uint *sel [[buffer(6)]], constant uint &kind [[buffer(7)]], constant uint &rows [[buffer(8)]],
                     constant uint &ng [[buffer(9)]], constant ulong &dstride [[buffer(10)]], constant ulong &sstride [[buffer(11)]],
                     constant uint &astride [[buffer(12)]], IDX) {
    uint i = bid.y, e = sel[i];
    size_t a = size_t(i) * astride;
    mx_tile(kind, data + e * dstride, sc + e * sstride, aq + a, sum + a / 64, as + a / 64, y + size_t(i) * rows, rows, ng, bid.x, tid.x);
}
