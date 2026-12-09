// The int8 copy with a scale per 64 that the fused kernels write (matvec.cu's put64q); after
// exact.glsl.

// write a, b (values base+ln, base+32+ln) and their int8 copy with a scale per 64
void put64q(ptr out_, ptr xq, ptr xs, uint base, uint ln, float a, float b) {
    F32(out_).v[base + ln] = a;
    F32(out_).v[base + 32 + ln] = b;
    float m = warpMax(max(abs(a), abs(b)));
    float iv = m > 0.f ? divRn(127.f, m) : 0.f; // (as CUDA divides: exactly)
    I8(xq).v[base + ln] = int8_t(int(roundEven(a * iv)));
    I8(xq).v[base + 32 + ln] = int8_t(int(roundEven(b * iv)));
    if (ln == 0) F32(xs).v[base / 64] = divRn(m, 127.f);
}
