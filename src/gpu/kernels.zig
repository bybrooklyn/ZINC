const std = @import("std");
const hal = @import("hal.zig");

extern "c" fn quarry_f32_to_f16(f: f32) u16;
extern "c" fn quarry_f16_to_f32(h: u16) f32;

/// Production sm_61+ PTX kernels compiled zero-nvcc via CUDA Driver API (libcuda.so.1):
/// Runs natively on Pascal (GTX 1070/1080/1080 Ti), Turing (RTX 20), Ampere (RTX 30),
/// Ada (RTX 40), Hopper (H100), and Blackwell (RTX 50):
/// 1. gemv_f16_f32:  warp-per-row FP16-weight x FP32-act GEMV (trunk, router, shared expert, lm_head)
/// 2. indexer_scan2: QSA 2-bit 128-dim superkey block scorer for 1M sparse attention
const ptx_kernels: [:0]const u8 =
    \\.version 6.4
    \\.target sm_61
    \\.address_size 64
    \\
    \\.visible .entry gemv_f16_f32(
    \\    .param .u64 p_w,
    \\    .param .u64 p_x,
    \\    .param .u64 p_y,
    \\    .param .u32 p_rows,
    \\    .param .u32 p_cols
    \\) {
    \\    .reg .pred %p<3>;
    \\    .reg .b16  %h<2>;
    \\    .reg .b32  %r<8>;
    \\    .reg .f32  %f<6>;
    \\    .reg .b64  %rd<10>;
    \\
    \\    ld.param.u64 %rd1, [p_w];
    \\    ld.param.u64 %rd2, [p_x];
    \\    ld.param.u64 %rd3, [p_y];
    \\    ld.param.u32 %r1,  [p_rows];
    \\    ld.param.u32 %r2,  [p_cols];
    \\
    \\    mov.u32 %r3, %ctaid.x;   // row = blockIdx.x
    \\    setp.ge.u32 %p1, %r3, %r1;
    \\    @%p1 bra EXIT;
    \\
    \\    mov.u32 %r4, %tid.x;     // lane = threadIdx.x (0..31)
    \\    mul.wide.u32 %rd4, %r3, %r2;
    \\    shl.b64 %rd4, %rd4, 1;   // row * cols * 2 bytes
    \\    add.s64 %rd5, %rd1, %rd4;
    \\
    \\    mov.f32 %f1, 0f00000000;
    \\    mov.u32 %r5, %r4;
    \\LOOP:
    \\    setp.ge.u32 %p2, %r5, %r2;
    \\    @%p2 bra REDUCE;
    \\    mul.wide.u32 %rd6, %r5, 2;
    \\    add.s64 %rd7, %rd5, %rd6;
    \\    ld.global.b16 %h1, [%rd7];
    \\    cvt.f32.f16 %f2, %h1;
    \\    mul.wide.u32 %rd8, %r5, 4;
    \\    add.s64 %rd9, %rd2, %rd8;
    \\    ld.global.f32 %f3, [%rd9];
    \\    fma.rn.f32 %f1, %f2, %f3, %f1;
    \\    add.u32 %r5, %r5, 32;
    \\    bra LOOP;
    \\
    \\REDUCE:
    \\    shfl.sync.down.b32 %f4, %f1, 16, 31, 0xffffffff;
    \\    add.f32 %f1, %f1, %f4;
    \\    shfl.sync.down.b32 %f4, %f1, 8, 31, 0xffffffff;
    \\    add.f32 %f1, %f1, %f4;
    \\    shfl.sync.down.b32 %f4, %f1, 4, 31, 0xffffffff;
    \\    add.f32 %f1, %f1, %f4;
    \\    shfl.sync.down.b32 %f4, %f1, 2, 31, 0xffffffff;
    \\    add.f32 %f1, %f1, %f4;
    \\    shfl.sync.down.b32 %f4, %f1, 1, 31, 0xffffffff;
    \\    add.f32 %f1, %f1, %f4;
    \\
    \\    setp.ne.u32 %p1, %r4, 0;
    \\    @%p1 bra EXIT;
    \\    mul.wide.u32 %rd6, %r3, 4;
    \\    add.s64 %rd7, %rd3, %rd6;
    \\    st.global.f32 [%rd7], %f1;
    \\EXIT:
    \\    ret;
    \\}
    \\
    \\.visible .entry indexer_scan2(
    \\    .param .u64 p_keys,
    \\    .param .u64 p_scales,
    \\    .param .u64 p_q,
    \\    .param .u64 p_scores,
    \\    .param .u32 p_nblocks
    \\) {
    \\    .reg .pred %p<3>;
    \\    .reg .b32  %r<14>;
    \\    .reg .f32  %f<10>;
    \\    .reg .b64  %rd<10>;
    \\
    \\    ld.param.u64 %rd1, [p_keys];
    \\    ld.param.u64 %rd2, [p_scales];
    \\    ld.param.u64 %rd3, [p_q];
    \\    ld.param.u64 %rd4, [p_scores];
    \\    ld.param.u32 %r1,  [p_nblocks];
    \\
    \\    mov.u32 %r2, %ctaid.x;
    \\    mov.u32 %r3, %ntid.x;
    \\    mov.u32 %r4, %tid.x;
    \\    mad.lo.s32 %r2, %r2, %r3, %r4; // b = global thread id
    \\    setp.ge.u32 %p1, %r2, %r1;
    \\    @%p1 bra DONE;
    \\
    \\    mul.wide.u32 %rd5, %r2, 32;    // 32 bytes per 128-dim 2-bit superkey
    \\    add.s64 %rd5, %rd1, %rd5;
    \\
    \\    mov.f32 %f1, 0f00000000;
    \\    mov.u32 %r5, 0;
    \\BLOOP:
    \\    setp.ge.u32 %p2, %r5, 32;
    \\    @%p2 bra STORE;
    \\    cvt.u64.u32 %rd6, %r5;
    \\    add.s64 %rd7, %rd5, %rd6;
    \\    ld.global.u8 %r6, [%rd7];
    \\
    \\    // 4 x 2-bit weights in byte %r6: codes {0,1,2,3} -> {-1.5, -0.5, +0.5, +1.5}
    \\    shl.b32 %r7, %r5, 2;           // base dim = byte_idx * 4
    \\    mul.wide.u32 %rd8, %r7, 4;
    \\    add.s64 %rd9, %rd3, %rd8;
    \\
    \\    // sub-lane 0
    \\    and.b32 %r8, %r6, 3;
    \\    cvt.rn.f32.u32 %f2, %r8;
    \\    sub.f32 %f2, %f2, 0f3fc00000;  // -1.5f
    \\    ld.global.f32 %f3, [%rd9 + 0];
    \\    fma.rn.f32 %f1, %f2, %f3, %f1;
    \\
    \\    // sub-lane 1
    \\    shr.u32 %r9, %r6, 2;
    \\    and.b32 %r8, %r9, 3;
    \\    cvt.rn.f32.u32 %f2, %r8;
    \\    sub.f32 %f2, %f2, 0f3fc00000;
    \\    ld.global.f32 %f3, [%rd9 + 4];
    \\    fma.rn.f32 %f1, %f2, %f3, %f1;
    \\
    \\    // sub-lane 2
    \\    shr.u32 %r9, %r6, 4;
    \\    and.b32 %r8, %r9, 3;
    \\    cvt.rn.f32.u32 %f2, %r8;
    \\    sub.f32 %f2, %f2, 0f3fc00000;
    \\    ld.global.f32 %f3, [%rd9 + 8];
    \\    fma.rn.f32 %f1, %f2, %f3, %f1;
    \\
    \\    // sub-lane 3
    \\    shr.u32 %r9, %r6, 6;
    \\    and.b32 %r8, %r9, 3;
    \\    cvt.rn.f32.u32 %f2, %r8;
    \\    sub.f32 %f2, %f2, 0f3fc00000;
    \\    ld.global.f32 %f3, [%rd9 + 12];
    \\    fma.rn.f32 %f1, %f2, %f3, %f1;
    \\
    \\    add.u32 %r5, %r5, 1;
    \\    bra BLOOP;
    \\
    \\STORE:
    \\    mul.wide.u32 %rd6, %r2, 4;
    \\    add.s64 %rd7, %rd2, %rd6;
    \\    ld.global.f32 %f4, [%rd7];
    \\    mul.f32 %f1, %f1, %f4;
    \\    add.s64 %rd8, %rd4, %rd6;
    \\    st.global.f32 [%rd8], %f1;
    \\DONE:
    \\    ret;
    \\}
    \\
    \\.visible .entry rmsnorm_f32(
    \\    .param .u64 p_x,
    \\    .param .u64 p_w,
    \\    .param .u64 p_y,
    \\    .param .u32 p_n
    \\) {
    \\    .reg .pred %p<3>;
    \\    .reg .b32  %r<6>;
    \\    .reg .f32  %f<8>;
    \\    .reg .b64  %rd<8>;
    \\
    \\    ld.param.u64 %rd1, [p_x];
    \\    ld.param.u64 %rd2, [p_w];
    \\    ld.param.u64 %rd3, [p_y];
    \\    ld.param.u32 %r1,  [p_n];
    \\
    \\    mov.u32 %r2, %tid.x; // single warp (32 threads) striding over n
    \\    mov.f32 %f1, 0f00000000;
    \\    mov.u32 %r3, %r2;
    \\SS_LOOP:
    \\    setp.ge.u32 %p1, %r3, %r1;
    \\    @%p1 bra SS_REDUCE;
    \\    mul.wide.u32 %rd4, %r3, 4;
    \\    add.s64 %rd5, %rd1, %rd4;
    \\    ld.global.f32 %f2, [%rd5];
    \\    fma.rn.f32 %f1, %f2, %f2, %f1;
    \\    add.u32 %r3, %r3, 32;
    \\    bra SS_LOOP;
    \\
    \\SS_REDUCE:
    \\    shfl.sync.bfly.b32 %f3, %f1, 16, 31, 0xffffffff;
    \\    add.f32 %f1, %f1, %f3;
    \\    shfl.sync.bfly.b32 %f3, %f1, 8, 31, 0xffffffff;
    \\    add.f32 %f1, %f1, %f3;
    \\    shfl.sync.bfly.b32 %f3, %f1, 4, 31, 0xffffffff;
    \\    add.f32 %f1, %f1, %f3;
    \\    shfl.sync.bfly.b32 %f3, %f1, 2, 31, 0xffffffff;
    \\    add.f32 %f1, %f1, %f3;
    \\    shfl.sync.bfly.b32 %f3, %f1, 1, 31, 0xffffffff;
    \\    add.f32 %f1, %f1, %f3;
    \\
    \\    cvt.rn.f32.u32 %f4, %r1;
    \\    div.rn.f32 %f5, %f1, %f4;
    \\    add.f32 %f5, %f5, 0f358637bd; // + 1e-6f
    \\    rsqrt.approx.f32 %f6, %f5;
    \\
    \\    mov.u32 %r3, %r2;
    \\OUT_LOOP:
    \\    setp.ge.u32 %p2, %r3, %r1;
    \\    @%p2 bra RMS_EXIT;
    \\    mul.wide.u32 %rd4, %r3, 4;
    \\    add.s64 %rd5, %rd1, %rd4;
    \\    add.s64 %rd6, %rd2, %rd4;
    \\    add.s64 %rd7, %rd3, %rd4;
    \\    ld.global.f32 %f2, [%rd5];
    \\    ld.global.f32 %f3, [%rd6];
    \\    mul.f32 %f7, %f2, %f6;
    \\    mul.f32 %f7, %f7, %f3;
    \\    st.global.f32 [%rd7], %f7;
    \\    add.u32 %r3, %r3, 32;
    \\    bra OUT_LOOP;
    \\RMS_EXIT:
    \\    ret;
    \\}
    \\
    \\.visible .entry gemv_i8_dp4a(
    \\    .param .u64 p_w,
    \\    .param .u64 p_x,
    \\    .param .u64 p_scales,
    \\    .param .u64 p_y,
    \\    .param .u32 p_rows,
    \\    .param .u32 p_cols4
    \\) {
    \\    .reg .pred %p<3>;
    \\    .reg .b32  %r<10>;
    \\    .reg .f32  %f<4>;
    \\    .reg .b64  %rd<10>;
    \\
    \\    ld.param.u64 %rd1, [p_w];
    \\    ld.param.u64 %rd2, [p_x];
    \\    ld.param.u64 %rd3, [p_scales];
    \\    ld.param.u64 %rd4, [p_y];
    \\    ld.param.u32 %r1,  [p_rows];
    \\    ld.param.u32 %r2,  [p_cols4]; // cols / 4
    \\
    \\    mov.u32 %r3, %ctaid.x;
    \\    setp.ge.u32 %p1, %r3, %r1;
    \\    @%p1 bra DP_EXIT;
    \\
    \\    mov.u32 %r4, %tid.x;
    \\    mul.wide.u32 %rd5, %r3, %r2;
    \\    shl.b64 %rd5, %rd5, 2;
    \\    add.s64 %rd6, %rd1, %rd5;
    \\
    \\    mov.s32 %r5, 0;
    \\    mov.u32 %r6, %r4;
    \\DP_LOOP:
    \\    setp.ge.u32 %p2, %r6, %r2;
    \\    @%p2 bra DP_RED;
    \\    mul.wide.u32 %rd7, %r6, 4;
    \\    add.s64 %rd8, %rd6, %rd7;
    \\    add.s64 %rd9, %rd2, %rd7;
    \\    ld.global.b32 %r7, [%rd8];
    \\    ld.global.b32 %r8, [%rd9];
    \\    dp4a.s32.s32 %r5, %r7, %r8, %r5;
    \\    add.u32 %r6, %r6, 32;
    \\    bra DP_LOOP;
    \\
    \\DP_RED:
    \\    shfl.sync.down.b32 %r9, %r5, 16, 31, 0xffffffff;
    \\    add.s32 %r5, %r5, %r9;
    \\    shfl.sync.down.b32 %r9, %r5, 8, 31, 0xffffffff;
    \\    add.s32 %r5, %r5, %r9;
    \\    shfl.sync.down.b32 %r9, %r5, 4, 31, 0xffffffff;
    \\    add.s32 %r5, %r5, %r9;
    \\    shfl.sync.down.b32 %r9, %r5, 2, 31, 0xffffffff;
    \\    add.s32 %r5, %r5, %r9;
    \\    shfl.sync.down.b32 %r9, %r5, 1, 31, 0xffffffff;
    \\    add.s32 %r5, %r5, %r9;
    \\
    \\    setp.ne.u32 %p1, %r4, 0;
    \\    @%p1 bra DP_EXIT;
    \\    cvt.rn.f32.s32 %f1, %r5;
    \\    mul.wide.u32 %rd7, %r3, 4;
    \\    add.s64 %rd8, %rd3, %rd7;
    \\    ld.global.f32 %f2, [%rd8];
    \\    mul.f32 %f3, %f1, %f2;
    \\    add.s64 %rd9, %rd4, %rd7;
    \\    st.global.f32 [%rd9], %f3;
    \\DP_EXIT:
    \\    ret;
    \\}
    \\
;

pub const GpuKernels = struct {
    mod: hal.Module,
    gemv_f16_f32: hal.Func,
    indexer_scan2: hal.Func,
    rmsnorm_f32: hal.Func,
    gemv_i8_dp4a: hal.Func,

    pub fn load() !GpuKernels {
        const mod = try hal.Backend.loadPtx(ptx_kernels);
        errdefer hal.Backend.unloadModule(mod);
        return .{
            .mod = mod,
            .gemv_f16_f32 = try hal.Backend.getFunc(mod, "gemv_f16_f32"),
            .indexer_scan2 = try hal.Backend.getFunc(mod, "indexer_scan2"),
            .rmsnorm_f32 = try hal.Backend.getFunc(mod, "rmsnorm_f32"),
            .gemv_i8_dp4a = try hal.Backend.getFunc(mod, "gemv_i8_dp4a"),
        };
    }

    pub fn unload(self: *GpuKernels) void {
        hal.Backend.unloadModule(self.mod);
        self.* = undefined;
    }

    pub fn launchGemvF16(self: *const GpuKernels, d_w: hal.DevPtr, d_x: hal.DevPtr, d_y: hal.DevPtr, rows: u32, cols: u32, stream: hal.Stream) !void {
        var pw = d_w;
        var px = d_x;
        var py = d_y;
        var pr = rows;
        var pc = cols;
        var params = [_]?*anyopaque{ &pw, &px, &py, &pr, &pc };
        try hal.Backend.launch(self.gemv_f16_f32, .{ rows, 1, 1 }, .{ 32, 1, 1 }, 0, stream, &params);
    }

    pub fn launchIndexerScan2(self: *const GpuKernels, d_keys: hal.DevPtr, d_scales: hal.DevPtr, d_q: hal.DevPtr, d_scores: hal.DevPtr, n_blocks: u32, stream: hal.Stream) !void {
        var pk = d_keys;
        var ps = d_scales;
        var pq = d_q;
        var po = d_scores;
        var pn = n_blocks;
        var params = [_]?*anyopaque{ &pk, &ps, &pq, &po, &pn };
        const grid_x = (n_blocks + 127) / 128;
        try hal.Backend.launch(self.indexer_scan2, .{ grid_x, 1, 1 }, .{ 128, 1, 1 }, 0, stream, &params);
    }

    pub fn launchRmsNorm(self: *const GpuKernels, d_x: hal.DevPtr, d_w: hal.DevPtr, d_y: hal.DevPtr, n: u32, stream: hal.Stream) !void {
        var px = d_x;
        var pw = d_w;
        var py = d_y;
        var pn = n;
        var params = [_]?*anyopaque{ &px, &pw, &py, &pn };
        try hal.Backend.launch(self.rmsnorm_f32, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, stream, &params);
    }

    pub fn launchGemvI8Dp4a(self: *const GpuKernels, d_w: hal.DevPtr, d_x: hal.DevPtr, d_scales: hal.DevPtr, d_y: hal.DevPtr, rows: u32, cols: u32, stream: hal.Stream) !void {
        var pw = d_w;
        var px = d_x;
        var ps = d_scales;
        var py = d_y;
        var pr = rows;
        var pc4: u32 = cols / 4;
        var params = [_]?*anyopaque{ &pw, &px, &ps, &py, &pr, &pc4 };
        try hal.Backend.launch(self.gemv_i8_dp4a, .{ rows, 1, 1 }, .{ 32, 1, 1 }, 0, stream, &params);
    }
};

test "GPU PTX kernels: live RTX 3070 Ti gemv_f16_f32 + indexer_scan2 parity vs CPU oracle" {
    if (!hal.Backend.init(0)) return; // CPU-only machine skip
    defer hal.Backend.shutdown();

    var k = try GpuKernels.load();
    defer k.unload();
    const stream = hal.Backend.createStream();
    defer hal.Backend.destroyStream(stream);

    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xC0DA_8086);
    const rnd = prng.random();

    // 1) gemv_f16_f32 parity (128 x 256)
    const rows: usize = 128;
    const cols: usize = 256;
    const w_f16 = try alloc.alloc(u16, rows * cols);
    defer alloc.free(w_f16);
    const x_f32 = try alloc.alloc(f32, cols);
    defer alloc.free(x_f32);
    const y_gpu = try alloc.alloc(f32, rows);
    defer alloc.free(y_gpu);
    for (w_f16) |*v| v.* = quarry_f32_to_f16((rnd.float(f32) - 0.5) * 2.0);
    for (x_f32) |*v| v.* = (rnd.float(f32) - 0.5) * 2.0;

    const d_w = try hal.Backend.alloc(w_f16.len * 2);
    defer hal.Backend.free(d_w);
    const d_x = try hal.Backend.alloc(x_f32.len * 4);
    defer hal.Backend.free(d_x);
    const d_y = try hal.Backend.alloc(y_gpu.len * 4);
    defer hal.Backend.free(d_y);

    try hal.Backend.upload(d_w, std.mem.sliceAsBytes(w_f16), stream);
    try hal.Backend.upload(d_x, std.mem.sliceAsBytes(x_f32), stream);
    try k.launchGemvF16(d_w, d_x, d_y, rows, cols, stream);
    try hal.Backend.download(std.mem.sliceAsBytes(y_gpu), d_y, stream);
    try hal.Backend.syncStream(stream);

    for (0..rows) |r| {
        var ref: f32 = 0.0;
        for (0..cols) |c| ref += quarry_f16_to_f32(w_f16[r * cols + c]) * x_f32[c];
        try std.testing.expectApproxEqAbs(ref, y_gpu[r], 1e-3);
    }

    // 2) indexer_scan2 parity (1024 blocks x 128 dims)
    const n_blocks: usize = 1024;
    const keys = try alloc.alloc(u8, n_blocks * 32);
    defer alloc.free(keys);
    const scales = try alloc.alloc(f32, n_blocks);
    defer alloc.free(scales);
    const q = try alloc.alloc(f32, 128);
    defer alloc.free(q);
    const scores = try alloc.alloc(f32, n_blocks);
    defer alloc.free(scores);

    for (keys) |*b| b.* = rnd.int(u8);
    for (scales) |*s| s.* = rnd.float(f32) * 0.5 + 0.1;
    for (q) |*v| v.* = (rnd.float(f32) - 0.5) * 2.0;

    const d_k = try hal.Backend.alloc(keys.len);
    defer hal.Backend.free(d_k);
    const d_s = try hal.Backend.alloc(scales.len * 4);
    defer hal.Backend.free(d_s);
    const d_q = try hal.Backend.alloc(q.len * 4);
    defer hal.Backend.free(d_q);
    const d_sc = try hal.Backend.alloc(scores.len * 4);
    defer hal.Backend.free(d_sc);

    try hal.Backend.upload(d_k, keys, stream);
    try hal.Backend.upload(d_s, std.mem.sliceAsBytes(scales), stream);
    try hal.Backend.upload(d_q, std.mem.sliceAsBytes(q), stream);
    try k.launchIndexerScan2(d_k, d_s, d_q, d_sc, n_blocks, stream);
    try hal.Backend.download(std.mem.sliceAsBytes(scores), d_sc, stream);
    try hal.Backend.syncStream(stream);

    for (0..n_blocks) |b| {
        var dot: f32 = 0.0;
        for (0..32) |bi| {
            const byte = keys[b * 32 + bi];
            for (0..4) |s| {
                const code: f32 = @floatFromInt((byte >> @intCast(s * 2)) & 3);
                dot += (code - 1.5) * q[bi * 4 + s];
            }
        }
        try std.testing.expectApproxEqAbs(dot * scales[b], scores[b], 1e-3);
    }

    // 3) rmsnorm_f32 live GPU parity (256 dims)
    const rn_n: usize = 256;
    const rn_x = try alloc.alloc(f32, rn_n);
    defer alloc.free(rn_x);
    const rn_w = try alloc.alloc(f32, rn_n);
    defer alloc.free(rn_w);
    const rn_y = try alloc.alloc(f32, rn_n);
    defer alloc.free(rn_y);
    for (rn_x) |*v| v.* = (rnd.float(f32) - 0.5) * 4.0;
    for (rn_w) |*v| v.* = rnd.float(f32) * 1.5 + 0.25;

    const d_rx = try hal.Backend.alloc(rn_n * 4);
    defer hal.Backend.free(d_rx);
    const d_rw = try hal.Backend.alloc(rn_n * 4);
    defer hal.Backend.free(d_rw);
    const d_ry = try hal.Backend.alloc(rn_n * 4);
    defer hal.Backend.free(d_ry);
    try hal.Backend.upload(d_rx, std.mem.sliceAsBytes(rn_x), stream);
    try hal.Backend.upload(d_rw, std.mem.sliceAsBytes(rn_w), stream);
    try k.launchRmsNorm(d_rx, d_rw, d_ry, rn_n, stream);
    try hal.Backend.download(std.mem.sliceAsBytes(rn_y), d_ry, stream);
    try hal.Backend.syncStream(stream);

    var ss: f32 = 0.0;
    for (rn_x) |v| ss += v * v;
    const inv_rms = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(rn_n)) + 1e-6);
    for (0..rn_n) |i| try std.testing.expectApproxEqAbs(rn_x[i] * inv_rms * rn_w[i], rn_y[i], 1e-3);

    // 4) gemv_i8_dp4a live GPU parity (64 x 128, Pascal sm_61+ DP4A instruction)
    const dp_r: usize = 64;
    const dp_c: usize = 128;
    const dp_w = try alloc.alloc(i8, dp_r * dp_c);
    defer alloc.free(dp_w);
    const dp_x = try alloc.alloc(i8, dp_c);
    defer alloc.free(dp_x);
    const dp_sc = try alloc.alloc(f32, dp_r);
    defer alloc.free(dp_sc);
    const dp_y = try alloc.alloc(f32, dp_r);
    defer alloc.free(dp_y);
    for (dp_w) |*v| v.* = @intCast(rnd.intRangeAtMost(i32, -100, 100));
    for (dp_x) |*v| v.* = @intCast(rnd.intRangeAtMost(i32, -100, 100));
    for (dp_sc) |*v| v.* = 0.005;

    const d_dw = try hal.Backend.alloc(dp_w.len);
    defer hal.Backend.free(d_dw);
    const d_dx = try hal.Backend.alloc(dp_x.len);
    defer hal.Backend.free(d_dx);
    const d_dsc = try hal.Backend.alloc(dp_sc.len * 4);
    defer hal.Backend.free(d_dsc);
    const d_dy = try hal.Backend.alloc(dp_y.len * 4);
    defer hal.Backend.free(d_dy);
    try hal.Backend.upload(d_dw, std.mem.sliceAsBytes(dp_w), stream);
    try hal.Backend.upload(d_dx, std.mem.sliceAsBytes(dp_x), stream);
    try hal.Backend.upload(d_dsc, std.mem.sliceAsBytes(dp_sc), stream);
    try k.launchGemvI8Dp4a(d_dw, d_dx, d_dsc, d_dy, dp_r, dp_c, stream);
    try hal.Backend.download(std.mem.sliceAsBytes(dp_y), d_dy, stream);
    try hal.Backend.syncStream(stream);

    for (0..dp_r) |r| {
        var acc: i32 = 0;
        for (0..dp_c) |c| acc += @as(i32, dp_w[r * dp_c + c]) * @as(i32, dp_x[c]);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(acc)) * dp_sc[r], dp_y[r], 1e-3);
    }
}
