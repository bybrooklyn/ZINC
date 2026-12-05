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
;

pub const GpuKernels = struct {
    mod: hal.Module,
    gemv_f16_f32: hal.Func,
    indexer_scan2: hal.Func,

    pub fn load() !GpuKernels {
        const mod = try hal.Backend.loadPtx(ptx_kernels);
        errdefer hal.Backend.unloadModule(mod);
        return .{
            .mod = mod,
            .gemv_f16_f32 = try hal.Backend.getFunc(mod, "gemv_f16_f32"),
            .indexer_scan2 = try hal.Backend.getFunc(mod, "indexer_scan2"),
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
}
