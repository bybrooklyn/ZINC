//! ple.zig core() on the GPU (k_ple_core) against the CPU core, 12 consecutive tokens at the
//! real shape (H = 2048, hc = 4, K = 4 taps, dilation 3 = ngram_size, 9 ring frames). Both
//! carry their own ring; streams and the whole ring must agree after every token.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const ple = @import("ple.zig");
const Config = @import("config.zig").Config;

const H = 2048;
const hc = 4;
const H4 = H * hc;
const K = 4;
const dil = 3;
const frames = (K - 1) * dil;
const n_tokens = 12;
const tol = 1e-4;

test "ple_core on the GPU matches the CPU core over 12 tokens" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x91e);
    const r = prng.random();

    const key1p = try a.alloc(f32, H4);
    const query1p = try a.alloc(f32, H4);
    const conv1p = try a.alloc(f32, H4);
    const convw = try a.alloc(f32, H4 * K);
    for (key1p) |*x| x.* = 0.5 + r.float(f32);
    for (query1p) |*x| x.* = 0.5 + r.float(f32);
    for (conv1p) |*x| x.* = 0.5 + r.float(f32);
    for (convw) |*x| x.* = r.floatNorm(f32) * 0.3;

    var c: Config = undefined;
    c.hidden_size = H;
    c.hc_count = hc;
    c.rms_norm_eps = 1e-6;
    const p: ple.Ple = .{
        .shards = &.{},
        .rows_per_shard = 0,
        .row_dim = 0,
        .n_heads = 0,
        .mult = &.{},
        .sizes = &.{},
        .offs = &.{},
        .key = undefined,
        .value = undefined,
        .key1p = key1p,
        .query1p = query1p,
        .conv1p = conv1p,
        .conv = convw,
        .kernel = K,
        .dilation = dil,
    };
    var ps: ple.PleState = .{ .hist = try a.alloc(u32, 0), .ring = try a.alloc(f32, frames * H4) };
    @memset(ps.ring, 0);

    const f = try gpu.func("k_ple_core");
    var d_streams = try gpu.allocF32(H4);
    defer gpu.freeDev(d_streams);
    var d_key = try gpu.allocF32(H4);
    defer gpu.freeDev(d_key);
    var d_value = try gpu.allocF32(H);
    defer gpu.freeDev(d_value);
    var d_key1p = try gpu.allocF32(H4);
    defer gpu.freeDev(d_key1p);
    var d_query1p = try gpu.allocF32(H4);
    defer gpu.freeDev(d_query1p);
    var d_conv1p = try gpu.allocF32(H4);
    defer gpu.freeDev(d_conv1p);
    var d_convw = try gpu.allocF32(H4 * K);
    defer gpu.freeDev(d_convw);
    var d_scratch = try gpu.allocF32(H4);
    defer gpu.freeDev(d_scratch);
    var d_ring = try gpu.allocF32(frames * H4);
    defer gpu.freeDev(d_ring);
    try gpu.put(d_key1p, key1p);
    try gpu.put(d_query1p, query1p);
    try gpu.put(d_conv1p, conv1p);
    try gpu.put(d_convw, convw);

    const streams = try a.alloc(f32, H4);
    const key = try a.alloc(f32, H4);
    const value = try a.alloc(f32, H);
    const scratch = try a.alloc(f32, H4);
    const gs = try a.alloc(f32, H4);
    const gring = try a.alloc(f32, frames * H4);

    var gpu_pos: u32 = 0;
    var worst: f32 = 0;
    for (0..n_tokens) |t| {
        for (streams) |*x| x.* = r.floatNorm(f32);
        for (key) |*x| x.* = r.floatNorm(f32);
        for (value) |*x| x.* = r.floatNorm(f32);

        try gpu.put(d_streams, streams);
        try gpu.put(d_key, key);
        try gpu.put(d_value, value);

        // the CPU core works in place on its copies: the GPU gets the same inputs first
        ple.core(&c, &p, &ps, streams, key, value, scratch);

        var pos = gpu_pos;
        var frames_u: u32 = frames;
        var H_u: u32 = H;
        var hc_u: u32 = hc;
        var K_u: u32 = K;
        var dil_u: u32 = dil;
        var eps: f32 = 1e-6;
        var pa = [_]?*anyopaque{ &d_streams, &d_key, &d_value, &d_key1p, &d_query1p, &d_conv1p, &d_convw, &d_scratch, &d_ring, &pos, &frames_u, &H_u, &hc_u, &K_u, &dil_u, &eps };
        try gpu.launch(f, .{ hc, 1, 1 }, .{ 1024, 1, 1 }, 0, &pa);
        gpu_pos = (gpu_pos + 1) % frames;

        try gpu.get(gs, d_streams);
        try gpu.get(gring, d_ring);
        var err_s: f32 = 0;
        for (streams, gs) |cv, gv| err_s = @max(err_s, @abs(gv - cv) / (1 + @abs(cv)));
        var err_r: f32 = 0;
        for (ps.ring, gring) |cv, gv| err_r = @max(err_r, @abs(gv - cv) / (1 + @abs(cv)));
        std.debug.print("ple_core token {d}: max rel err streams {e:.3} ring {e:.3}\n", .{ t, err_s, err_r });
        worst = @max(worst, @max(err_s, err_r));
        try testing.expect(err_s < tol);
        try testing.expect(err_r < tol);
    }
    std.debug.print("ple_core worst max rel err over {d} tokens: {e:.3}\n", .{ n_tokens, worst });
}
