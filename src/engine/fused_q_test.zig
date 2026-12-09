//! The fused int8 variants no model-shaped test reaches (k_rank_act_q, k_silu_mul_q) against
//! their two separate launches (the float op, then k_quant_x): same floats, codes and scales.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const hal = @import("../gpu/hal.zig");

const n = 384; // values, a multiple of 64

test "k_rank_act_q and k_silu_mul_q equal the float op then k_quant_x, bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var prng = std.Random.DefaultPrng.init(0xf05ed);
    const rnd = prng.random();
    var x: [n]f32 = undefined;
    var u: [n]f32 = undefined;
    for (&x, &u) |*a, *b| {
        a.* = rnd.floatNorm(f32) * 3;
        b.* = rnd.floatNorm(f32);
    }
    var bufs: [2][3]hal.DevPtr = undefined; // per way: values, codes, scales
    for (&bufs) |*b| b.* = .{ try gpu.allocF32(n), try gpu.allocF32(n / 4), try gpu.allocF32(n / 64) };
    defer for (bufs) |b| for (b) |p| gpu.freeDev(p);
    const du = try gpu.allocF32(n);
    defer gpu.freeDev(du);
    try gpu.put(du, &u);
    const warps = [3]u32{ (n / 64 + 7) / 8, 1, 1 }; // a warp per 64
    const each = [3]u32{ (n + 255) / 256, 1, 1 };
    for ([_]bool{ false, true }) |silu| {
        for (bufs, 0..) |b, way| {
            try gpu.put(b[0], &x);
            var v = b[0];
            var q = b[1];
            var s = b[2];
            var pu = du;
            var cnt: u32 = n;
            var inv_hc: f32 = 0.25;
            if (way == 0) { // fused
                var pr = [_]?*anyopaque{ &v, &q, &s, &cnt, &inv_hc };
                var ps = [_]?*anyopaque{ &v, &pu, &q, &s, &cnt };
                if (silu) try gpu.launch(try gpu.func("k_silu_mul_q"), warps, .{ 256, 1, 1 }, 0, &ps) else try gpu.launch(try gpu.func("k_rank_act_q"), warps, .{ 256, 1, 1 }, 0, &pr);
            } else {
                var pr = [_]?*anyopaque{ &v, &cnt, &inv_hc };
                var ps = [_]?*anyopaque{ &v, &pu, &cnt };
                if (silu) try gpu.launch(try gpu.func("k_silu_mul"), each, .{ 256, 1, 1 }, 0, &ps) else try gpu.launch(try gpu.func("k_rank_act"), each, .{ 256, 1, 1 }, 0, &pr);
                var pq = [_]?*anyopaque{ &v, &q, &s, &cnt };
                try gpu.launch(try gpu.func("k_quant_x"), warps, .{ 256, 1, 1 }, 0, &pq);
            }
        }
        var got: [2][3][]f32 = undefined;
        for (&got, bufs) |*g, b| for (g, b, [_]usize{ n, n / 4, n / 64 }) |*o, p, len| {
            o.* = try testing.allocator.alloc(f32, len);
            try gpu.get(o.*, p);
        };
        defer for (got) |g| for (g) |o| testing.allocator.free(o);
        for (0..3) |i| try testing.expectEqualSlices(u32, @ptrCast(got[1][i]), @ptrCast(got[0][i]));
    }
    try testing.expect(!gpu.failed);
}

test "k_hc_up_mix equals k_rank_act_q, mvs_q8q8_256_16 and k_mix_q, bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal) return @import("../testkit.zig").skip("CUDA only (mv_spec.cuh)", .{});
    const H = 2048;
    const rb = 272; // 256 int8, 4 f16 scales, padding
    var prng = std.Random.DefaultPrng.init(0x4c5e);
    const rnd = prng.random();
    const wb = try testing.allocator.alignedAlloc(u8, .@"16", 4 * H * rb);
    defer testing.allocator.free(wb);
    for (0..4 * H) |r| {
        const row = wb[r * rb ..][0..rb];
        for (row[0..256]) |*b| b.* = rnd.int(u8);
        for (0..4) |g| std.mem.writeInt(u16, row[256 + 2 * g ..][0..2], @bitCast(@as(f16, @floatCast(0.0004 + 0.0001 * rnd.float(f32)))), .little);
        @memset(row[264..], 0);
    }
    var rank: [260]f32 = undefined;
    for (&rank) |*v| v.* = rnd.floatNorm(f32) * 20;
    const normed = try testing.allocator.alloc(f32, 4 * H);
    defer testing.allocator.free(normed);
    for (normed) |*v| v.* = rnd.floatNorm(f32);
    const dw = try gpu.allocF32(wb.len / 4);
    const dr = try gpu.allocF32(260);
    const dn = try gpu.allocF32(4 * H);
    const dg = try gpu.allocF32(4 * H);
    defer for ([_]hal.DevPtr{ dw, dr, dn, dg }) |p| gpu.freeDev(p);
    try gpu.put(dw, @as([*]const f32, @ptrCast(wb.ptr))[0 .. wb.len / 4]);
    try gpu.put(dn, normed);
    var outs: [2][3]hal.DevPtr = undefined; // per way: out, codes, scales
    for (&outs) |*b| b.* = .{ try gpu.allocF32(H), try gpu.allocF32(H / 4), try gpu.allocF32(H / 64) };
    defer for (outs) |b| for (b) |p| gpu.freeDev(p);
    const rq = [2]hal.DevPtr{ try gpu.allocF32(256 / 4), try gpu.allocF32(256 / 64) };
    defer for (rq) |p| gpu.freeDev(p);
    var inv_hc: f32 = 0.25;
    var pw = dw;
    var pr = dr;
    var pn = dn;
    var pg = dg;
    { // apart (k_rank_act_q rewrites the rank's floats)
        try gpu.put(dr, &rank);
        var nr: u32 = 256;
        var q = rq[0];
        var s = rq[1];
        var p1 = [_]?*anyopaque{ &pr, &q, &s, &nr, &inv_hc };
        try gpu.launch(try gpu.func("k_rank_act_q"), .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
        var rows: u32 = 4 * H;
        var p2 = [_]?*anyopaque{ &pw, &q, &s, &pg, &rows };
        try gpu.launch(try gpu.func("mvs_q8q8_256_16"), .{ 4 * H * 16 / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &p2);
        var o = outs[0][0];
        var oq = outs[0][1];
        var os = outs[0][2];
        var hh: u32 = H;
        var hc: u32 = 4;
        var p3 = [_]?*anyopaque{ &pn, &pg, &o, &oq, &os, &hh, &hc };
        try gpu.launch(try gpu.func("k_mix_q"), .{ (H / 64 + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &p3);
    }
    { // fused
        try gpu.put(dr, &rank);
        var o = outs[1][0];
        var oq = outs[1][1];
        var os = outs[1][2];
        var hh: u32 = H;
        var p = [_]?*anyopaque{ &pw, &pr, &pn, &o, &oq, &os, &hh, &inv_hc };
        try gpu.launch(try gpu.func("k_hc_up_mix"), .{ H / 64, 1, 1 }, .{ 1024, 1, 1 }, 0, &p);
    }
    var got: [2][3][]f32 = undefined;
    for (&got, outs) |*g, b| for (g, b, [_]usize{ H, H / 4, H / 64 }) |*o, p, len| {
        o.* = try testing.allocator.alloc(f32, len);
        try gpu.get(o.*, p);
    };
    defer for (got) |g| for (g) |o| testing.allocator.free(o);
    for (0..3) |i| try testing.expectEqualSlices(u32, @ptrCast(got[0][i]), @ptrCast(got[1][i]));
    try testing.expect(!gpu.failed);
}

test "k_mv_silu_q8_512 equals k_silu_mul_q then mvs_q8q8_512_32, bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal) return @import("../testkit.zig").skip("CUDA only (mv_spec.cuh)", .{});
    const rows = 2048;
    const rb = 528; // 512 int8, 8 f16 scales
    var prng = std.Random.DefaultPrng.init(0x511);
    const rnd = prng.random();
    const wb = try testing.allocator.alignedAlloc(u8, .@"16", rows * rb);
    defer testing.allocator.free(wb);
    for (0..rows) |r| {
        const row = wb[r * rb ..][0..rb];
        for (row[0..512]) |*b| b.* = rnd.int(u8);
        for (0..8) |g| std.mem.writeInt(u16, row[512 + 2 * g ..][0..2], @bitCast(@as(f16, @floatCast(0.0004 + 0.0001 * rnd.float(f32)))), .little);
    }
    var g: [512]f32 = undefined;
    var u: [512]f32 = undefined;
    for (&g, &u) |*a, *b| {
        a.* = rnd.floatNorm(f32) * 3;
        b.* = rnd.floatNorm(f32);
    }
    const dw = try gpu.allocF32(wb.len / 4);
    const dg = try gpu.allocF32(512);
    const du = try gpu.allocF32(512);
    const dq = try gpu.allocF32(512 / 4);
    const ds = try gpu.allocF32(512 / 64);
    const y = [2]hal.DevPtr{ try gpu.allocF32(rows), try gpu.allocF32(rows) };
    defer for ([_]hal.DevPtr{ dw, dg, du, dq, ds, y[0], y[1] }) |p| gpu.freeDev(p);
    try gpu.put(dw, @as([*]const f32, @ptrCast(wb.ptr))[0 .. wb.len / 4]);
    try gpu.put(du, &u);
    var pw = dw;
    var pg = dg;
    var pu = du;
    var pq = dq;
    var ps = ds;
    var nn: u32 = 512;
    var nr: u32 = rows;
    { // apart (k_silu_mul_q rewrites g)
        try gpu.put(dg, &g);
        var p1 = [_]?*anyopaque{ &pg, &pu, &pq, &ps, &nn };
        try gpu.launch(try gpu.func("k_silu_mul_q"), .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, &p1);
        var py = y[0];
        var p2 = [_]?*anyopaque{ &pw, &pq, &ps, &py, &nr };
        try gpu.launch(try gpu.func("mvs_q8q8_512_32"), .{ rows * 32 / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &p2);
    }
    { // fused
        try gpu.put(dg, &g);
        var py = y[1];
        var p = [_]?*anyopaque{ &pw, &pg, &pu, &py, &nr };
        try gpu.launch(try gpu.func("k_mv_silu_q8_512"), .{ rows / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
    }
    var got: [2][]f32 = undefined;
    for (&got, y) |*o, p| {
        o.* = try testing.allocator.alloc(f32, rows);
        try gpu.get(o.*, p);
    }
    defer for (got) |o| testing.allocator.free(o);
    try testing.expectEqualSlices(u32, @ptrCast(got[0]), @ptrCast(got[1]));
    try testing.expect(!gpu.failed);
}

test "k_mix_qn equals k_mix then k_quant_x over n tokens, bit for bit" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (hal.vulkan() or hal.metal) return error.SkipZigTest; // (CUDA only)
    const H = 2048;
    const hc = 4;
    const T = 16;
    var prng = std.Random.DefaultPrng.init(0x313);
    const rnd = prng.random();
    const a = testing.allocator;
    const ng = try a.alloc(f32, 2 * T * hc * H); // normed, then gate
    defer a.free(ng);
    for (ng) |*v| v.* = rnd.floatNorm(f32) * 2;
    const dng = try gpu.allocF32(ng.len);
    defer gpu.freeDev(dng);
    try gpu.put(dng, ng);
    var bufs: [2][3]hal.DevPtr = undefined; // per way: values, codes, scales
    for (&bufs) |*b| b.* = .{ try gpu.allocF32(T * H), try gpu.allocF32(T * H / 4), try gpu.allocF32(T * H / 64) };
    defer for (bufs) |b| for (b) |p| gpu.freeDev(p);
    for ([_]u32{ 2, 3, T }) |nt| {
        for (bufs, 0..) |b, way| {
            var pn = dng;
            var pg = dng + 4 * T * hc * H;
            var o = b[0];
            var q = b[1];
            var s = b[2];
            var hh: u32 = H;
            var hcc: u32 = hc;
            var nn = nt;
            if (way == 0) {
                var p = [_]?*anyopaque{ &pn, &pg, &o, &q, &s, &hh, &hcc, &nn };
                try gpu.launch(try gpu.func("k_mix_qn"), .{ (H * nt / 64 + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
            } else {
                var p = [_]?*anyopaque{ &pn, &pg, &o, &hh, &hcc, &nn };
                try gpu.launch(try gpu.func("k_mix"), .{ (H * nt + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, &p);
                var cnt: u32 = H * nt;
                var pq = [_]?*anyopaque{ &o, &q, &s, &cnt };
                try gpu.launch(try gpu.func("k_quant_x"), .{ (H * nt / 64 + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, &pq);
            }
        }
        var got: [2][3][]f32 = undefined;
        for (&got, bufs) |*g, b| for (g, b, [_]usize{ nt * H, nt * H / 4, nt * H / 64 }) |*o, p, len| {
            o.* = try a.alloc(f32, len);
            try gpu.get(o.*, p);
        };
        defer for (got) |g| for (g) |o| a.free(o);
        for (0..3) |i| try testing.expectEqualSlices(u32, @ptrCast(got[1][i]), @ptrCast(got[0][i]));
    }
    try testing.expect(!gpu.failed);
}
