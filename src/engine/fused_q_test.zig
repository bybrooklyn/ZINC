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
