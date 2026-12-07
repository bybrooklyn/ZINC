//! `q4z bench experts`: the decode expert phase without a model. 64 random bitplane experts in
//! the real shapes (~84 MB, past the 32 MB L3); each "layer" runs 8 random ones through the
//! pool, as decode does. Times row-split tasks against one task an expert.
const std = @import("std");
const bpx = @import("../qwen4/bpx.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const Pool = @import("../qwen4/pool.zig").Pool;
const Gpu = @import("../qwen4/gpu.zig").Gpu;

const H = 2048;
const I = 512;
const E = 64;
const K = 8;

pub fn run(io: std.Io, gpa: std.mem.Allocator, out: *std.Io.Writer) !u8 {
    var prng = std.Random.DefaultPrng.init(2);
    const rnd = prng.random();
    const gus = try gpa.alloc(bp3.Bp3Matrix, E);
    const dns = try gpa.alloc(q4.Q4Matrix, E);
    const scale: u16 = @bitCast(@as(f16, 0.01));
    var bytes_e: usize = 0;
    for (gus, dns) |*g, *d| {
        const gp = try gpa.alloc(u8, 2 * I / 8 * (H / 128) * bp3.tile_bytes);
        const gs = try gpa.alloc(u16, 2 * I * (H / 128));
        const dp = try gpa.alloc(u8, H / 8 * (I / 128) * q4.tile_bytes);
        const ds = try gpa.alloc(u16, H * (I / 128));
        rnd.bytes(gp);
        rnd.bytes(dp);
        @memset(gs, scale);
        @memset(ds, scale);
        g.* = .{ .rows = 2 * I, .cols = H, .n_groups = H / 128, .n_row_tiles = 2 * I / 8, .planes = gp.ptr, .scales_f16 = gs.ptr, .zeros_f16 = null };
        d.* = .{ .rows = H, .cols = I, .n_groups = I / 128, .n_row_tiles = H / 8, .nibbles = dp.ptr, .scales_f16 = ds.ptr, .zeros_f16 = null };
        bytes_e = gp.len + gs.len * 2 + dp.len + ds.len * 2;
    }
    const l: bpx.Layer = .{ .gu = gus, .dn = dns };
    const x = try gpa.alloc(f32, H);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    const aq = try gpa.alignedAlloc(i8, .@"64", H);
    var sum: [H / 128]i32 = undefined;
    const sc = bpx.quantAct(x, aq, &sum);
    const gu = try gpa.alloc(f32, K * 2 * I);
    const y = try gpa.alloc(f32, K * H);
    try out.print("decode expert phase: {d} of {d} random experts a layer ({d:.2} MB a layer), weights past L3\n", .{ K, E, @as(f64, @floatFromInt(K * bytes_e)) / 1e6 });
    for ([_]usize{ 8, 16 }) |threads| {
        const pool = try Pool.create(gpa, io, threads);
        defer pool.destroy();
        for ([_]usize{ 1, 2, 4 }) |parts| {
            const layers = 400;
            var sel: [K]u32 = undefined;
            var t0: u64 = 0;
            for (0..layers + 20) |li| {
                if (li == 20) t0 = Gpu.now(); // after a warm-up
                pick(rnd, &sel);
                bpx.experts(pool, l, &sel, aq, &sum, sc, I, H, parts, gu, y);
            }
            const us = @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e3 / layers;
            const gbs = @as(f64, @floatFromInt(K * bytes_e)) / us / 1e3;
            try out.print("  {d:>2} threads, {d} part(s) an expert: {d:>7.1} us a layer ({d:>5.1} GB/s; x40 layers = {d:.1} ms a token)\n", .{ threads, parts, us, gbs, us * 40 / 1e3 });
            try out.flush();
        }
    }
    return 0;
}

/// K distinct experts.
fn pick(rnd: std.Random, sel: *[K]u32) void {
    var n: usize = 0;
    while (n < K) {
        const e = rnd.uintLessThan(u32, E);
        if (std.mem.indexOfScalar(u32, sel[0..n], e) == null) {
            sel[n] = e;
            n += 1;
        }
    }
}
