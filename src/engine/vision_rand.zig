//! A vision tower with random weights, for tests and benches. `shared`: one block used
//! for every layer (real shapes at 1/depth of the memory; timings are the same).
const std = @import("std");
const vision = @import("vision.zig");
const Mat = @import("mat.zig").Mat;

pub fn make(a: std.mem.Allocator, seed: u64, c: vision.VConfig, enc: Mat.Enc, shared: bool) !vision.Vision {
    var prng = std.Random.DefaultPrng.init(seed);
    const R = struct {
        r: std.Random,
        a: std.mem.Allocator,
        enc: Mat.Enc,
        fn v(s: @This(), n: usize) ![]f32 {
            const x = try s.a.alloc(f32, n);
            for (x) |*e| e.* = s.r.floatNorm(f32) * 0.3;
            return x;
        }
        fn m(s: @This(), rows: usize, cols: usize) !Mat {
            const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cols)));
            if (s.enc == .bf16) {
                const d = try s.a.alloc(u16, rows * cols);
                for (d) |*e| e.* = @truncate(@as(u32, @bitCast(s.r.floatNorm(f32) * scale)) >> 16);
                return .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(d) };
            }
            if (s.enc == .f16) {
                const d = try s.a.alloc(f16, rows * cols);
                for (d) |*e| e.* = @floatCast(s.r.floatNorm(f32) * scale);
                return .{ .enc = .f16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(d) };
            }
            const d = try s.v(rows * cols);
            for (d) |*e| e.* *= scale / 0.3;
            return .{ .enc = .f32, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(d) };
        }
        fn ones(s: @This(), n: usize) ![]f32 {
            const x = try s.v(n);
            for (x) |*e| e.* = 1 + e.* * 0.3;
            return x;
        }
    };
    const r: R = .{ .r = prng.random(), .a = a, .enc = enc };
    const H = c.hidden;
    const M = H * c.merge * c.merge;
    const blocks = try a.alloc(vision.Block, c.depth);
    for (blocks, 0..) |*b, i| {
        if (shared and i > 0) {
            b.* = blocks[0];
            continue;
        }
        b.* = .{
            .n1w = try r.ones(H),
            .n1b = try r.v(H),
            .n2w = try r.ones(H),
            .n2b = try r.v(H),
            .qkv = try r.m(3 * H, H),
            .qkv_b = try r.v(3 * H),
            .proj = try r.m(H, H),
            .proj_b = try r.v(H),
            .fc1 = try r.m(c.inter, H),
            .fc1_b = try r.v(c.inter),
            .fc2 = try r.m(H, c.inter),
            .fc2_b = try r.v(H),
        };
    }
    const pw = try r.v(H * c.patchDim());
    for (pw) |*e| e.* /= @sqrt(@as(f32, @floatFromInt(c.patchDim())));
    return .{
        .c = c,
        .patch_w = .{ .enc = .f32, .rows = H, .cols = c.patchDim(), .data = std.mem.sliceAsBytes(pw) },
        .patch_b = try r.v(H),
        .pos = try r.v(c.pos_side * c.pos_side * H),
        .blocks = blocks,
        .mnw = try r.ones(H),
        .mnb = try r.v(H),
        .mfc1 = try r.m(M, M),
        .mfc1_b = try r.v(M),
        .mfc2 = try r.m(c.out, M),
        .mfc2_b = try r.v(c.out),
    };
}

/// Random patches for a gh x gw grid.
pub fn patches(a: std.mem.Allocator, seed: u64, c: vision.VConfig, gh: usize, gw: usize) ![]f32 {
    var prng = std.Random.DefaultPrng.init(seed);
    const x = try a.alloc(f32, gh * gw * c.patchDim());
    for (x) |*e| e.* = prng.random().float(f32) * 2 - 1;
    return x;
}
