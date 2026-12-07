const std = @import("std");
const gptq = @import("gptq.zig");
const gl = @import("gptq_layer.zig");
const refine = @import("refine.zig");
const stune = @import("stune.zig");
const rt = @import("refine_test.zig");
const Format = @import("qmat.zig").Format;

test "scale tune never raises e^T H e and keeps e = w - q" {
    const a = std.testing.allocator;
    const rows = 16;
    const n = 96;
    for ([_]Format{ .{ .bits = 3, .levels = 8, .group = 128 }, .{ .bits = 4, .levels = 16, .group = 128 }, .{ .bits = 2, .levels = 3, .group = 64 } }, [_]usize{ 256, 512, 200 }) |fmt, d| {
        const c = try rt.Case.init(a, 5, rows, d, n);
        defer c.deinit(a);
        const pc = fmt.paddedCols(d);
        const h = try a.alloc(f32, d * d);
        defer a.free(h);
        const xt = try a.alloc(f32, d * n);
        defer a.free(xt);
        const sc = try a.alloc(f32, 128 * d + d + rows * fmt.group);
        defer a.free(sc);
        const e = try a.alloc(f32, rows * d);
        defer a.free(e);
        const codes = try a.alloc(u8, rows * pc);
        defer a.free(codes);
        const scales = try a.alloc(f16, rows * pc / fmt.group);
        defer a.free(scales);
        gptq.gram(c.x, n, d, xt, h);
        try gptq.prepare(h, d, 0.01, sc[0 .. 128 * d], sc[128 * d ..][0..d]);
        _ = gptq.solve(fmt, rows, d, c.w, h, sc[128 * d ..][0..d], e, sc[128 * d + d ..], codes, scales);
        gptq.gram(c.x, n, d, xt, h);
        refine.regularize(h, d, 0.01);
        const before = rt.objective(h, d, rows, e);
        const got = try stune.tune(a, fmt, rows, d, h, codes, scales, e);
        const after = rt.objective(h, d, rows, e);
        try std.testing.expectApproxEqRel(before, got[0], 1e-3);
        try std.testing.expectApproxEqRel(after, got[1], 1e-3);
        try std.testing.expect(after <= before);
        const e2 = try a.alloc(f32, rows * d);
        defer a.free(e2);
        refine.residual(fmt, rows, d, c.w, codes, scales, e2);
        for (e, e2) |x, y| try std.testing.expectApproxEqAbs(x, y, 1e-4 * (1 + @abs(x)));
    }
}

/// Held-out relative output error through quantW: [GPTQ+refine, + scale tune].
pub fn compare(a: std.mem.Allocator, fmt: Format, rows: usize, d: usize, n: usize, seed: u64) ![2]f64 {
    const c = try rt.Case.init(a, seed, rows, d, n);
    defer c.deinit(a);
    const avg = try gl.avgRows(a, null, c.pool, d);
    defer a.free(avg);
    const pc = fmt.paddedCols(d);
    const e = try a.alloc(f32, rows * d);
    defer a.free(e);
    const codes = try a.alloc(u8, rows * pc);
    defer a.free(codes);
    const scales = try a.alloc(f16, rows * pc / fmt.group);
    defer a.free(scales);
    var res: [2]f64 = undefined;
    for (0..2) |k| {
        _ = try gl.quantW(a, .gptq, fmt, rows, d, c.w, c.x, n, avg, .{ .refine = 2, .scale_tune = k == 1 }, e, codes, scales);
        res[k] = try rt.heldOut(a, rows, d, c.w, e, c.xe);
    }
    return res;
}

test "scale tune on held-out inputs (report)" {
    const a = std.testing.allocator;
    for ([_]usize{ 64, 512 }) |n| {
        const r = try compare(a, .{ .bits = 3, .levels = 8, .group = 128 }, 32, 256, n, 3);
        std.debug.print("scale tune, n {d}: held-out rel error {e:.4} -> {e:.4}\n", .{ n, r[0], r[1] });
    }
}
