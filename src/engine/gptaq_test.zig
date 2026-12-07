const std = @import("std");
const gl = @import("gptq_layer.zig");
const la = @import("linalg.zig");
const gptaq = @import("gptaq.zig");
const rt = @import("refine_test.zig");
const Format = @import("qmat.zig").Format;

/// D = (X - X~) W^T [n x rows], for the objective.
fn dW(a: std.mem.Allocator, rows: usize, d: usize, w: []const f32, x: []const f32, xq: []const f32, n: usize) ![]f32 {
    const dw = try a.alloc(f32, n * rows);
    for (0..n) |t| for (0..rows) |r| {
        var s: f32 = 0;
        for (0..d) |j| s += (x[t * d + j] - xq[t * d + j]) * w[r * d + j];
        dw[t * rows + r] = s;
    };
    return dw;
}

/// ||X W^T - X~ Q^T||^2 / ||X W^T||^2 on [the judged calibration quarter, held-out] for
/// [plain GPTQ, GPTAQ]. Fails if GPTAQ raises the objective it is judged on.
fn run(a: std.mem.Allocator, n: usize, seed: u64) ![2][2]f64 {
    const H = 256;
    const I = 128;
    const ne = 256;
    const c = try rt.Case.init(a, seed, 2 * I, H, n + ne); // n calibration + ne held-out rows
    defer c.deinit(a);
    var prng = std.Random.DefaultPrng.init(seed + 1);
    const wd = try a.alloc(f32, H * I);
    defer a.free(wd);
    for (wd) |*v| v.* = prng.random().floatNorm(f32);
    for (c.w) |*v| v.* *= 0.05;
    const f3: Format = .{ .bits = 3, .levels = 8, .group = 128 };
    const f4: Format = .{ .bits = 4, .levels = 16, .group = 128 };
    const eg = try a.alloc(f32, 2 * I * H);
    defer a.free(eg);
    const cg = try a.alloc(u8, 2 * I * H);
    defer a.free(cg);
    const sg = try a.alloc(f16, 2 * I * H / 128);
    defer a.free(sg);
    const avg = try gl.avgRows(a, null, c.pool, H);
    defer a.free(avg);
    _ = try gl.quantW(a, .gptq, f3, 2 * I, H, c.w, c.x, n, avg, .{}, eg, cg, sg);
    const zero = try a.alloc(f32, 2 * I * H);
    defer a.free(zero);
    @memset(zero, 0);
    const act = try gptaq.actQ(a, c.x, n + ne, H, I, c.w, zero);
    defer a.free(act);
    const actq = try gptaq.actQ(a, c.x, n + ne, H, I, c.w, eg);
    defer a.free(actq);
    const avg_dn = try gl.avgRows(a, null, act[0 .. n * I], I);
    defer a.free(avg_dn);
    const e = try a.alloc(f32, H * I);
    defer a.free(e);
    const codes = try a.alloc(u8, H * I);
    defer a.free(codes);
    const sc = try a.alloc(f16, H * I / 128);
    defer a.free(sc);
    var res: [2][2]f64 = undefined;
    for (0..2) |k| {
        if (k == 0) {
            _ = try gl.quantW(a, .gptq, f4, H, I, wd, act[0 .. n * I], n, avg_dn, .{}, e, codes, sc);
        } else _ = try gptaq.quantDown(a, f4, H, I, wd, act[0 .. n * I], actq[0 .. n * I], n, avg_dn, .{}, e, codes, sc);
        for ([_][2]usize{ .{ n - n / 4, n / 4 }, .{ n, ne } }, 0..) |span, s| {
            const x = act[span[0] * I ..][0 .. span[1] * I];
            const xq = actq[span[0] * I ..][0 .. span[1] * I];
            const dw = try dW(a, H, I, wd, x, xq, span[1]);
            defer a.free(dw);
            const j = try gptaq.objective(a, H, I, xq, span[1], dw, e);
            var en: f64 = 0;
            for (0..span[1]) |t| for (0..H) |r| {
                const y = la.dot(x[t * I ..][0..I], wd[r * I ..][0..I]);
                en += y * y;
            };
            res[k][s] = j / en;
        }
    }
    try std.testing.expect(res[1][0] <= res[0][0] * (1 + 1e-6));
    return res;
}

test "GPTAQ down never raises its judged objective (report held-out)" {
    const a = std.testing.allocator;
    for ([_]usize{ 128, 1024 }) |n| {
        const r = try run(a, n, 21);
        std.debug.print("GPTAQ down, n {d}: judged {e:.4} -> {e:.4}, held-out {e:.4} -> {e:.4}\n", .{ n, r[0][0], r[1][0], r[0][1], r[1][1] });
    }
}
