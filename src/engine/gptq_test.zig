const std = @import("std");
const gptq = @import("gptq.zig");
const quantize = @import("quantize.zig");
const Format = @import("qmat.zig").Format;

const Case = struct {
    a: std.mem.Allocator,
    d: usize,
    rows: usize,
    w: []f32,
    x: []f32, // [n][d] training samples
    xe: []f32, // [ne][d] held-out samples
    n: usize,
    ne: usize,

    /// Correlated inputs: x = z A, A random with columns of very different scale.
    fn init(a: std.mem.Allocator, seed: u64, rows: usize, d: usize, n: usize, ne: usize) !Case {
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        const mix = try a.alloc(f32, d * d);
        defer a.free(mix);
        for (mix, 0..) |*v, i| v.* = rnd.floatNorm(f32) * (0.2 + 3 * @as(f32, @floatFromInt((i % d) % 7)) / 7);
        const c: Case = .{ .a = a, .d = d, .rows = rows, .w = try a.alloc(f32, rows * d), .x = try a.alloc(f32, n * d), .xe = try a.alloc(f32, ne * d), .n = n, .ne = ne };
        for (c.w) |*v| v.* = rnd.floatNorm(f32);
        const z = try a.alloc(f32, d);
        defer a.free(z);
        for ([_][]f32{ c.x, c.xe }) |dst| {
            for (0..dst.len / d) |t| {
                for (z) |*v| v.* = rnd.floatNorm(f32);
                for (0..d) |j| {
                    var s: f32 = 0;
                    for (0..d) |k| s += z[k] * mix[k * d + j];
                    dst[t * d + j] = s;
                }
            }
        }
        return c;
    }
    fn deinit(c: Case) void {
        c.a.free(c.w);
        c.a.free(c.x);
        c.a.free(c.xe);
    }
};

const Res = struct { codes: []u8, scales: []f16, e: []f32 };

fn runGptq(a: std.mem.Allocator, c: Case, fmt: Format, damp: f32) !Res {
    const d = c.d;
    const xt = try a.alloc(f32, d * c.n);
    defer a.free(xt);
    const h = try a.alloc(f32, d * d);
    defer a.free(h);
    gptq.gram(c.x, c.n, d, xt, h);
    const sc = try a.alloc(f32, 128 * d);
    defer a.free(sc);
    const v = try a.alloc(f32, d);
    defer a.free(v);
    try gptq.prepare(h, d, damp, sc, v);
    const t = try a.alloc(f32, c.rows * fmt.group);
    defer a.free(t);
    const r: Res = .{ .codes = try a.alloc(u8, c.rows * fmt.paddedCols(d)), .scales = try a.alloc(f16, c.rows * fmt.paddedCols(d) / fmt.group), .e = try a.alloc(f32, c.rows * d) };
    _ = gptq.solve(fmt, c.rows, d, c.w, h, v, r.e, t, r.codes, r.scales);
    return r;
}

fn free(a: std.mem.Allocator, r: Res) void {
    a.free(r.codes);
    a.free(r.scales);
    a.free(r.e);
}

fn heldOut(a: std.mem.Allocator, c: Case, e: []const f32) !f64 {
    const xt = try a.alloc(f32, c.d * c.ne);
    defer a.free(xt);
    for (0..c.ne) |t| for (0..c.d) |i| {
        xt[i * c.ne + t] = c.xe[t * c.d + i];
    };
    const buf = try a.alloc(f32, 64 * c.ne);
    defer a.free(buf);
    const r = gptq.outErr(c.rows, c.d, c.w, e, xt, c.ne, buf);
    return r[1] / r[0];
}

test "GPTQ beats imatrix RTN on held-out correlated inputs, 3 and 4 bits" {
    const a = std.testing.allocator;
    const c = try Case.init(a, 3, 32, 256, 768, 256);
    defer c.deinit();
    for ([_]Format{ .{ .bits = 3, .levels = 8, .group = 128 }, .{ .bits = 4, .levels = 16, .group = 128 } }) |fmt| {
        const g = try runGptq(a, c, fmt, 0.01);
        defer free(a, g);
        const imp = try a.alloc(f32, c.d);
        defer a.free(imp);
        @memset(imp, 0);
        for (0..c.n) |t| for (0..c.d) |j| {
            imp[j] += c.x[t * c.d + j] * c.x[t * c.d + j];
        };
        const r: Res = .{ .codes = try a.alloc(u8, c.rows * c.d), .scales = try a.alloc(f16, c.rows * c.d / 128), .e = try a.alloc(f32, c.rows * c.d) };
        defer free(a, r);
        gptq.rtn(fmt, c.rows, c.d, c.w, imp, r.e, r.codes, r.scales);
        const eg = try heldOut(a, c, g.e);
        const er = try heldOut(a, c, r.e);
        try std.testing.expect(eg < 0.8 * er);
    }
}

/// Textbook GPTQ in f64: explicit H^-1, its upper Cholesky U, column by column updates.
fn reference(a: std.mem.Allocator, c: Case, fmt: Format, damp: f64, codes: []u8, scales: []f16) !void {
    const d = c.d;
    const h = try a.alloc(f64, d * d);
    defer a.free(h);
    @memset(h, 0);
    for (0..c.n) |t| for (0..d) |i| for (0..d) |j| {
        h[i * d + j] += @as(f64, c.x[t * d + i]) * c.x[t * d + j];
    };
    var mean: f64 = 0;
    for (0..d) |i| mean += h[i * d + i];
    for (0..d) |i| h[i * d + i] += damp * mean / @as(f64, @floatFromInt(d));
    // Gauss-Jordan inverse
    const inv = try a.alloc(f64, d * d);
    defer a.free(inv);
    for (0..d) |i| for (0..d) |j| {
        inv[i * d + j] = if (i == j) 1 else 0;
    };
    for (0..d) |p| {
        const piv = h[p * d + p];
        for (0..d) |j| {
            h[p * d + j] /= piv;
            inv[p * d + j] /= piv;
        }
        for (0..d) |i| {
            if (i == p) continue;
            const f = h[i * d + p];
            for (0..d) |j| {
                h[i * d + j] -= f * h[p * d + j];
                inv[i * d + j] -= f * inv[p * d + j];
            }
        }
    }
    // U upper with inv = U^T U: U = L^T, L the lower Cholesky of inv
    const l = try a.alloc(f64, d * d);
    defer a.free(l);
    @memset(l, 0);
    for (0..d) |i| for (0..i + 1) |j| {
        var s = inv[i * d + j];
        for (0..j) |k| s -= l[i * d + k] * l[j * d + k];
        l[i * d + j] = if (i == j) @sqrt(s) else s / l[j * d + j];
    };
    const G: usize = fmt.group;
    const ng = d / G;
    const lm1: f32 = @floatFromInt(fmt.levels - 1);
    for (0..c.rows) |r| {
        const w = try a.alloc(f64, d);
        defer a.free(w);
        for (w, c.w[r * d ..][0..d]) |*o, v| o.* = v;
        var df: f32 = 0;
        for (0..d) |j| {
            if (j % G == 0) {
                var seg: [256]f32 = undefined;
                var imp: [256]f32 = undefined;
                for (0..G) |k| {
                    seg[k] = @floatCast(w[j + k]);
                    const u = l[(j + k) * d + j + k];
                    imp[k] = @floatCast(1 / (u * u));
                }
                var tmp: [256]u8 = undefined;
                var sc: [1]f16 = undefined;
                _ = quantize.rowCodes(fmt, .{ .imp = imp[0..G] }, seg[0..G], tmp[0..G], &sc);
                scales[r * ng + j / G] = sc[0];
                df = sc[0];
            }
            const wj: f32 = @floatCast(w[j]);
            const code: u8 = @intFromFloat(std.math.clamp(@round((wj * (1 / df) + lm1) * 0.5), 0, lm1));
            codes[r * d + j] = code;
            const q: f64 = df * quantize.qval(code, fmt.levels);
            const err = (w[j] - q) / l[j * d + j];
            for (j + 1..d) |k| w[k] -= err * l[k * d + j]; // U[j][k] = L[k][j]
        }
    }
}

test "GPTQ matches textbook GPTQ in f64" {
    const a = std.testing.allocator;
    const c = try Case.init(a, 9, 8, 128, 400, 1);
    defer c.deinit();
    const fmt: Format = .{ .bits = 3, .levels = 8, .group = 64 };
    const g = try runGptq(a, c, fmt, 0.01);
    defer free(a, g);
    const codes = try a.alloc(u8, c.rows * c.d);
    defer a.free(codes);
    const scales = try a.alloc(f16, c.rows * c.d / 64);
    defer a.free(scales);
    try reference(a, c, fmt, 0.01, codes, scales);
    // the first group sees no f32 GEMM: codes agree but for rare ties
    var diff: usize = 0;
    for (0..c.rows) |r| {
        try std.testing.expectEqual(scales[r * 2], g.scales[r * 2]);
        for (0..64) |j| diff += @intFromBool(codes[r * 128 + j] != g.codes[r * 128 + j]);
    }
    try std.testing.expect(diff * 50 < c.rows * 64);
    // later, a flipped tie changes the targets and the scale search: compare the errors
    const e = try a.alloc(f32, c.rows * c.d);
    defer a.free(e);
    for (0..c.rows * c.d) |i| e[i] = c.w[i] - @as(f32, scales[i / 64]) * quantize.qval(codes[i], 8);
    const xt = try a.alloc(f32, c.d * c.n);
    defer a.free(xt);
    for (0..c.n) |t| for (0..c.d) |i| {
        xt[i * c.n + t] = c.x[t * c.d + i];
    };
    const buf = try a.alloc(f32, 64 * c.n);
    defer a.free(buf);
    const want = gptq.outErr(c.rows, c.d, c.w, e, xt, c.n, buf)[1];
    const got = gptq.outErr(c.rows, c.d, c.w, g.e, xt, c.n, buf)[1];
    try std.testing.expectApproxEqRel(want, got, 0.03);
}

test "GPTQ with H = I and no damping is the imatrix-free RTN" {
    const a = std.testing.allocator;
    const d = 256;
    const rows = 16;
    var prng = std.Random.DefaultPrng.init(4);
    const w = try a.alloc(f32, rows * d);
    defer a.free(w);
    for (w) |*v| v.* = prng.random().floatNorm(f32);
    const h = try a.alloc(f32, d * d);
    defer a.free(h);
    @memset(h, 0);
    for (0..d) |i| h[i * d + i] = 1;
    const sc = try a.alloc(f32, 128 * d);
    defer a.free(sc);
    var v: [d]f32 = undefined;
    try gptq.prepare(h, d, 0, sc, &v);
    const fmt: Format = .{ .bits = 3, .levels = 8, .group = 128 };
    var t: [rows * 128]f32 = undefined;
    var e: [rows * d]f32 = undefined;
    var codes: [rows * d]u8 = undefined;
    var s: [rows * 2]f16 = undefined;
    _ = gptq.solve(fmt, rows, d, w, h, &v, &e, &t, &codes, &s);
    var c2: [rows * d]u8 = undefined;
    var s2: [rows * 2]f16 = undefined;
    for (0..rows) |r| _ = quantize.rowCodes(fmt, .{}, w[r * d ..][0..d], c2[r * d ..][0..d], s2[r * 2 ..][0..2]);
    try std.testing.expectEqualSlices(u8, &c2, &codes);
    try std.testing.expectEqualSlices(u16, @ptrCast(&s2), @ptrCast(&s));
}
