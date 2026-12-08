const std = @import("std");
const gl = @import("gptq_layer.zig");
const gptq = @import("gptq.zig");
const awq = @import("awq.zig");
const ar = @import("autoround.zig");
const xtune = @import("xtune.zig");
const rot = @import("rot.zig");
const refine = @import("refine.zig");
const silu = @import("math.zig").silu;
const Format = @import("qmat.zig").Format;

const f3: Format = .{ .bits = 3, .levels = 8, .group = 128 };
const f4: Format = .{ .bits = 4, .levels = 16, .group = 128 };

fn normal(rnd: std.Random, x: []f32, k: f32) void {
    for (x) |*v| v.* = k * rnd.floatNorm(f32);
}

test "AWQ fold: scaling up's rows by 1/s leaves GPTQ's codes and scales the scales" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    const rows = 16;
    const d = 128;
    const n = 300;
    var w: [rows * d]f32 = undefined;
    var x: [n * d]f32 = undefined;
    normal(rnd, &w, 0.02);
    normal(rnd, &x, 1);
    var w2 = w;
    for (0..rows) |r| for (w2[r * d ..][0..d]) |*v| {
        v.* /= if (r % 2 == 0) 4 else 0.25;
    };
    var e: [rows * d]f32 = undefined;
    var codes: [2][rows * d]u8 = undefined;
    var sc: [2][rows]f16 = undefined;
    _ = try gl.quantW(gpa, .gptq, f3, rows, d, &w, &x, n, null, .{}, &e, &codes[0], &sc[0]);
    _ = try gl.quantW(gpa, .gptq, f3, rows, d, &w2, &x, n, null, .{}, &e, &codes[1], &sc[1]);
    try std.testing.expectEqualSlices(u8, &codes[0], &codes[1]);
    for (sc[0], sc[1], 0..) |a, b, r| try std.testing.expectApproxEqRel(@as(f32, a) / @as(f32, if (r % 2 == 0) 4 else 0.25), @as(f32, b), 1e-3);
}

test "AWQ: scaled and rotated weights, inputs and prior keep W x and R S^-1 A S^-1 R^T" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(4);
    const rnd = prng.random();
    const I = 64;
    const rows = 8;
    const n = 100;
    var w: [rows * I]f32 = undefined;
    var x: [n * I]f32 = undefined;
    normal(rnd, &w, 1);
    normal(rnd, &x, 1);
    var mean: [I]f32 = undefined;
    for (&mean, 0..) |*m, j| m.* = if (j == 5) 40 else 1 + @as(f32, @floatFromInt(j % 3));
    var s: [I]f32 = undefined;
    awq.scalesFor(&mean, 0.5, &s);
    var signs: [I]f32 = undefined;
    rot.fillSigns(7, &signs);
    var w2 = w;
    var x2 = x;
    awq.apply(&s, &signs, &w2, &x2);
    for (0..rows) |r| for (0..4) |t| {
        var a: f32 = 0;
        var b: f32 = 0;
        for (0..I) |j| {
            a += w[r * I + j] * x[t * I + j];
            b += w2[r * I + j] * x2[t * I + j];
        }
        try std.testing.expectApproxEqAbs(a, b, 1e-3);
    };
    const g = try gl.avgRows(gpa, null, &x, I);
    defer gpa.free(g);
    @import("linalg.zig").symmetrize(g, I);
    const p = try awq.prior(gpa, g, &s, &signs);
    defer gpa.free(p);
    const g2 = try gl.avgRows(gpa, null, &x2, I);
    defer gpa.free(g2);
    for (0..I) |i| for (0..i + 1) |j| try std.testing.expectApproxEqAbs(g2[i * I + j], p[i * I + j], 1e-3);
}

test "AutoRound on a Hessian lowers e^T H e below imatrix rounding; result matches e" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    const rows = 8;
    const d = 128;
    const n = 400;
    var w: [rows * d]f32 = undefined;
    var x: [n * d]f32 = undefined;
    normal(rnd, &w, 0.02);
    for (0..n) |t| {
        const common = rnd.floatNorm(f32);
        for (x[t * d ..][0..d]) |*v| v.* = common + 0.5 * rnd.floatNorm(f32);
    }
    const h = try gpa.alloc(f32, d * d);
    defer gpa.free(h);
    const xt = try gpa.alloc(f32, d * n);
    defer gpa.free(xt);
    gl.buildH(&x, n, d, null, 0, xt, h);
    refine.regularize(h, d, 0.01);
    var imp: [d]f32 = undefined;
    for (&imp, 0..) |*v, i| v.* = h[i * d + i];
    var p = try ar.Param.init(gpa, f3, rows, d, &w, &imp, null);
    defer p.deinit(gpa);
    const obj = struct {
        fn f(e: []const f32, hh: []const f32) f64 {
            var s: f64 = 0;
            for (0..rows) |r| for (0..d) |i| for (0..d) |j| {
                s += e[r * d + i] * hh[i * d + j] * e[r * d + j];
            };
            return s;
        }
    }.f;
    var e: [rows * d]f32 = undefined;
    var codes: [rows * d]u8 = undefined;
    var sc: [rows]f16 = undefined;
    p.result(&e, &codes, &sc);
    const before = obj(&e, h);
    try ar.matrix(gpa, &p, h, 200);
    p.result(&e, &codes, &sc);
    try std.testing.expect(obj(&e, h) < 0.7 * before);
}

test "expert forward matches the plain computation; AutoRound lowers its output error" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(6);
    const rnd = prng.random();
    const H = 128;
    const I = 64;
    const n = 200;
    const w = try gpa.alloc(f32, 3 * I * H + 2 * n * H + n * I);
    defer gpa.free(w);
    const gu = w[0 .. 2 * I * H];
    const dn = w[2 * I * H ..][0 .. H * I];
    const x = w[3 * I * H ..][0 .. n * H];
    const y = w[3 * I * H + n * H ..][0 .. n * H];
    const act = w[3 * I * H + 2 * n * H ..][0 .. n * I];
    normal(rnd, gu, 0.1);
    normal(rnd, dn, 0.1);
    normal(rnd, x, 1);
    var signs: [I]f32 = undefined;
    rot.fillSigns(9, &signs);
    try ar.forwardExpert(gpa, gu, dn, &signs, x, n, H, I, y);
    for (0..n) |t| {
        for (0..I) |j| {
            var a: f32 = 0;
            var b: f32 = 0;
            for (0..H) |c| {
                a += gu[j * H + c] * x[t * H + c];
                b += gu[(I + j) * H + c] * x[t * H + c];
            }
            act[t * I + j] = silu(a) * b;
        }
    }
    var h0: [I]f32 = act[0..I].*;
    rot.rotate(&signs, &h0);
    for (0..H) |r| {
        var v: f32 = 0;
        for (0..I) |j| v += dn[r * I + j] * h0[j];
        try std.testing.expectApproxEqAbs(v, y[r], 1e-3);
    }

    // down's rotation here has I = 64 signs, gate_up stays unrotated
    const avg_gu = try gl.avgRows(gpa, null, x, H);
    defer gpa.free(avg_gu);
    const avg_dn = try gl.avgRows(gpa, null, act, I);
    defer gpa.free(avg_dn);
    @import("linalg.zig").symmetrize(avg_dn, I);
    var ones: [H]f32 = @splat(1);
    const ro: rot.Rot = .{ .gu = &ones, .dn = &signs, .gu_seed = 0, .dn_seed = 0 };
    // x goes in rotated: the pipeline rotates gate_up's rows by ro.gu
    const xr = try gpa.dupe(f32, x);
    defer gpa.free(xr);
    rot.rotateRows(&ones, xr);
    // the reference output in stored space: down's rows rotated like its inputs
    const dnr = try gpa.dupe(f32, dn);
    defer gpa.free(dnr);
    rot.rotateRows(&signs, dnr);
    try ar.forwardExpert(gpa, gu, dnr, &signs, x, n, H, I, y);
    var err: [4]f64 = undefined;
    const yq = try gpa.alloc(f32, n * H);
    defer gpa.free(yq);
    for ([_]gl.Options{ .{ .round = .ar, .iters = 1 }, .{ .round = .ar, .iters = 200 }, .{ .awq = true }, .{ .awq = true, .round = .ar_gptq, .iters = 50 } }, &err) |o, *out| {
        var q = try xtune.expert(gpa, o, .{ .fmts = .{ f3, f4 }, .hid = H, .inter = I, .n = n, .gu = gu, .dn = dn, .x = xr, .act = act, .avg_gu = avg_gu, .avg_dn = avg_dn, .ro = ro });
        defer q.deinit(gpa);
        for (0..2) |k| for (q.w[k], q.e[k]) |*a, b| {
            a.* -= b;
        };
        try ar.forwardExpert(gpa, q.w[0], q.w[1], &signs, xr, n, H, I, yq);
        var s: f64 = 0;
        var en: f64 = 0;
        for (y, yq) |a, b| {
            s += (a - b) * (a - b);
            en += a * a;
        }
        out.* = s / en;
    }
    try std.testing.expect(err[1] < 0.8 * err[0]);
    try std.testing.expect(err[2] < 0.1 and err[3] < 0.1);
}
