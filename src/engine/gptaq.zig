//! GPTAQ-style targets inside an expert: down sees the quantized gate_up's activations X~
//! but should still give the original W X. min ||X W^T - X~ Q^T||^2 is GPTQ on H~ = X~^T X~
//! with target W' = W + W (X - X~)^T X~ H~^-1 (H~ blended and damped as quantW does).
//! Kept only if it lowers that objective on the calibration tokens versus plain GPTQ.
const std = @import("std");
const la = @import("linalg.zig");
const gl = @import("gptq_layer.zig");
const silu = @import("math.zig").silu;
const Format = @import("qmat.zig").Format;

/// down's inputs from the quantized gate_up: silu(g) * u of x (q = w - e) [n x I].
pub fn actQ(gpa: std.mem.Allocator, x: []const f32, n: usize, H: usize, I: usize, w: []const f32, e: []const f32) ![]f32 {
    const qt = try gpa.alloc(f32, H * 2 * I);
    defer gpa.free(qt);
    const q = try gpa.alloc(f32, 2 * I * H);
    defer gpa.free(q);
    for (q, w[0 .. 2 * I * H], e[0 .. 2 * I * H]) |*o, a, b| o.* = a - b;
    la.transpose(q.ptr, H, 2 * I, H, qt.ptr, 2 * I);
    const pre = try gpa.alloc(f32, @max(1, n) * 2 * I);
    defer gpa.free(pre);
    @memset(pre, 0);
    if (n > 0) la.gemm(n, 2 * I, H, 1, x.ptr, H, qt.ptr, 2 * I, pre.ptr, 2 * I);
    const act = try gpa.alloc(f32, n * I);
    for (0..n) |t| for (0..I) |j| {
        act[t * I + j] = silu(pre[t * 2 * I + j]) * pre[t * 2 * I + I + j];
    };
    return act;
}

/// ||X W^T - X~ (W - E)^T||^2 = ||D + X~ E^T||^2 with D = (X - X~) W^T [n x rows].
pub fn objective(gpa: std.mem.Allocator, rows: usize, d: usize, xq: []const f32, n: usize, dw: []const f32, e: []const f32) !f64 {
    const et = try gpa.alloc(f32, d * rows);
    defer gpa.free(et);
    la.transpose(e.ptr, d, rows, d, et.ptr, rows);
    const r = try gpa.dupe(f32, dw[0 .. n * rows]);
    defer gpa.free(r);
    la.gemm(n, rows, d, 1, xq.ptr, d, et.ptr, rows, r.ptr, rows);
    var s: f64 = 0;
    for (r) |v| s += v * v;
    return s;
}

/// The inverse of SPD a [d x d] (lower read; full out), damped by damp * mean(diag).
fn spdInverse(gpa: std.mem.Allocator, a: []f32, d: usize, damp: f32) !void {
    var mean: f64 = 0;
    for (0..d) |i| mean += a[i * d + i];
    mean /= @floatFromInt(d);
    const lam: f32 = if (mean > 0) @floatCast(damp * mean) else 1;
    for (0..d) |i| a[i * d + i] += lam;
    const sc = try gpa.alloc(f32, 128 * d);
    defer gpa.free(sc);
    try la.cholesky(a, d, sc);
    // Li = L^-1 (lower), row by row; then a = Li^T Li
    const li = try gpa.alloc(f32, 2 * d * d);
    defer gpa.free(li);
    const l = li[0 .. d * d];
    const lt = li[d * d ..];
    @memset(l, 0);
    for (0..d) |i| {
        const ri = l[i * d ..][0 .. i + 1];
        ri[i] = 1;
        for (0..i) |k| la.axpy(-a[i * d + k], l[k * d ..][0 .. k + 1], ri[0 .. k + 1]);
        const inv = 1 / a[i * d + i];
        for (ri) |*v| v.* *= inv;
    }
    la.transpose(l.ptr, d, d, d, lt.ptr, d);
    @memset(a, 0);
    la.gemm(d, d, d, 1, lt.ptr, d, l.ptr, d, a.ptr, d);
}

/// quantW for down with inputs x (original) and xq (from the quantized gate_up): the plain
/// GPTQ result or the GPTAQ one, whichever has the lower objective. Returns quantW's stats.
pub fn quantDown(gpa: std.mem.Allocator, fmt: Format, rows: usize, d: usize, w: []const f32, x: []const f32, xq: []const f32, n: usize, avg: ?[]const f32, o: gl.Options, e: []f32, codes: []u8, scales: []f16) ![2]f64 {
    const st = try gl.quantW(gpa, .gptq, fmt, rows, d, w, x, n, avg, o, e, codes, scales);
    if (n < o.min_tokens or n == 0) return st;
    const nd = n * d;
    const buf = try gpa.alloc(f32, 2 * nd + n * rows + 2 * d * d + 2 * rows * d);
    defer gpa.free(buf);
    const dx = buf[0..nd]; // X - X~
    const dxt = buf[nd..][0..nd];
    const dw = buf[2 * nd ..][0 .. n * rows];
    const m = buf[2 * nd + n * rows ..][0 .. d * d];
    const hq = buf[2 * nd + n * rows + d * d ..][0 .. d * d];
    const wm = buf[2 * nd + n * rows + 2 * d * d ..][0 .. rows * d];
    const w1 = buf[2 * nd + n * rows + 2 * d * d + rows * d ..][0 .. rows * d];
    for (dx, x[0..nd], xq[0..nd]) |*v, a, b| v.* = a - b;
    // D = (X - X~) W^T
    const wt = try gpa.alloc(f32, d * rows);
    defer gpa.free(wt);
    la.transpose(w.ptr, d, rows, d, wt.ptr, rows);
    @memset(dw, 0);
    la.gemm(n, rows, d, 1, dx.ptr, d, wt.ptr, rows, dw.ptr, rows);
    // the correction is fitted on the first 3/4 of the tokens and judged on the rest
    // (judged in-sample it overfits: worse held-out on synthetic data)
    const nf = n - n / 4;
    const nv = n - nf;
    if (nv == 0) return st;
    const j0 = try objective(gpa, rows, d, xq[nf * d ..], nv, dw[nf * rows ..], e);
    // W' = W + a W M H~^-1, M = (X - X~)^T X~ / (n + prior) over the fitting tokens;
    // a shrinks the correction (synthetic: a = 1 hurts held-out, 0.1-0.3 helps a little)
    la.transpose(dx.ptr, d, nf, d, dxt.ptr, nf);
    @memset(m, 0);
    const p: f32 = if (avg != null) o.prior else 0;
    la.gemm(d, d, nf, 1 / (@as(f32, @floatFromInt(nf)) + p), dxt.ptr, nf, xq.ptr, d, m.ptr, d);
    gl.buildH(xq, nf, d, avg, o.prior, dxt, hq);
    spdInverse(gpa, hq, d, o.damp) catch return st;
    @memset(w1, 0);
    la.gemm(rows, d, d, 1, w.ptr, d, m.ptr, d, w1.ptr, d);
    @memset(wm, 0);
    la.gemm(rows, d, d, 1, w1.ptr, d, hq.ptr, d, wm.ptr, d); // W M H~^-1
    const e1 = try gpa.alloc(f32, rows * d);
    defer gpa.free(e1);
    const c1 = try gpa.alloc(u8, codes.len);
    defer gpa.free(c1);
    const s1 = try gpa.alloc(f16, scales.len);
    defer gpa.free(s1);
    var best = j0;
    for ([_]f32{ 0.1, 0.3 }) |al| {
        for (w1, w[0 .. rows * d], wm) |*o1, a, c| o1.* = a + al * c;
        _ = try gl.quantW(gpa, .gptq, fmt, rows, d, w1, xq, n, avg, o, e1, c1, s1);
        // e1 = w' - q: back to w - q
        for (e1, w[0 .. rows * d], w1) |*v, a, b2| v.* += a - b2;
        const j1 = try objective(gpa, rows, d, xq[nf * d ..], nv, dw[nf * rows ..], e1);
        if (!(j1 < best)) continue;
        best = j1;
        @memcpy(e[0 .. rows * d], e1);
        @memcpy(codes, c1);
        @memcpy(scales, s1);
    }
    return st;
}

test {
    _ = @import("gptaq_test.zig");
}
