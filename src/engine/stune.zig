//! Scale-only fine-tune (GSQ's last step): codes fixed, each row's group scales solved
//! jointly for the least sum_r e_r^T H e_r (an ng x ng system a row), rounded to f16 and
//! kept only where that lowers the row's objective.
const std = @import("std");
const la = @import("linalg.zig");
const quantize = @import("quantize.zig");
const Format = @import("qmat.zig").Format;

const RB = 32;

/// Codes, scales and e = w - q of w [rows x d]; h full (refine.regularize). Returns the
/// objective [before, after].
pub fn tune(gpa: std.mem.Allocator, fmt: Format, rows: usize, d: usize, h: []const f32, codes: []const u8, scales: []f16, e: []f32) ![2]f64 {
    const G: usize = fmt.group;
    const pc = fmt.paddedCols(d);
    const ng = pc / G;
    const u = try gpa.alloc(f32, RB * d);
    defer gpa.free(u);
    const p = try gpa.alloc(f32, RB * d);
    defer gpa.free(p);
    const g = try gpa.alloc(f32, RB * d);
    defer gpa.free(g);
    const a = try gpa.alloc(f64, RB * ng * ng);
    defer gpa.free(a);
    var before: f64 = 0;
    var gain: f64 = 0;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += RB) {
        const nr = @min(RB, rows - r0);
        for (0..nr) |r| for (0..d) |j| {
            u[r * d + j] = quantize.qval(codes[(r0 + r) * pc + j], fmt.levels);
        };
        @memset(g[0 .. nr * d], 0);
        la.gemm(nr, d, d, 1, e.ptr + r0 * d, d, h.ptr, d, g.ptr, d);
        for (0..nr) |r| before += la.dot(e[(r0 + r) * d ..][0..d], g[r * d ..][0..d]);
        // A_r[gi][hi] = u_gi^T H u_hi: P = U[:, hi] H[hi, :], then dot within gi
        @memset(a[0 .. nr * ng * ng], 0);
        for (0..ng) |hi| {
            const b0 = hi * G;
            if (b0 >= d) break;
            const wd = @min(G, d - b0);
            @memset(p[0 .. nr * d], 0);
            la.gemm(nr, d, wd, 1, u.ptr + b0, d, h.ptr + b0 * d, d, p.ptr, d);
            for (0..nr) |r| for (0..ng) |gi| {
                const c0 = gi * G;
                if (c0 >= d) break;
                const cw = @min(G, d - c0);
                a[(r * ng + gi) * ng + hi] = la.dot(u[r * d + c0 ..][0..cw], p[r * d + c0 ..][0..cw]);
            };
        }
        for (0..nr) |r| gain += row(fmt, d, ng, a[r * ng * ng ..][0 .. ng * ng], u[r * d ..][0..d], g[r * d ..][0..d], scales[(r0 + r) * ng ..][0..ng], e[(r0 + r) * d ..][0..d]);
    }
    return .{ before, before + gain };
}

/// One row: solve A delta = b (b_g = u_g . (H e)_g), round, keep if better. Returns the change.
fn row(fmt: Format, d: usize, ng: usize, a: []f64, u: []const f32, hg: []const f32, sc: []f16, e: []f32) f64 {
    const G: usize = fmt.group;
    var b: [16]f64 = undefined;
    var m: [16 * 16]f64 = undefined;
    if (ng > 16) return 0;
    var tr: f64 = 0;
    for (0..ng) |i| tr += a[i * ng + i];
    if (!(tr > 0)) return 0;
    for (0..ng) |gi| {
        const c0 = gi * G;
        const cw = if (c0 < d) @min(G, d - c0) else 0;
        b[gi] = la.dot(u[c0..][0..cw], hg[c0..][0..cw]);
        for (0..ng) |hi| m[gi * ng + hi] = a[gi * ng + hi] + if (gi == hi) 1e-9 * tr else 0;
    }
    var x = b;
    if (!solve(m[0 .. ng * ng], ng, x[0..ng])) return 0;
    var dl: [16]f64 = undefined;
    var new: [16]f16 = undefined;
    for (0..ng) |gi| {
        new[gi] = @floatCast(@as(f32, sc[gi]) + @as(f32, @floatCast(x[gi])));
        const v: f32 = new[gi];
        if (!(v > 0) or !std.math.isFinite(v)) return 0;
        dl[gi] = @as(f64, v) - @as(f64, sc[gi]);
    }
    // the change in e^T H e for e -> e - sum dl_g u_g: dl^T A dl - 2 dl^T b
    var dj: f64 = 0;
    for (0..ng) |gi| {
        dj -= 2 * dl[gi] * b[gi];
        for (0..ng) |hi| dj += dl[gi] * a[gi * ng + hi] * dl[hi];
    }
    if (!(dj < 0)) return 0;
    for (0..ng) |gi| {
        sc[gi] = new[gi];
        const c0 = gi * G;
        if (c0 >= d) break;
        const df: f32 = @floatCast(dl[gi]);
        la.axpy(-df, u[c0..][0..@min(G, d - c0)], e[c0..][0..@min(G, d - c0)]);
    }
    return dj;
}

/// m x = b in place for a small SPD m (Cholesky in f64); false if not positive definite.
fn solve(m: []f64, n: usize, x: []f64) bool {
    for (0..n) |i| {
        for (0..i + 1) |j| {
            var s = m[i * n + j];
            for (0..j) |k| s -= m[i * n + k] * m[j * n + k];
            if (i == j) {
                if (!(s > 0)) return false;
                m[i * n + i] = @sqrt(s);
            } else m[i * n + j] = s / m[j * n + j];
        }
    }
    for (0..n) |i| {
        var s = x[i];
        for (0..i) |k| s -= m[i * n + k] * x[k];
        x[i] = s / m[i * n + i];
    }
    var i = n;
    while (i > 0) {
        i -= 1;
        var s = x[i];
        for (i + 1..n) |k| s -= m[k * n + i] * x[k];
        x[i] = s / m[i * n + i];
    }
    return true;
}

test {
    _ = @import("stune_test.zig");
}
