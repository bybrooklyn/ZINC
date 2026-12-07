//! GPTQ for one matrix W [rows x cols] with input second moment H [cols x cols].
//! Natural column order; one block per scale group. Formulation: with P the reversal,
//! chol(P H P) = M gives H = V V^T, V = P M P upper, so the output error
//! e^T H e = sum_j V_jj^2 (t_j - q_j)^2 where t_j = w_j + sum_{k<j} C_kj e_k,
//! C_kj = V_kj / V_jj and e = w - q. Column j is rounded to t_j: GPTQ's update without
//! inverting H. Each group's scales are fitted (quantize.rowCodes, weights V_jj^2) on t
//! with the errors of earlier groups applied, as GPTQ fits on the updated weights.
const std = @import("std");
const la = @import("linalg.zig");
const quantize = @import("quantize.zig");
const qmat = @import("qmat.zig");
const Format = qmat.Format;

/// H = X^T X (lower triangle) for X [n x d]; xt gets X^T [d x n].
pub fn gram(x: []const f32, n: usize, d: usize, xt: []f32, h: []f32) void {
    for (0..n) |t| for (0..d) |i| {
        xt[i * n + t] = x[t * d + i];
    };
    @memset(h[0 .. d * d], 0);
    if (n > 0) la.gemmLower(d, n, 1, xt.ptr, n, x.ptr, d, h.ptr, d);
}

/// Turn H (lower triangle; consumed) into C (strict upper) and vjj2 = V_jj^2, after adding
/// damp * mean(diag) to the diagonal. scratch: 128 * d floats.
pub fn prepare(h: []f32, d: usize, damp: f32, scratch: []f32, vjj2: []f32) !void {
    var mean: f64 = 0;
    for (0..d) |i| mean += h[i * d + i];
    mean /= @floatFromInt(d);
    const lam: f32 = if (mean > 0) @floatCast(damp * mean) else 1;
    for (0..d) |i| {
        h[i * d + i] += lam;
        for (0..i) |j| h[j * d + i] = h[i * d + j];
    }
    std.mem.reverse(f32, h[0 .. d * d]);
    try la.cholesky(h[0 .. d * d], d, scratch);
    std.mem.reverse(f32, h[0 .. d * d]); // V, upper
    for (0..d) |j| {
        const v = h[j * d + j];
        vjj2[j] = v * v;
        const inv = 1 / v;
        for (0..j) |k| h[k * d + j] *= inv;
    }
}

/// Code nearest v / d, as quantize.groupVec computes it.
inline fn codeOf(v: f32, inv: f32, lm1: f32) u8 {
    return @intFromFloat(std.math.clamp(@round((v * inv + lm1) * 0.5), 0, lm1));
}

/// Quantize w [rows x d] with C, vjj2 from `prepare`. codes [rows][fmt.paddedCols(d)]
/// (padding gets the middle code, as quantize does), scales [rows][groups]. e gets w - q
/// [rows x d]; t is rows * fmt.group scratch. Returns sum_j vjj2_j (t_j - q_j)^2 = e^T H e.
pub fn solve(fmt: Format, rows: usize, d: usize, w: []const f32, c: []const f32, vjj2: []const f32, e: []f32, t: []f32, codes: []u8, scales: []f16) f64 {
    const G: usize = fmt.group;
    const pc = fmt.paddedCols(d);
    const ng = pc / G;
    const lm1: f32 = @floatFromInt(fmt.levels - 1);
    const mid: u8 = (fmt.levels - 1) / 2;
    var err: f64 = 0;
    var b0: usize = 0;
    var g: usize = 0;
    while (b0 < d) : ({
        b0 += G;
        g += 1;
    }) {
        const wd = @min(G, d - b0);
        for (0..rows) |r| @memcpy(t[r * G ..][0..wd], w[r * d + b0 ..][0..wd]);
        if (b0 > 0) la.gemm(rows, wd, b0, 1, e.ptr, d, c.ptr + b0, d, t.ptr, G);
        for (0..rows) |r| {
            const tr = t[r * G ..][0..wd];
            var tmp: [256]u8 = undefined;
            var sc: [1]f16 = undefined;
            _ = quantize.rowCodes(fmt, .{ .imp = vjj2[b0..][0..wd] }, tr, tmp[0..G], &sc);
            scales[r * ng + g] = sc[0];
            const df: f32 = sc[0];
            const inv: f32 = if (df != 0) 1 / df else 0;
            const cr = codes[r * pc + b0 ..][0..G];
            @memset(cr, mid);
            for (0..wd) |j| {
                const cj = if (df != 0) codeOf(tr[j], inv, lm1) else mid;
                cr[j] = cj;
                const q = df * quantize.qval(cj, fmt.levels);
                const ej = w[r * d + b0 + j] - q;
                e[r * d + b0 + j] = ej;
                const diff = tr[j] - q;
                err += vjj2[b0 + j] * diff * diff;
                la.axpy(ej, c[(b0 + j) * d + b0 + j + 1 ..][0 .. wd - j - 1], tr[j + 1 ..]);
            }
        }
    }
    return err;
}

/// Output energy and error on samples: ||W X^T||^2 and ||E X^T||^2, xt [d x n].
pub fn outErr(rows: usize, d: usize, w: []const f32, e: []const f32, xt: []const f32, n: usize, buf: []f32) [2]f64 {
    var res: [2]f64 = .{ 0, 0 };
    if (n == 0) return res;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += 64) {
        const m = @min(64, rows - r0);
        for ([_][]const f32{ w, e }, 0..) |src, k| {
            const y = buf[0 .. m * n];
            @memset(y, 0);
            la.gemm(m, n, d, 1, src.ptr + r0 * d, d, xt.ptr, n, y.ptr, n);
            for (y) |v| res[k] += v * v;
        }
    }
    return res;
}

/// Round to nearest with fitted scales weighted by imp (the imatrix quantizer); e = w - q.
pub fn rtn(fmt: Format, rows: usize, d: usize, w: []const f32, imp: ?[]const f32, e: []f32, codes: []u8, scales: []f16) void {
    const pc = fmt.paddedCols(d);
    const ng = pc / fmt.group;
    for (0..rows) |r| {
        const cr = codes[r * pc ..][0..pc];
        _ = quantize.rowCodes(fmt, .{ .imp = imp }, w[r * d ..][0..d], cr, scales[r * ng ..][0..ng]);
        for (0..d) |j| e[r * d + j] = w[r * d + j] - @as(f32, scales[r * ng + j / fmt.group]) * quantize.qval(cr[j], fmt.levels);
    }
}

test {
    _ = @import("gptq_test.zig");
}
