//! Rounding refinement after GPTQ: coordinate descent on sum_r e_r^T H e_r, each code kept
//! within one level of its GPTQ code, then each group's scale refit in closed form (f16).
//! A move is taken only if it lowers the objective. Blocked by scale group: inside a block
//! g = H e stays exact through H's diagonal block; one GEMM per block updates the rest.
const std = @import("std");
const la = @import("linalg.zig");
const quantize = @import("quantize.zig");
const Format = @import("qmat.zig").Format;

/// H (lower triangle, as gram/buildH leave it) into the full symmetric matrix plus the
/// damping GPTQ used: damp * mean(diag).
pub fn regularize(h: []f32, d: usize, damp: f32) void {
    var mean: f64 = 0;
    for (0..d) |i| mean += h[i * d + i];
    mean /= @floatFromInt(d);
    const lam: f32 = if (mean > 0) @floatCast(damp * mean) else 1;
    for (0..d) |i| {
        h[i * d + i] += lam;
        for (0..i) |j| h[j * d + i] = h[i * d + j];
    }
}

/// e = w - q for the codes and scales.
pub fn residual(fmt: Format, rows: usize, d: usize, w: []const f32, codes: []const u8, scales: []const f16, e: []f32) void {
    const pc = fmt.paddedCols(d);
    const ng = pc / fmt.group;
    for (0..rows) |r| for (0..d) |j| {
        const s: f32 = scales[r * ng + j / fmt.group];
        e[r * d + j] = w[r * d + j] - s * quantize.qval(codes[r * pc + j], fmt.levels);
    };
}

/// Refine codes and scales (from gptq.solve) of w [rows x d] against H (full, from
/// `regularize`). e gets w - q. Returns the objective [before, after].
pub fn refine(gpa: std.mem.Allocator, fmt: Format, rows: usize, d: usize, w: []const f32, h: []const f32, passes: usize, e: []f32, codes: []u8, scales: []f16) ![2]f64 {
    const G: usize = fmt.group;
    const pc = fmt.paddedCols(d);
    const ng = pc / G;
    const g = try gpa.alloc(f32, rows * d);
    defer gpa.free(g);
    const dl = try gpa.alloc(f32, rows * G);
    defer gpa.free(dl);
    const q0 = try gpa.dupe(u8, codes[0 .. rows * pc]);
    defer gpa.free(q0);
    residual(fmt, rows, d, w, codes, scales, e);
    @memset(g, 0);
    la.gemm(rows, d, d, 1, e.ptr, d, h.ptr, d, g.ptr, d);
    var before: f64 = 0;
    for (e[0 .. rows * d], g) |a, b| before += a * b;
    var gain: f64 = 0;
    const top: i32 = fmt.levels - 1;
    for (0..passes) |_| {
        var b0: usize = 0;
        while (b0 < d) : (b0 += G) {
            const wd = @min(G, d - b0);
            const hb = h[b0 * d + b0 ..];
            @memset(dl, 0);
            for (0..rows) |r| {
                const si = r * ng + b0 / G;
                const sc: f32 = scales[si];
                if (sc == 0) continue;
                var gl: [256]f32 = undefined;
                @memcpy(gl[0..wd], g[r * d + b0 ..][0..wd]);
                const cr = codes[r * pc + b0 ..][0..wd];
                const c0 = q0[r * pc + b0 ..][0..wd];
                const dr = dl[r * G ..][0..wd];
                const step = 2 * sc;
                for (0..wd) |j| {
                    const hjj = hb[j * d + j];
                    if (!(hjj > 0)) continue;
                    const cur: i32 = cr[j];
                    const lo = @max(@as(i32, c0[j]) - 1, 0);
                    const hi = @min(@as(i32, c0[j]) + 1, top);
                    const want = @as(f32, @floatFromInt(cur)) + gl[j] / (hjj * step);
                    const nc: i32 = @intFromFloat(std.math.clamp(@round(want), @as(f32, @floatFromInt(lo)), @as(f32, @floatFromInt(hi))));
                    if (nc == cur) continue;
                    const dq = step * @as(f32, @floatFromInt(nc - cur));
                    const dj = dq * dq * hjj - 2 * dq * gl[j];
                    if (!(dj < 0)) continue;
                    cr[j] = @intCast(nc);
                    dr[j] += dq;
                    gain += dj;
                    la.axpy(-dq, hb[j * d ..][0..wd], gl[0..wd]);
                }
                // scale: s* = s + u.g / u'Hu with u the code values of the group
                var u: [256]f32 = undefined;
                var hu: [256]f32 = @splat(0);
                for (0..wd) |j| u[j] = quantize.qval(cr[j], fmt.levels);
                for (0..wd) |j| la.axpy(u[j], hb[j * d ..][0..wd], hu[0..wd]);
                const ug = la.dot(u[0..wd], gl[0..wd]);
                const uhu = la.dot(u[0..wd], hu[0..wd]);
                if (!(uhu > 0)) continue;
                const s16: f16 = @floatCast(sc + ug / uhu);
                const ds = @as(f32, s16) - sc;
                const dsj = ds * ds * uhu - 2 * ds * ug;
                if (!(@as(f32, s16) > 0) or !std.math.isFinite(@as(f32, s16)) or !(dsj < 0)) continue;
                scales[si] = s16;
                gain += dsj;
                la.axpy(ds, u[0..wd], dr);
            }
            // q moved by dl: e -= dl, g -= dl H[block, :]
            for (0..rows) |r| for (0..wd) |j| {
                e[r * d + b0 + j] -= dl[r * G + j];
            };
            la.gemm(rows, d, wd, -1, dl.ptr, G, h.ptr + b0 * d, d, g.ptr, d);
        }
    }
    residual(fmt, rows, d, w, codes, scales, e);
    return .{ before, before + gain };
}

test {
    _ = @import("refine_test.zig");
}
