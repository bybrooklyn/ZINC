//! Round-to-nearest with a fitted scale: for each clip in a small set, alternate code
//! assignment and the closed-form least-squares scale, keep the lowest error. With
//! importance (mean square of each input column), errors are weighted by it, so the fit
//! minimizes the error of the output rather than of the weights.
const std = @import("std");
const qmat = @import("qmat.zig");
const Format = qmat.Format;

pub const Options = struct {
    clips: []const f32 = &.{ 1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5 },
    refit_iters: u8 = 4,
    /// Per-column importance for the row being quantized (null: all equal).
    imp: ?[]const f32 = null,
};

/// Plain absmax rounding, as a baseline to measure against.
pub const rtn: Options = .{ .clips = &.{1.0}, .refit_iters = 0 };

/// Quantize `w` (one row) into `out` (fmt.rowBytes(w.len) bytes). Returns the squared error
/// (importance-weighted when opts.imp is set).
pub fn row(fmt: Format, opts: Options, w: []const f32, out: []u8) f64 {
    std.debug.assert(out.len == fmt.rowBytes(w.len));
    var codes: [256]u8 = undefined;
    var p: usize = 0;
    var col: usize = 0;
    var err: f64 = 0;
    while (col < w.len) : (col += fmt.group) {
        const n = @min(fmt.group, w.len - col);
        const imp = if (opts.imp) |m| m[col..][0..n] else null;
        const fit = group(fmt, opts, w[col..][0..n], imp, codes[0..fmt.group]);
        std.mem.writeInt(u16, out[p..][0..2], @bitCast(fit.d), .little);
        p += 2;
        for (0..fmt.group / qmat.block) |b| {
            qmat.packBlock(fmt.bits, codes[b * qmat.block ..][0..qmat.block], out[p..]);
            p += fmt.blockBytes();
        }
        err += fit.err;
    }
    return err;
}

const Fit = struct { d: f16, err: f64 };

/// q = 2c - (levels - 1), nearest to v / d.
fn code(v: f32, d: f32, levels: u8) u8 {
    const lm1: f32 = @floatFromInt(levels - 1);
    const c = @round((v / d + lm1) / 2.0);
    return @intFromFloat(std.math.clamp(c, 0.0, lm1));
}

fn qval(c: u8, levels: u8) f32 {
    return 2.0 * @as(f32, @floatFromInt(c)) - @as(f32, @floatFromInt(levels - 1));
}

fn group(fmt: Format, opts: Options, w: []const f32, imp: ?[]const f32, codes: []u8) Fit {
    const L = fmt.levels;
    @memset(codes, (L - 1) / 2);
    var amax: f32 = 0;
    for (w) |v| amax = @max(amax, @abs(v));
    if (amax == 0) return .{ .d = 0, .err = 0 };

    var best: Fit = .{ .d = 0, .err = std.math.inf(f64) };
    for (opts.clips) |clip| {
        var d = clip * amax / @as(f32, @floatFromInt(L - 1));
        for (0..opts.refit_iters) |_| {
            var num: f64 = 0;
            var den: f64 = 0;
            for (w, 0..) |v, j| {
                const q = qval(code(v, d, L), L);
                const k: f32 = if (imp) |m| m[j] else 1;
                num += k * v * q;
                den += k * q * q;
            }
            if (den == 0 or num <= 0) break;
            d = @floatCast(num / den);
        }
        const d16: f16 = @floatCast(d);
        const df: f32 = d16;
        if (df == 0) continue;
        var e: f64 = 0;
        for (w, 0..) |v, j| {
            const r = v - df * qval(code(v, df, L), L);
            e += (if (imp) |m| m[j] else 1) * r * r;
        }
        if (e < best.err) best = .{ .d = d16, .err = e };
    }
    const df: f32 = best.d;
    if (df == 0) { // scale underflowed f16: everything rounds to the middle code
        var e: f64 = 0;
        for (w, 0..) |v, j| e += (if (imp) |m| m[j] else 1) * v * v;
        return .{ .d = 0, .err = e };
    }
    for (w, codes[0..w.len]) |v, *c| c.* = code(v, df, L);
    return best;
}

/// Quantize `w` into codes (one per weight, padded to whole groups) and one scale per
/// group, w ~= d (2c - (levels - 1)). Returns the squared error (weighted if opts.imp).
pub fn rowCodes(fmt: Format, opts: Options, w: []const f32, codes: []u8, d: []f16) f64 {
    var err: f64 = 0;
    var g: usize = 0;
    var col: usize = 0;
    while (col < w.len) : ({
        col += fmt.group;
        g += 1;
    }) {
        const n = @min(fmt.group, w.len - col);
        const imp = if (opts.imp) |m| m[col..][0..n] else null;
        const fit = group(fmt, opts, w[col..][0..n], imp, codes[col..][0..fmt.group]);
        d[g] = fit.d;
        err += fit.err;
    }
    return err;
}
