//! AWQ's input scaling for one expert's down_proj: down'[:, j] = down[:, j] * s_j, up'_j =
//! up_j / s_j, so the product is unchanged and the experts file needs no new field. gate_up's
//! input is the MoE input, shared with the trunk, so it cannot be scaled from the experts
//! file. The search is `_search_module_scale` of mit-han-lab/llm-awq (awq/quantize/
//! auto_scale.py at d6e797a), with GPTQ as the quantizer and, before it, the rotation:
//! s = mean|act|^ratio over a 20-step grid, normalized by sqrt(max * min), lowest output
//! error on the fitting tokens.
//!
//! MIT License. Copyright (c) 2023 MIT HAN Lab. Permission is hereby granted, free of charge,
//! to any person obtaining a copy of this software and associated documentation files (the
//! "Software"), to deal in the Software without restriction, including without limitation
//! the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is furnished to do so,
//! subject to the following conditions: The above copyright notice and this permission notice
//! shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS
//! PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
//! LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
//! NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
//! CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
//! ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
//! THE SOFTWARE.
const std = @import("std");
const gl = @import("gptq_layer.zig");
const la = @import("linalg.zig");
const rot = @import("rot.zig");
const Format = @import("qmat.zig").Format;

pub const grid = 20;
/// Bound on s: the up rows' f16 scales stay normal.
const limit = 16.0;

/// s for one grid point from each input channel's mean magnitude.
pub fn scalesFor(mean_abs: []const f32, ratio: f32, s: []f32) void {
    var lo: f32 = std.math.inf(f32);
    var hi: f32 = 0;
    for (s, mean_abs) |*o, m| {
        o.* = @max(std.math.pow(f32, m, ratio), 1e-4);
        lo = @min(lo, o.*);
        hi = @max(hi, o.*);
    }
    const mid = @sqrt(lo * hi);
    for (s) |*o| o.* = std.math.clamp(o.* / mid, 1.0 / limit, limit);
}

/// down [rows x I] and its inputs act [n x I] scaled by s, then rotated.
pub fn apply(s: []const f32, signs: ?[]const f32, dn: []f32, act: []f32) void {
    const I = s.len;
    var i: usize = 0;
    while (i < dn.len) : (i += I) for (dn[i..][0..I], s) |*v, k| {
        v.* *= k;
    };
    i = 0;
    while (i < act.len) : (i += I) for (act[i..][0..I], s) |*v, k| {
        v.* /= k;
    };
    if (signs) |r| {
        rot.rotateRows(r, dn);
        rot.rotateRows(r, act);
    }
}

/// The layer-average Gram of down's inputs (a: full symmetric [I x I], unscaled, unrotated)
/// for the scaled, rotated inputs: R S^-1 A S^-1 R^T.
pub fn prior(gpa: std.mem.Allocator, a: []const f32, s: []const f32, signs: ?[]const f32) ![]f32 {
    const I = s.len;
    const out = try gpa.alloc(f32, I * I);
    errdefer gpa.free(out);
    for (0..I) |i| for (0..I) |j| {
        out[i * I + j] = a[i * I + j] / (s[i] * s[j]);
    };
    if (signs) |r| {
        const t = try gpa.alloc(f32, I * I);
        defer gpa.free(t);
        rot.rotateRows(r, out);
        la.transpose(out.ptr, I, I, I, t.ptr, I);
        rot.rotateRows(r, t);
        @memcpy(out, t);
    }
    return out;
}

/// Search s [I] for down [rows x I] and the fitting inputs act [n x I] (both unrotated).
/// avg: full symmetric layer Gram. Fewer than min_tokens: s = 1. Returns the chosen ratio.
pub fn search(gpa: std.mem.Allocator, fmt: Format, rows: usize, dn: []const f32, act: []const f32, n: usize, avg: []const f32, signs: ?[]const f32, o: gl.Options, s: []f32) !f32 {
    const I = s.len;
    @memset(s, 1);
    if (n < o.min_tokens) return 0;
    const mean = try gpa.alloc(f32, I);
    defer gpa.free(mean);
    @memset(mean, 0);
    for (0..n) |t| for (mean, act[t * I ..][0..I]) |*m, v| {
        m.* += @abs(v);
    };
    for (mean) |*m| m.* /= @floatFromInt(n);
    const w = try gpa.alloc(f32, 2 * rows * I);
    defer gpa.free(w);
    const x = try gpa.alloc(f32, n * I);
    defer gpa.free(x);
    const codes = try gpa.alloc(u8, rows * fmt.paddedCols(I));
    defer gpa.free(codes);
    const sc = try gpa.alloc(f16, rows * fmt.paddedCols(I) / fmt.group);
    defer gpa.free(sc);
    const cur = try gpa.alloc(f32, I);
    defer gpa.free(cur);
    var plain = o;
    plain.refine = 0;
    plain.scale_tune = false;
    var best = std.math.inf(f64);
    var ratio: f32 = 0;
    for (0..grid) |g| {
        const r = @as(f32, @floatFromInt(g)) / grid;
        scalesFor(mean, r, cur);
        @memcpy(w[0 .. rows * I], dn[0 .. rows * I]);
        @memcpy(x, act[0 .. n * I]);
        apply(cur, signs, w[0 .. rows * I], x);
        const p = try prior(gpa, avg, cur, signs);
        defer gpa.free(p);
        const err = (try gl.quantW(gpa, .gptq, fmt, rows, I, w[0 .. rows * I], x, n, p, plain, w[rows * I ..], codes, sc))[1];
        if (err < best) {
            best = err;
            ratio = r;
            @memcpy(s, cur);
        }
    }
    return ratio;
}
