//! AutoRound (sign-gradient rounding) for one expert, onto the experts' midrise levels
//! w ~= s (2c - (L-1)). Ported from intel/auto-round at 641c27e (sign_round/quantizer.py,
//! wrapper.py, data_type/int.py), in its midrise setting: scales start from the
//! imatrix-weighted search, each weight has a rounding offset v (from 0) and each group a
//! scale multiplier m in [0.5, 1.5], both moved by the sign of the straight-through
//! gradient with lr = 1 / iters decayed linearly to 0; the best iterate is kept.
//! Changes from the reference: the best iterate is judged by loss / batch energy; a warm
//! start from given codes (u = c0 + v, lr = 2 / iters) is added.
//!
//! Two objectives: `matrix`, e^T H e with GPTQ's Hessian, and `expert`, the reference's
//! block output error on token minibatches (gate_up, SiLU, rotation and down together).
//!
//! Copyright (c) 2026 Intel Corporation. Copyright (c) the zinc authors (changes).
//! Licensed under the Apache License, Version 2.0 (the "License"); you may not use this
//! file except in compliance with the License. You may obtain a copy of the License at
//! http://www.apache.org/licenses/LICENSE-2.0 (LICENSE-APACHE). Unless required by
//! applicable law or agreed to in writing, software distributed under the License is
//! distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
//! express or implied. See the License for the specific language governing permissions and
//! limitations under the License.
const std = @import("std");
const la = @import("linalg.zig");
const quantize = @import("quantize.zig");
const rot = @import("rot.zig");
const silu = @import("math.zig").silu;
const Format = @import("qmat.zig").Format;

pub const default_iters = 200;
pub const default_batch = 256;

/// One matrix under tuning: codes [rows][padded cols] and scales as the file stores them.
pub const Param = struct {
    fmt: Format,
    rows: usize,
    d: usize,
    w: []const f32,
    warm: bool,
    d0: []f32,
    m: []f32,
    v: []f32,
    base: []u8,
    codes: []u8,
    scales: []f16,
    /// the current quantized weights [rows x d]
    q: []f32,
    best_codes: []u8,
    best_scales: []f16,

    /// With `warm`, codes and scales start from the given ones; otherwise from the
    /// imatrix search (imp: diag of the input Gram).
    pub fn init(gpa: std.mem.Allocator, fmt: Format, rows: usize, d: usize, w: []const f32, imp: []const f32, warm: ?struct { codes: []const u8, scales: []const f16 }) !Param {
        const pc = fmt.paddedCols(d);
        const ng = pc / fmt.group;
        var p: Param = .{ .fmt = fmt, .rows = rows, .d = d, .w = w, .warm = warm != null, .d0 = &.{}, .m = &.{}, .v = &.{}, .base = &.{}, .codes = &.{}, .scales = &.{}, .q = &.{}, .best_codes = &.{}, .best_scales = &.{} };
        errdefer p.deinit(gpa);
        p.d0 = try gpa.alloc(f32, rows * ng);
        p.m = try gpa.alloc(f32, rows * ng);
        p.v = try gpa.alloc(f32, rows * d);
        p.base = try gpa.alloc(u8, rows * pc);
        p.codes = try gpa.alloc(u8, rows * pc);
        p.scales = try gpa.alloc(f16, rows * ng);
        p.q = try gpa.alloc(f32, rows * d);
        p.best_codes = try gpa.alloc(u8, rows * pc);
        p.best_scales = try gpa.alloc(f16, rows * ng);
        if (warm) |s| {
            @memcpy(p.base, s.codes);
            @memcpy(p.scales, s.scales);
        } else for (0..rows) |r| {
            _ = quantize.rowCodes(fmt, .{ .imp = imp }, w[r * d ..][0..d], p.base[r * pc ..][0..pc], p.scales[r * ng ..][0..ng]);
        }
        for (p.d0, p.scales) |*a, s| a.* = s;
        @memset(p.m, 1);
        @memset(p.v, 0);
        @memcpy(p.codes, p.base);
        @memcpy(p.best_codes, p.base);
        @memcpy(p.best_scales, p.scales);
        return p;
    }

    pub fn deinit(p: *Param, gpa: std.mem.Allocator) void {
        inline for (.{ "d0", "m", "v", "base", "codes", "scales", "q", "best_codes", "best_scales" }) |f| gpa.free(@field(p, f));
    }

    /// codes, scales and q from v and m.
    pub fn forward(p: *Param) void {
        const G: usize = p.fmt.group;
        const pc = p.fmt.paddedCols(p.d);
        const ng = pc / G;
        const lm1: f32 = @floatFromInt(p.fmt.levels - 1);
        for (0..p.rows) |r| for (0..ng) |g| {
            const si = r * ng + g;
            const s16: f16 = @floatCast(p.d0[si] * p.m[si]);
            p.scales[si] = s16;
            const s: f32 = s16;
            const inv: f32 = if (s != 0) 0.5 / s else 0;
            for (g * G..@min(p.d, (g + 1) * G)) |j| {
                const i = r * p.d + j;
                if (s == 0) { // an all-zero group keeps its codes
                    p.q[i] = 0;
                    continue;
                }
                const u = if (p.warm) @as(f32, @floatFromInt(p.base[r * pc + j])) + p.v[i] else p.w[i] * inv + lm1 * 0.5 + p.v[i];
                const c = std.math.clamp(@round(u), 0, lm1);
                p.codes[r * pc + j] = @intFromFloat(c);
                p.q[i] = s * (c + c - lm1);
            }
        };
    }

    /// One sign step from grad = dLoss/dq [rows x d] (any positive factor).
    pub fn step(p: *Param, grad: []const f32, lr: f32) void {
        const G: usize = p.fmt.group;
        const pc = p.fmt.paddedCols(p.d);
        const ng = pc / G;
        const lm1: f32 = @floatFromInt(p.fmt.levels - 1);
        for (0..p.rows) |r| for (0..ng) |g| {
            const si = r * ng + g;
            const s: f32 = p.scales[si];
            if (s == 0) continue;
            const inv = 0.5 / s;
            var gm: f32 = 0;
            for (g * G..@min(p.d, (g + 1) * G)) |j| {
                const i = r * p.d + j;
                const u = if (p.warm) @as(f32, @floatFromInt(p.base[r * pc + j])) + p.v[i] else p.w[i] * inv + lm1 * 0.5 + p.v[i];
                // clipped weights pass no gradient to v or to the rounding
                const in = u > -0.5 and u < lm1 + 0.5;
                const c: f32 = @floatFromInt(p.codes[r * pc + j]);
                var ds = c + c - lm1;
                if (in and !p.warm) ds -= p.w[i] / s;
                gm += grad[i] * ds;
                if (in) p.v[i] -= lr * sgn(grad[i]);
            }
            p.m[si] = std.math.clamp(p.m[si] - lr * sgn(gm), 0.5, 1.5);
        };
    }

    pub fn keep(p: *Param) void {
        @memcpy(p.best_codes, p.codes);
        @memcpy(p.best_scales, p.scales);
    }

    /// The kept iterate into codes, scales and e = w - q.
    pub fn result(p: *const Param, e: []f32, codes: []u8, scales: []f16) void {
        @memcpy(codes[0..p.best_codes.len], p.best_codes);
        @memcpy(scales[0..p.best_scales.len], p.best_scales);
        @import("refine.zig").residual(p.fmt, p.rows, p.d, p.w, p.best_codes, p.best_scales, e);
    }
};

fn sgn(x: f32) f32 {
    return if (x > 0) 1 else if (x < 0) -1 else 0;
}

fn rate(p: *const Param, it: usize, iters: usize) f32 {
    const lr0: f32 = @as(f32, if (p.warm) 2 else 1) / @as(f32, @floatFromInt(iters));
    return lr0 * (1 - @as(f32, @floatFromInt(it)) / @as(f32, @floatFromInt(iters)));
}

/// Minimize sum_r e_r^T H e_r (h: full symmetric [d x d]).
pub fn matrix(gpa: std.mem.Allocator, p: *Param, h: []const f32, iters: usize) !void {
    const n = p.rows * p.d;
    const buf = try gpa.alloc(f32, 2 * n);
    defer gpa.free(buf);
    const e = buf[0..n];
    const g = buf[n..];
    var best = std.math.inf(f64);
    for (0..iters + 1) |it| {
        p.forward();
        for (e, p.w[0..n], p.q) |*o, w, q| o.* = w - q;
        @memset(g, 0);
        la.gemm(p.rows, p.d, p.d, 1, e.ptr, p.d, h.ptr, p.d, g.ptr, p.d);
        var loss: f64 = 0;
        for (e, g) |a, b| loss += a * b;
        if (loss < best) {
            best = loss;
            p.keep();
        }
        if (it == iters) break;
        for (g) |*v| v.* = -v.*; // dLoss/dq = -2 e H
        p.step(g, rate(p, it, iters));
    }
}

/// y [n x hid] = down f(gate_up x): gu [2 inter x hid], dn [hid x inter], x [n x hid] as the
/// kernel gets it (rotated when the weights are), signs: down's input rotation.
pub fn forwardExpert(gpa: std.mem.Allocator, gu: []const f32, dn: []const f32, signs: ?[]const f32, x: []const f32, n: usize, hid: usize, inter: usize, y: []f32) !void {
    var b = try Block.init(gpa, hid, inter, @min(n, 256));
    defer b.deinit(gpa);
    var t0: usize = 0;
    while (t0 < n) : (t0 += b.cap) {
        const m = @min(b.cap, n - t0);
        for (0..m) |t| b.load(t, x[(t0 + t) * hid ..][0..hid], m);
        b.run(gu, dn, signs, m);
        for (0..m) |t| for (0..hid) |c| {
            y[(t0 + t) * hid + c] = b.yt[c * m + t];
        };
    }
}

/// Scratch for a minibatch of up to cap tokens.
const Block = struct {
    hid: usize,
    inter: usize,
    cap: usize,
    x: []f32, // [m x hid]
    xt: []f32, // [hid x m]
    pre: []f32, // [2 inter x m]
    h: []f32, // [m x inter], rotated
    ht: []f32, // [inter x m]
    yt: []f32, // [hid x m]

    fn init(gpa: std.mem.Allocator, hid: usize, inter: usize, cap: usize) !Block {
        const buf = try gpa.alloc(f32, cap * (3 * hid + 4 * inter));
        var at: usize = 0;
        const take = struct {
            fn f(b: []f32, i: *usize, len: usize) []f32 {
                defer i.* += len;
                return b[i.*..][0..len];
            }
        }.f;
        return .{ .hid = hid, .inter = inter, .cap = cap, .x = take(buf, &at, cap * hid), .xt = take(buf, &at, cap * hid), .yt = take(buf, &at, cap * hid), .pre = take(buf, &at, 2 * cap * inter), .h = take(buf, &at, cap * inter), .ht = take(buf, &at, cap * inter) };
    }

    fn deinit(b: *Block, gpa: std.mem.Allocator) void {
        gpa.free(b.x.ptr[0 .. b.cap * (3 * b.hid + 4 * b.inter)]);
    }

    fn load(b: *Block, t: usize, row: []const f32, m: usize) void {
        @memcpy(b.x[t * b.hid ..][0..b.hid], row);
        for (row, 0..) |v, c| b.xt[c * m + t] = v;
    }

    fn run(b: *Block, gu: []const f32, dn: []const f32, signs: ?[]const f32, m: usize) void {
        const H = b.hid;
        const I = b.inter;
        const pre = b.pre[0 .. 2 * I * m];
        @memset(pre, 0);
        la.gemm(2 * I, m, H, 1, gu.ptr, H, b.xt.ptr, m, pre.ptr, m);
        for (0..m) |t| for (0..I) |j| {
            b.h[t * I + j] = silu(pre[j * m + t]) * pre[(I + j) * m + t];
        };
        if (signs) |r| rot.rotateRows(r, b.h[0 .. m * I]);
        for (0..m) |t| for (0..I) |j| {
            b.ht[j * m + t] = b.h[t * I + j];
        };
        @memset(b.yt[0 .. H * m], 0);
        la.gemm(H, m, I, 1, dn.ptr, I, b.ht.ptr, m, b.yt.ptr, m);
    }
};

/// Minimize ||target - down_q f(gate_up_q x)||^2 over minibatches of the tokens x [n x hid];
/// target [n x hid] is the full-precision expert output. gu and dn are tuned together.
pub fn expert(gpa: std.mem.Allocator, gu: *Param, dn: *Param, signs: ?[]const f32, x: []const f32, target: []const f32, n: usize, iters: usize, batch: usize, seed: u64) !void {
    const H = gu.d;
    const I = dn.d;
    const m = @min(batch, n);
    var b = try Block.init(gpa, H, I, m);
    defer b.deinit(gpa);
    const buf = try gpa.alloc(f32, H * m + H * I + 2 * I * H + I * H + 2 * I * m);
    defer gpa.free(buf);
    const res = buf[0 .. H * m]; // [hid x m]
    const gdn = buf[H * m ..][0 .. H * I];
    const ggu = buf[H * m + H * I ..][0 .. 2 * I * H];
    const dnt = buf[H * m + H * I + 2 * I * H ..][0 .. I * H];
    const dpre = buf[H * m + H * I + 3 * I * H ..][0 .. 2 * I * m];
    const order = try gpa.alloc(u32, n);
    defer gpa.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    var at: usize = n;
    var best = std.math.inf(f64);
    for (0..iters + 1) |it| {
        if (at + m > n) {
            rnd.shuffle(u32, order);
            at = 0;
        }
        const idx = order[at..][0..m];
        at += m;
        gu.forward();
        dn.forward();
        for (idx, 0..) |t, k| b.load(k, x[t * H ..][0..H], m);
        b.run(gu.q, dn.q, signs, m);
        var loss: f64 = 0;
        var energy: f64 = 0;
        for (idx, 0..) |t, k| for (0..H) |c| {
            const y = target[t * H + c];
            const r = b.yt[c * m + k] - y;
            res[c * m + k] = r;
            loss += r * r;
            energy += y * y;
        };
        if (loss / @max(energy, 1e-30) < best) {
            best = loss / @max(energy, 1e-30);
            gu.keep();
            dn.keep();
        }
        if (it == iters) break;
        // down: dL/dq = r h^T; then r back through down_q and the rotation to f's inputs
        @memset(gdn, 0);
        la.gemm(H, I, m, 1, res.ptr, m, b.h.ptr, I, gdn.ptr, I);
        la.transpose(dn.q.ptr, I, H, I, dnt.ptr, H);
        const gh = b.ht[0 .. I * m]; // dL/dh, [inter x m]
        @memset(gh, 0);
        la.gemm(I, m, H, 1, dnt.ptr, H, res.ptr, m, gh.ptr, m);
        for (0..m) |t| for (0..I) |j| {
            b.h[t * I + j] = gh[j * m + t];
        };
        if (signs) |s| {
            // R^T = D H / sqrt(n)
            const k = 1 / @sqrt(@as(f32, @floatFromInt(I)));
            for (0..m) |t| {
                const row = b.h[t * I ..][0..I];
                rot.fwht(row);
                for (row, s) |*v, sg| v.* *= sg * k;
            }
        }
        for (0..m) |t| for (0..I) |j| {
            const a = b.pre[j * m + t];
            const u = b.pre[(I + j) * m + t];
            const sig = 1 / (1 + @exp(-a));
            const g = b.h[t * I + j];
            dpre[j * m + t] = g * u * sig * (1 + a * (1 - sig));
            dpre[(I + j) * m + t] = g * a * sig;
        };
        @memset(ggu, 0);
        la.gemm(2 * I, H, m, 1, dpre.ptr, m, b.x.ptr, H, ggu.ptr, H);
        dn.step(gdn, rate(dn, it, iters));
        gu.step(ggu, rate(gu, it, iters));
    }
}

test {
    _ = @import("xtune_test.zig");
}
