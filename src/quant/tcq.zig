//! TCQ prototype: bitshift trellis-coded quantization (QTIP-style) at 3 bits a weight, laid out
//! as BP3 (8 rows x 128 tiles, 384 bytes) for tools/xq_bench.c's kernel. Weight i of a row's
//! 128-weight group reads an L-bit window of the group's 384-bit stream, bits [3i-5, 3i-5+L)
//! mod 384 (tail-biting), as an index into a 2^L-entry integer codebook; w = s * cb[state].
//! Stream bit b of row r sits in byte 24 (b / 24) + 3r + (b % 24) / 8, bit b % 8 of that.
const std = @import("std");

pub const G = 128;
pub const tile_bytes = 384;

/// The L=7 codebook the real-layer probe measured (docs/30 section 6): Codebook.train(7, 256, 8),
/// kept as numbers so files do not depend on retraining. tcq3 files carry their own copy.
pub const cb7: [128]i8 = .{
    58,  40, 90,  20,   -70, 31,  -49, -29, 13,  -14, 28,  -5,  -6,  -27, -28, 49,
    -82, 10, 45,  -17,  -44, -2,  76,  28,  65,  46,  4,   -15, -27, -50, 18,  -33,
    7,   24, -89, 48,   -25, 61,  -53, -5,  -45, -28, -14, -44, -56, 6,   -97, -32,
    43,  -1, 58,  -12,  35,  20,  -4,  13,  -11, 8,   -38, -62, 72,  33,  -69, 25,
    22,  37, 14,  63,   -45, -20, 64,  -7,  2,   -18, -7,  14,  -6,  49,  8,   -21,
    -22, 14, -8,  42,   27,  79,  69,  6,   108, 28,  -92, 127, 11,  36,  23,  -1,
    -12, 89, -66, -115, 1,   -58, -24, -42, -57, -2,  -72, 58,  34,  14,  -36, -40,
    97,  53, -80, -37,  -21, 20,  9,   -19, 28,  -39, 46,  -34, -29, -15, 37,  -56,
};

pub const Codebook = struct {
    lbits: u4, // 7 or 8
    v: [256]f32 = @splat(0), // integers in [-127, 127] (the kernel's u8 = v + 128)

    pub fn states(c: *const Codebook) usize {
        return @as(usize, 1) << c.lbits;
    }

    /// tcq3's codebook (cb7, as `train(7, 256, 8)` makes it).
    pub fn of7(v: *const [128]i8) Codebook {
        var c: Codebook = .{ .lbits = 7 };
        for (c.v[0..128], v) |*d, s| d.* = @floatFromInt(s);
        return c;
    }

    /// Trained by Lloyd iterations on Viterbi assignments of Gaussian groups (seeded).
    pub fn train(lbits: u4, groups: usize, iters: usize) Codebook {
        var c: Codebook = .{ .lbits = lbits };
        const S = c.states();
        var prng = std.Random.DefaultPrng.init(11);
        const r = prng.random();
        for (c.v[0..S]) |*x| x.* = r.floatNorm(f32);
        var data: [64][G]f32 = undefined;
        var st: [G]u8 = undefined;
        for (0..iters) |_| {
            var sum: [256]f64 = @splat(0);
            var cnt: [256]f64 = @splat(0);
            var g: usize = 0;
            while (g < groups) : (g += 64) {
                var dr = std.Random.DefaultPrng.init(1000 + g);
                for (&data) |*row| for (row) |*x| {
                    x.* = dr.random().floatNorm(f32);
                };
                for (&data) |*row| {
                    const s = c.group(row, null, &st).s;
                    for (row, st) |x, k| {
                        sum[k] += x / s;
                        cnt[k] += 1;
                    }
                }
            }
            for (0..S) |k| if (cnt[k] > 0) {
                c.v[k] = @floatCast(sum[k] / cnt[k]);
            };
        }
        var amax: f32 = 0;
        for (c.v[0..S]) |x| amax = @max(amax, @abs(x));
        for (c.v[0..S]) |*x| x.* = @round(x.* * 127 / amax);
        return c;
    }

    /// Minimize sum_j wt_j (x_j - s cb[st_j])^2 over valid tail-biting state sequences
    /// (`init`: the low L-3 bits of state 0, or null for free). Returns the error.
    pub fn viterbi(c: *const Codebook, x: *const [G]f32, wt: ?*const [G]f32, s: f32, init: ?u8, st: *[G]u8) f32 {
        const S = c.states();
        const M = S >> 3;
        var cost: [256]f32 = undefined;
        var bp: [G][32]u8 = undefined;
        for (0..S) |k| {
            const d = x[0] - s * c.v[k];
            const ok = if (init) |i| (k & (M - 1)) == i else true;
            cost[k] = if (ok) (if (wt) |w| w[0] else 1) * d * d else std.math.inf(f32);
        }
        for (1..G) |j| {
            var best: [32]f32 = undefined;
            for (0..M) |b| {
                var m = cost[b * 8];
                var a: u8 = 0;
                for (1..8) |t| if (cost[b * 8 + t] < m) {
                    m = cost[b * 8 + t];
                    a = @intCast(t);
                };
                best[b] = m;
                bp[j][b] = a;
            }
            const wj: f32 = if (wt) |w| w[j] else 1;
            for (0..S) |k| {
                const d = x[j] - s * c.v[k];
                cost[k] = best[k & (M - 1)] + wj * d * d;
            }
        }
        var e = std.math.inf(f32);
        var last: usize = 0;
        for (0..S) |k| {
            if (init) |i| if ((k >> 3) != i) continue;
            if (cost[k] < e) {
                e = cost[k];
                last = k;
            }
        }
        st[G - 1] = @intCast(last);
        var j: usize = G - 1;
        while (j > 0) : (j -= 1) {
            const b = st[j] & (M - 1);
            st[j - 1] = @intCast((b << 3) | bp[j][b]);
        }
        return e;
    }

    pub const Fit = struct { s: f32, err: f32 };

    /// One group: scale search, tail-biting pass, least-squares refit. st gets the states.
    pub fn group(c: *const Codebook, x: *const [G]f32, wt: ?*const [G]f32, st: *[G]u8) Fit {
        var num: f64 = 0;
        var den: f64 = 0;
        for (x, 0..) |v, j| {
            const k: f32 = if (wt) |w| w[j] else 1;
            num += k * v * v;
            den += k;
        }
        if (num == 0) {
            st.* = @splat(0);
            return .{ .s = 0, .err = 0 };
        }
        var crms: f64 = 0;
        for (c.v[0..c.states()]) |v| crms += v * v;
        const unit: f32 = @floatCast(@sqrt(num / den) / @sqrt(crms / @as(f64, @floatFromInt(c.states()))));
        var best: Fit = .{ .s = unit, .err = std.math.inf(f32) };
        for ([_]f32{ 0.85, 0.95, 1.05, 1.15 }) |f| {
            const e = c.viterbi(x, wt, unit * f, null, st);
            if (e < best.err) best = .{ .s = unit * f, .err = e };
        }
        _ = c.viterbi(x, wt, best.s, null, st);
        var s = best.s;
        for (0..2) |_| {
            const e = c.viterbi(x, wt, s, @intCast(st[G - 1] >> 3), st);
            best = .{ .s = s, .err = e };
            var sn: f64 = 0;
            var sd: f64 = 0;
            for (x, st, 0..) |v, k, j| {
                const w: f32 = if (wt) |ww| ww[j] else 1;
                sn += w * v * c.v[k];
                sd += w * c.v[k] * c.v[k];
            }
            if (sd > 0) s = @floatCast(sn / sd);
        }
        s = @as(f16, @floatCast(s));
        const e = c.viterbi(x, wt, s, @intCast(st[G - 1] >> 3), st);
        return if (e <= best.err) .{ .s = s, .err = e } else blk: {
            const sb: f32 = @as(f16, @floatCast(best.s));
            break :blk .{ .s = sb, .err = c.viterbi(x, wt, sb, @intCast(st[G - 1] >> 3), st) };
        };
    }
};

fn bitPos(r: usize, b: usize) [2]usize {
    return .{ 24 * (b / 24) + 3 * r + (b % 24) / 8, b % 8 };
}

/// Write row r's states (a valid tail-biting sequence) into a tile.
pub fn pack(lbits: u4, st: *const [G]u8, r: usize, tile: *[tile_bytes]u8) void {
    for (0..G) |i| {
        const nw = st[i] >> @intCast(lbits - 3);
        for (0..3) |k| {
            const b = (3 * i + @as(usize, lbits) + 384 - 8 + k) % 384;
            const p = bitPos(r, b);
            const bit: u8 = @as(u8, 1) << @intCast(p[1]);
            if ((nw >> @intCast(k)) & 1 == 1) tile[p[0]] |= bit else tile[p[0]] &= ~bit;
        }
    }
}

/// The reference decoder: state of weight i of row r.
pub fn state(lbits: u4, tile: *const [tile_bytes]u8, r: usize, i: usize) u8 {
    var s: u8 = 0;
    for (0..lbits) |k| {
        const b = (3 * i + 384 - 5 + k) % 384;
        const p = bitPos(r, b);
        s |= ((tile[p[0]] >> @intCast(p[1])) & 1) << @intCast(k);
    }
    return s;
}

test {
    _ = @import("tcq_test.zig");
}

// Step layout ("tcqs"): each 8-row x 8-column step of a tile is its own tail-biting sequence of
// 64 weights, row-major, in the step's 24 bytes: weight (r, j) at position p = 8r + j reads
// bits [3p - 5, 3p - 5 + L) mod 192 (bit b in byte b / 8). GPTQ can then feed errors forward
// every 8 columns; Viterbi below carries each survivor's own in-row feedback (per-survivor).
pub const step_len = 64;

pub fn stepState(lbits: u4, step: *const [24]u8, p: usize) u8 {
    var s: u8 = 0;
    for (0..lbits) |k| {
        const b = (3 * p + 192 - 5 + k) % 192;
        s |= ((step[b / 8] >> @intCast(b % 8)) & 1) << @intCast(k);
    }
    return s;
}

pub fn packStep(lbits: u4, st: *const [step_len]u8, step: *[24]u8) void {
    step.* = @splat(0);
    for (0..step_len) |p| {
        const nw = st[p] >> @intCast(lbits - 3);
        for (0..3) |k| {
            const b = (3 * p + @as(usize, lbits) + 192 - 8 + k) % 192;
            if ((nw >> @intCast(k)) & 1 == 1) step[b / 8] |= @as(u8, 1) << @intCast(b % 8);
        }
    }
}

/// One step: x targets and w weights [8 rows x 8 cols], s row scales, wt column weights,
/// c[j][k] in-row feedback (k > j). Minimizes sum wt_j (x_p + corr_p - s_r cb[st_p])^2 where
/// corr carries C e of the row's earlier columns along each survivor (e = w - q).
/// L=7 runs the vector version (viterbiStep7), the same states and error bit for bit.
pub fn viterbiStep(cb: *const Codebook, x: *const [step_len]f32, w: *const [step_len]f32, s: *const [8]f32, wt: *const [8]f32, c: *const [8][8]f32, init: ?u8, st: *[step_len]u8) f32 {
    if (cb.lbits == 7) return viterbiStep7(cb, x, w, s, wt, c, init, st);
    return viterbiStepScalar(cb, x, w, s, wt, c, init, st);
}

const V = @Vector(16, f32);
const VB = @Vector(16, u8);

/// Shuffle mask of one stage of toT: 64-bit blocks c of rows r and r + d swap where c & d differ.
fn tMask(comptime d: usize, comptime upper: bool) @Vector(16, i32) {
    var m: [16]i32 = undefined;
    for (0..8) |c| for (0..2) |h| {
        const lane = 2 * c + h;
        const src: i32 = if (!upper)
            (if (c & d == 0) lane else ~@as(i32, 2 * (c - d) + h))
        else
            (if (c & d == 0) 2 * (c + d) + h else ~@as(i32, lane));
        m[lane] = src;
    };
    return m;
}

/// 128 values from state order (a[i] lane m: state 16i + m, the states a step makes) to
/// predecessor order (lane m of vector t: state 8m + t; state 16i + m's predecessors are
/// 8m + t, t < 8, so vector t serves every i).
fn toT(a: [8]V) [8]V {
    const pair = comptime blk: {
        var m: [16]i32 = undefined;
        for (0..8) |t| for (0..2) |h| {
            m[2 * t + h] = 8 * h + t;
        };
        break :blk m;
    };
    var x: [8]V = undefined;
    for (0..8) |i| x[i] = @shuffle(f32, a[i], undefined, pair);
    // now block t of x[i] is (state 16i + t, 16i + 8 + t): transpose the 8x8 blocks
    inline for ([_]usize{ 4, 2, 1 }) |d| {
        inline for (0..8) |r| if (r & d == 0) {
            const lo = x[r];
            const hi = x[r + d];
            x[r] = @shuffle(f32, lo, hi, tMask(d, false));
            x[r + d] = @shuffle(f32, lo, hi, tMask(d, true));
        };
    }
    return x;
}

/// viterbiStepScalar for L=7 on 16-wide vectors: the same operations in the same order on
/// each (state, predecessor) pair, and ties to the lowest predecessor, so the same result.
fn viterbiStep7(cb: *const Codebook, x: *const [step_len]f32, w: *const [step_len]f32, s: *const [8]f32, wt: *const [8]f32, c: *const [8][8]f32, init: ?u8, st: *[step_len]u8) f32 {
    const inf: V = @splat(std.math.inf(f32));
    const zero: V = @splat(0);
    const iota = std.simd.iota(u8, 16);
    var cbv: [8]V = undefined;
    for (0..8) |i| cbv[i] = cb.v[16 * i ..][0..16].*;
    var cost: [8]V = undefined; // state order
    var costT: [8]V = undefined; // predecessor order
    var corrT: [8][8]V = undefined; // [column kk][t], predecessor order
    var nc: [8][8]V = undefined; // [kk][i], state order
    var bp: [step_len][128]u8 = undefined;
    for (0..8) |i| {
        const q = @as(V, @splat(s[0])) * cbv[i];
        const d = @as(V, @splat(x[0])) - q;
        const v = @as(V, @splat(wt[0])) * d * d;
        // state 16i + m: its low 4 bits are m
        cost[i] = if (init) |ii| @select(f32, iota == @as(VB, @splat(ii)), v, inf) else v;
        const e0 = @as(V, @splat(w[0])) - q;
        for (1..8) |kk| nc[kk][i] = @as(V, @splat(c[0][kk])) * e0;
    }
    costT = toT(cost);
    for (1..8) |kk| corrT[kk] = toT(nc[kk]);
    for (1..step_len) |p| {
        const r = p / 8;
        const j = p % 8;
        var tt: [8]V = undefined;
        for (0..8) |t| tt[t] = @as(V, @splat(x[p])) + (if (j == 0) zero else corrT[j][t]);
        const sv: V = @splat(s[r]);
        const wv: V = @splat(wt[j]);
        for (0..8) |i| {
            const q = sv * cbv[i];
            var best = inf;
            var arg: VB = @splat(0);
            inline for (0..8) |t| {
                const d = tt[t] - q;
                const v = costT[t] + wv * d * d;
                const lt = v < best;
                best = @select(f32, lt, v, best);
                arg = @select(u8, lt, @as(VB, @splat(t)), arg);
            }
            cost[i] = best;
            bp[p][16 * i ..][0..16].* = arg;
            if (j < 7) {
                const e = @as(V, @splat(w[p])) - q;
                for (j + 1..8) |kk| {
                    var b = zero;
                    if (j > 0) {
                        b = corrT[kk][0];
                        inline for (1..8) |t| b = @select(f32, arg == @as(VB, @splat(t)), corrT[kk][t], b);
                    }
                    nc[kk][i] = b + @as(V, @splat(c[j][kk])) * e;
                }
            }
        }
        costT = toT(cost);
        if (j < 7) for (j + 1..8) |kk| {
            corrT[kk] = toT(nc[kk]);
        };
    }
    const fin: [128]f32 = @bitCast(cost);
    var e = std.math.inf(f32);
    var last: usize = 0;
    for (0..128) |k| {
        if (init) |i| if ((k >> 3) != i) continue;
        if (fin[k] < e) {
            e = fin[k];
            last = k;
        }
    }
    st[step_len - 1] = @intCast(last);
    var p: usize = step_len - 1;
    while (p > 0) : (p -= 1) st[p - 1] = @intCast(((st[p] & 15) << 3) | bp[p][st[p]]);
    return e;
}

/// The reference Viterbi for viterbiStep (any L).
pub fn viterbiStepScalar(cb: *const Codebook, x: *const [step_len]f32, w: *const [step_len]f32, s: *const [8]f32, wt: *const [8]f32, c: *const [8][8]f32, init: ?u8, st: *[step_len]u8) f32 {
    const n = cb.states();
    const M = n >> 3;
    var cost: [2][256]f32 = undefined;
    var corr: [2][256][8]f32 = undefined;
    var bp: [step_len][256]u8 = undefined;
    for (0..n) |k| {
        const q = s[0] * cb.v[k];
        const d = x[0] - q;
        const ok = if (init) |i| (k & (M - 1)) == i else true;
        cost[0][k] = if (ok) wt[0] * d * d else std.math.inf(f32);
        corr[0][k] = @splat(0);
        for (1..8) |j| corr[0][k][j] = c[0][j] * (w[0] - q);
    }
    for (1..step_len) |p| {
        const r = p / 8;
        const j = p % 8;
        const a = (p - 1) & 1;
        const b = p & 1;
        for (0..n) |k| {
            const q = s[r] * cb.v[k];
            const base = (k & (M - 1)) << 3;
            var best = std.math.inf(f32);
            var bi: usize = base;
            for (base..base + 8) |pr| {
                const t = x[p] + (if (j == 0) 0 else corr[a][pr][j]);
                const v = cost[a][pr] + wt[j] * (t - q) * (t - q);
                if (v < best) {
                    best = v;
                    bi = pr;
                }
            }
            cost[b][k] = best;
            bp[p][k] = @intCast(bi & 7);
            if (j == 0) corr[b][k] = @splat(0) else corr[b][k] = corr[a][bi];
            const ej = w[p] - q;
            for (j + 1..8) |kk| corr[b][k][kk] += c[j][kk] * ej;
        }
    }
    const l = (step_len - 1) & 1;
    var e = std.math.inf(f32);
    var last: usize = 0;
    for (0..n) |k| {
        if (init) |i| if ((k >> 3) != i) continue;
        if (cost[l][k] < e) {
            e = cost[l][k];
            last = k;
        }
    }
    st[step_len - 1] = @intCast(last);
    var p: usize = step_len - 1;
    while (p > 0) : (p -= 1) st[p - 1] = @intCast(((st[p] & (M - 1)) << 3) | bp[p][st[p]]);
    return e;
}
