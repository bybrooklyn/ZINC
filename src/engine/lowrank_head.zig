//! A low-rank candidate head for drafts on the host (ZINC_MTP_LOWRANK=r): the head's rows A
//! (vocabulary x hidden) approximated as U Vt, Vt the top r right singular vectors (subspace
//! iteration on A, no training), U = A Vt' as int8 rows. A draft scores u_i . (Vt h) for
//! every row, keeps the top k of each shard and scores only those rows of A exactly: the
//! argmax is A's whenever A's argmax row is among the candidates.
const std = @import("std");
const Mat = @import("mat.zig").Mat;
const mat = @import("mat.zig");
const Pool = @import("pool.zig").Pool;

pub const max_k = 64; // candidates a shard
pub const max_shards = 64;

pub const LowRank = struct {
    r: usize,
    rows: usize,
    cols: usize,
    vt: []f32, // [r][cols]
    u: []i8, // [rows][r]
    us: []f32, // [rows] scales
    sv: []f32, // [r] singular values, descending

    pub fn deinit(self: *LowRank, gpa: std.mem.Allocator) void {
        gpa.free(self.vt);
        gpa.free(self.u);
        gpa.free(self.us);
        gpa.free(self.sv);
    }

    /// Rank r of `a` by `iters` rounds of subspace iteration (r + 16 vectors).
    pub fn build(gpa: std.mem.Allocator, pool: ?*Pool, a: Mat, r: usize, iters: usize, seed: u64) !LowRank {
        const H = a.cols;
        const p = @min(r + 16, H);
        if (r == 0 or r > p or r % 16 != 0) return error.InvalidRank;
        const q = try gpa.alloc(f32, p * H);
        defer gpa.free(q);
        var prng = std.Random.DefaultPrng.init(seed);
        for (q) |*v| v.* = prng.random().floatNorm(f32);
        orth(q, p, H);
        const y = try gpa.alloc(f32, a.rows * p);
        defer gpa.free(y);
        for (0..iters) |_| {
            try project(gpa, pool, a, q, p, y);
            try back(gpa, pool, a, y, p, q);
            orth(q, p, H);
        }
        try project(gpa, pool, a, q, p, y);
        // Rayleigh-Ritz: T = Y'Y = Q A'A Q', its eigenvectors W rotate Q and Y
        const t = try gpa.alloc(f64, p * p);
        defer gpa.free(t);
        @memset(t, 0);
        for (0..a.rows) |i| {
            const yi = y[i * p ..][0..p];
            for (0..p) |j| for (j..p) |l| {
                t[j * p + l] += @as(f64, yi[j]) * yi[l];
            };
        }
        for (0..p) |j| for (0..j) |l| {
            t[j * p + l] = t[l * p + j];
        };
        const w = try gpa.alloc(f64, p * p);
        defer gpa.free(w);
        const ev = try gpa.alloc(f64, p);
        defer gpa.free(ev);
        jacobi(t, p, w, ev);
        const order = try gpa.alloc(usize, p);
        defer gpa.free(order);
        for (order, 0..) |*o, i| o.* = i;
        std.mem.sort(usize, order, ev, struct {
            fn gt(e: []f64, x: usize, z: usize) bool {
                return e[x] > e[z];
            }
        }.gt);
        var lr: LowRank = .{ .r = r, .rows = a.rows, .cols = H, .vt = try gpa.alloc(f32, r * H), .u = &.{}, .us = &.{}, .sv = &.{} };
        errdefer gpa.free(lr.vt);
        lr.sv = try gpa.alloc(f32, r);
        errdefer gpa.free(lr.sv);
        lr.u = try gpa.alloc(i8, a.rows * r);
        errdefer gpa.free(lr.u);
        lr.us = try gpa.alloc(f32, a.rows);
        @memset(lr.vt, 0);
        for (0..r) |k| {
            const c = order[k];
            lr.sv[k] = @floatCast(@sqrt(@max(ev[c], 0)));
            const row = lr.vt[k * H ..][0..H];
            for (0..p) |j| {
                const f: f32 = @floatCast(w[j * p + c]);
                axpyF(f, q[j * H ..][0..H], row);
            }
        }
        var ur: [512]f32 = undefined;
        if (r > ur.len) return error.InvalidRank;
        const wr = try gpa.alloc(f32, r * p); // [k][j]: W's column order[k]
        defer gpa.free(wr);
        for (0..r) |k| for (0..p) |j| {
            wr[k * p + j] = @floatCast(w[j * p + order[k]]);
        };
        for (0..a.rows) |i| {
            const yi = y[i * p ..][0..p];
            var amax: f32 = 0;
            for (0..r) |k| {
                ur[k] = dotF(yi, wr[k * p ..][0..p]);
                amax = @max(amax, @abs(ur[k]));
            }
            const sc = if (amax == 0) 1 else amax / 127;
            lr.us[i] = sc;
            for (lr.u[i * r ..][0..r], ur[0..r]) |*o, v| o.* = @intFromFloat(@round(v / sc));
        }
        return lr;
    }

    /// Low-rank scores of rows lo..hi for z = Vt h (r a multiple of 16).
    pub fn scores(self: *const LowRank, z: []const f32, lo: usize, hi: usize, out: []f32) void {
        const r = self.r;
        const V = @Vector(16, f32);
        for (lo..hi) |i| {
            var acc: V = @splat(0);
            var j: usize = 0;
            while (j < r) : (j += 16) {
                const c: @Vector(16, i8) = self.u[i * r + j ..][0..16].*;
                acc += @as(V, @floatFromInt(c)) * @as(V, z[j..][0..16].*);
            }
            out[i - lo] = @reduce(.Add, acc) * self.us[i];
        }
    }

    /// A's argmax over the candidates: the top k low-rank scores of each of `shards`
    /// shards (pool tasks), scored exactly. `lg` ([rows]) gets the candidates' logits,
    /// -inf elsewhere.
    pub fn argmax(self: *const LowRank, pool: ?*Pool, a: Mat, h: []const f32, k: usize, shards: usize, lg: []f32) u32 {
        std.debug.assert(k <= max_k and lg.len == self.rows and h.len == self.cols);
        var z: [512]f32 = undefined;
        for (0..self.r) |j| z[j] = dotF(self.vt[j * self.cols ..][0..self.cols], h);
        const ns = @min(shards, max_shards);
        var ids: [max_k * max_shards]u32 = undefined;
        var cnt: [max_shards]usize = undefined;
        const Job = struct {
            lr: *const LowRank,
            z: []const f32,
            lg: []f32,
            ns: usize,
            k: usize,
            ids: []u32,
            cnt: []usize,
            fn work(c: *anyopaque, s: usize) void {
                const j: *@This() = @ptrCast(@alignCast(c));
                const lo = j.lr.rows * s / j.ns;
                const hi = j.lr.rows * (s + 1) / j.ns;
                j.lr.scores(j.z, lo, hi, j.lg[lo..hi]);
                j.cnt[s] = topK(j.lg[lo..hi], lo, @min(j.k, hi - lo), j.ids[s * max_k ..][0..max_k]);
            }
        };
        var job: Job = .{ .lr = self, .z = z[0..self.r], .lg = lg, .ns = ns, .k = k, .ids = &ids, .cnt = &cnt };
        if (pool) |pl| pl.run(ns, &job, Job.work) else for (0..ns) |s| Job.work(&job, s);
        var n: usize = 0;
        for (0..ns) |s| {
            std.mem.copyForwards(u32, ids[n..][0..cnt[s]], ids[s * max_k ..][0..cnt[s]]);
            n += cnt[s];
        }
        var ex: [max_k * max_shards]f32 = undefined;
        mat.matvecGather(a, h, ids[0..n], ex[0..n]);
        @memset(lg, -std.math.inf(f32));
        var best: u32 = ids[0];
        for (ids[0..n], ex[0..n]) |id, v| {
            lg[id] = v;
            if (v > lg[best] or (v == lg[best] and id < best)) best = id;
        }
        return best;
    }
};

fn dotF(a: []const f32, b: []const f32) f32 {
    const V = @Vector(16, f32);
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + 16 <= a.len) : (i += 16) acc += @as(V, a[i..][0..16].*) * @as(V, b[i..][0..16].*);
    var s = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) s += a[i] * b[i];
    return s;
}

/// y += f x
fn axpyF(f: f32, x: []const f32, y: []f32) void {
    const V = @Vector(16, f32);
    const fv: V = @splat(f);
    var i: usize = 0;
    while (i + 16 <= x.len) : (i += 16) y[i..][0..16].* = @as(V, y[i..][0..16].*) + fv * @as(V, x[i..][0..16].*);
    while (i < x.len) : (i += 1) y[i] += f * x[i];
}

/// The k largest of xs (ids offset by lo) into out; how many.
fn topK(xs: []const f32, lo: usize, k: usize, out: []u32) usize {
    var vals: [max_k]f32 = undefined;
    var n: usize = 0;
    for (xs, 0..) |v, i| {
        if (n == k and v <= vals[n - 1]) continue;
        var j = if (n < k) n else k - 1;
        if (n < k) n += 1;
        while (j > 0 and vals[j - 1] < v) : (j -= 1) {
            vals[j] = vals[j - 1];
            out[j] = out[j - 1];
        }
        vals[j] = v;
        out[j] = @intCast(lo + i);
    }
    return n;
}

/// Orthonormal rows (modified Gram-Schmidt) of q [p][H].
fn orth(q: []f32, p: usize, H: usize) void {
    for (0..p) |i| {
        const qi = q[i * H ..][0..H];
        for (0..i) |j| {
            const qj = q[j * H ..][0..H];
            const d = dotF(qi, qj);
            for (qi, qj) |*x, y| x.* -= d * y;
        }
        const nrm = @sqrt(dotF(qi, qi));
        for (qi) |*x| x.* = if (nrm > 0) x.* / nrm else 0;
    }
}

const chunks = 64;

/// y [rows][p] = A q' (each row's dots with q's p rows).
fn project(gpa: std.mem.Allocator, pool: ?*Pool, a: Mat, q: []const f32, p: usize, y: []f32) !void {
    _ = gpa;
    const Job = struct {
        a: Mat,
        q: []const f32,
        p: usize,
        y: []f32,
        fn work(c: *anyopaque, t: usize) void {
            const j: *@This() = @ptrCast(@alignCast(c));
            var row: [8192]f32 = undefined;
            const H = j.a.cols;
            for (j.a.rows * t / chunks..j.a.rows * (t + 1) / chunks) |i| {
                j.a.row(i, row[0..H]);
                for (0..j.p) |l| j.y[i * j.p + l] = dotF(row[0..H], j.q[l * H ..][0..H]);
            }
        }
    };
    if (a.cols > 8192) return error.TooWide;
    var job: Job = .{ .a = a, .q = q, .p = p, .y = y };
    if (pool) |pl| pl.run(chunks, &job, Job.work) else for (0..chunks) |t| Job.work(&job, t);
}

/// q [p][H] = (A' y)' (each chunk's sum in its own buffer, then added).
fn back(gpa: std.mem.Allocator, pool: ?*Pool, a: Mat, y: []const f32, p: usize, q: []f32) !void {
    const H = a.cols;
    const part = try gpa.alloc(f32, chunks * p * H);
    defer gpa.free(part);
    @memset(part, 0);
    const Job = struct {
        a: Mat,
        y: []const f32,
        p: usize,
        part: []f32,
        fn work(c: *anyopaque, t: usize) void {
            const j: *@This() = @ptrCast(@alignCast(c));
            var row: [8192]f32 = undefined;
            const W = j.a.cols;
            const z = j.part[t * j.p * W ..][0 .. j.p * W];
            for (j.a.rows * t / chunks..j.a.rows * (t + 1) / chunks) |i| {
                j.a.row(i, row[0..W]);
                for (0..j.p) |l| {
                    const f = j.y[i * j.p + l];
                    axpyF(f, row[0..W], z[l * W ..][0..W]);
                }
            }
        }
    };
    var job: Job = .{ .a = a, .y = y, .p = p, .part = part };
    if (pool) |pl| pl.run(chunks, &job, Job.work) else for (0..chunks) |t| Job.work(&job, t);
    @memset(q, 0);
    for (0..chunks) |t| for (q, part[t * p * H ..][0 .. p * H]) |*o, x| {
        o.* += x;
    };
}

/// Eigenvalues ev and eigenvectors (columns of w) of the symmetric t [p][p] (cyclic Jacobi;
/// t is overwritten).
fn jacobi(t: []f64, p: usize, w: []f64, ev: []f64) void {
    @memset(w, 0);
    for (0..p) |i| w[i * p + i] = 1;
    for (0..60) |_| {
        var off: f64 = 0;
        for (0..p) |i| for (i + 1..p) |j| {
            off += t[i * p + j] * t[i * p + j];
        };
        if (off < 1e-22) break;
        for (0..p) |i| for (i + 1..p) |j| {
            const aij = t[i * p + j];
            if (@abs(aij) < 1e-300) continue;
            const th = (t[j * p + j] - t[i * p + i]) / (2 * aij);
            const tn = std.math.sign(th) / (@abs(th) + @sqrt(th * th + 1));
            const tt = if (th == 0) 1 else tn;
            const cs = 1 / @sqrt(tt * tt + 1);
            const sn = tt * cs;
            for (0..p) |k| { // columns i, j
                const x = t[k * p + i];
                const z = t[k * p + j];
                t[k * p + i] = cs * x - sn * z;
                t[k * p + j] = sn * x + cs * z;
            }
            for (0..p) |k| { // rows i, j
                const x = t[i * p + k];
                const z = t[j * p + k];
                t[i * p + k] = cs * x - sn * z;
                t[j * p + k] = sn * x + cs * z;
            }
            for (0..p) |k| {
                const x = w[k * p + i];
                const z = w[k * p + j];
                w[k * p + i] = cs * x - sn * z;
                w[k * p + j] = sn * x + cs * z;
            }
        };
    }
    for (0..p) |i| ev[i] = t[i * p + i];
}

const testing = std.testing;

test "jacobi: A w = lambda w for a random symmetric matrix" {
    const p = 9;
    var prng = std.Random.DefaultPrng.init(4);
    var a: [p * p]f64 = undefined;
    for (0..p) |i| for (i..p) |j| {
        a[i * p + j] = prng.random().floatNorm(f64);
        a[j * p + i] = a[i * p + j];
    };
    var t = a;
    var w: [p * p]f64 = undefined;
    var ev: [p]f64 = undefined;
    jacobi(&t, p, &w, &ev);
    for (0..p) |k| for (0..p) |i| {
        var s: f64 = 0;
        for (0..p) |j| s += a[i * p + j] * w[j * p + k];
        try testing.expectApproxEqAbs(ev[k] * w[i * p + k], s, 1e-9);
    };
}

/// rows x cols of rank `rank` (decaying) plus noise of size eps, as f32.
fn planted(gpa: std.mem.Allocator, rows: usize, cols: usize, rank: usize, eps: f32) ![]f32 {
    var prng = std.Random.DefaultPrng.init(11);
    const rnd = prng.random();
    const l = try gpa.alloc(f32, rows * rank);
    defer gpa.free(l);
    const rt = try gpa.alloc(f32, rank * cols);
    defer gpa.free(rt);
    for (l) |*v| v.* = rnd.floatNorm(f32);
    for (rt, 0..) |*v, i| v.* = rnd.floatNorm(f32) / @as(f32, @floatFromInt(1 + i / cols));
    const m = try gpa.alloc(f32, rows * cols);
    for (0..rows) |i| for (0..cols) |c| {
        var s: f32 = 0;
        for (0..rank) |k| s += l[i * rank + k] * rt[k * cols + c];
        m[i * cols + c] = s + eps * rnd.floatNorm(f32);
    };
    return m;
}

test "low-rank candidates: the exact argmax whenever it is a candidate, and nearly always" {
    const gpa = testing.allocator;
    const rows = 3000;
    const cols = 256;
    const w = try planted(gpa, rows, cols, 24, 0.05);
    defer gpa.free(w);
    const a: Mat = .{ .enc = .f32, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(w) };
    var lr = try LowRank.build(gpa, null, a, 32, 2, 7);
    defer lr.deinit(gpa);
    for (1..lr.r) |k| try testing.expect(lr.sv[k] <= lr.sv[k - 1] * 1.0001);
    var prng = std.Random.DefaultPrng.init(5);
    var all: [rows]u32 = undefined;
    for (&all, 0..) |*x, i| x.* = @intCast(i);
    var exact: [rows]f32 = undefined;
    var lg: [rows]f32 = undefined;
    var h: [cols]f32 = undefined;
    var agree: usize = 0;
    const trials = 200;
    for (0..trials) |_| {
        for (&h) |*v| v.* = prng.random().floatNorm(f32);
        mat.matvecGather(a, &h, &all, &exact);
        const want: u32 = @intCast(std.mem.indexOfMax(f32, &exact));
        const got = lr.argmax(null, a, &h, 8, 8, &lg);
        // a candidate's logit is exact; the pick is the best candidate
        try testing.expectEqual(exact[got], lg[got]);
        if (lg[want] == exact[want]) try testing.expectEqual(want, got);
        agree += @intFromBool(got == want);
    }
    try testing.expect(agree >= trials * 97 / 100);
    // too small a rank and one candidate: still exact on what it scored
    var small = try LowRank.build(gpa, null, a, 16, 2, 7);
    defer small.deinit(gpa);
    const got = small.argmax(null, a, &h, 1, 1, &lg);
    try testing.expectEqual(exact[got], lg[got]);
}
