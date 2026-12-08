//! The vision tower's full attention on the CPU, tiled: each task is one head and a block of
//! queries, walking the keys a tile at a time with a running softmax (memory O(N), and the
//! key tile stays in cache for the whole query block).
const std = @import("std");
const Pool = @import("pool.zig").Pool;

const V = @Vector(8, f32);
const qb = 32; // queries per task
const kb = 64; // keys per tile
pub const max_hd = 256;

/// qkv: [N][3][heads][hd], rope applied; out: [N][heads * hd].
pub fn run(a: std.mem.Allocator, pool: ?*Pool, qkv: []const f32, N: usize, H: usize, heads: usize, out: []f32) !void {
    const hd = H / heads;
    std.debug.assert(hd <= max_hd);
    const hdp = std.mem.alignForward(usize, hd, 8);
    const np = std.mem.alignForward(usize, N, kb);
    // [3][heads][np][hdp], q pre-scaled, padding zero
    const pack = try a.alloc(f32, 3 * heads * np * hdp);
    defer a.free(pack);
    @memset(pack, 0);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    for (0..N) |i| for (0..3) |s| for (0..heads) |hh| {
        const src = qkv[i * 3 * H + s * H + hh * hd ..][0..hd];
        const dst = pack[((s * heads + hh) * np + i) * hdp ..][0..hd];
        if (s == 0) {
            for (dst, src) |*d, x| d.* = x * scale;
        } else @memcpy(dst, src);
    };
    var job: Job = .{ .pack = pack, .out = out, .N = N, .np = np, .H = H, .hd = hd, .hdp = hdp, .heads = heads };
    const tasks = heads * ((N + qb - 1) / qb);
    if (pool) |p| p.run(tasks, &job, Job.work) else for (0..tasks) |t| Job.work(&job, t);
}

const Job = struct {
    pack: []const f32,
    out: []f32,
    N: usize,
    np: usize,
    H: usize,
    hd: usize,
    hdp: usize,
    heads: usize,

    fn work(p: *anyopaque, task: usize) void {
        const j: *const Job = @ptrCast(@alignCast(p));
        const hh = task % j.heads;
        const q0 = (task / j.heads) * qb;
        const nq = @min(qb, j.N - q0);
        const nv = j.hdp / 8;
        const Q = j.pack[(hh * j.np + q0) * j.hdp ..];
        const K = j.pack[((j.heads + hh) * j.np) * j.hdp ..];
        const Vv = j.pack[((2 * j.heads + hh) * j.np) * j.hdp ..];
        var o: [qb][max_hd / 8]V = undefined;
        var m: [qb]f32 = @splat(-std.math.inf(f32));
        var l: [qb]f32 = @splat(0);
        for (o[0..nq]) |*r| @memset(r[0..nv], @splat(0));
        var s: [kb]f32 align(32) = undefined;
        var k0: usize = 0;
        while (k0 < j.N) : (k0 += kb) {
            const nk = @min(kb, j.N - k0);
            for (0..nq) |qi| {
                const q = Q[qi * j.hdp ..];
                var mx: f32 = -std.math.inf(f32);
                for (0..nk) |kj| {
                    const k = K[(k0 + kj) * j.hdp ..];
                    var acc: V = @splat(0);
                    for (0..nv) |c| acc += @as(V, q[c * 8 ..][0..8].*) * @as(V, k[c * 8 ..][0..8].*);
                    s[kj] = @reduce(.Add, acc);
                    mx = @max(mx, s[kj]);
                }
                const nm = @max(m[qi], mx);
                const corr = @exp(m[qi] - nm);
                m[qi] = nm;
                l[qi] *= corr;
                const cv: V = @splat(corr);
                for (o[qi][0..nv]) |*e| e.* *= cv;
                for (nk..kb) |kj| s[kj] = -std.math.inf(f32);
                var c: usize = 0;
                const mv: V = @splat(nm);
                while (c < kb) : (c += 8) {
                    const e = expV(@as(V, s[c..][0..8].*) - mv);
                    s[c..][0..8].* = e;
                    l[qi] += @reduce(.Add, e);
                }
                for (0..nk) |kj| {
                    const pv: V = @splat(s[kj]);
                    const vr = Vv[(k0 + kj) * j.hdp ..];
                    for (o[qi][0..nv], 0..) |*e, cc| e.* += pv * @as(V, vr[cc * 8 ..][0..8].*);
                }
            }
        }
        for (0..nq) |qi| {
            const inv = 1.0 / l[qi];
            const dst = j.out[(q0 + qi) * j.H + hh * j.hd ..][0..j.hd];
            const src: [*]const f32 = @ptrCast(&o[qi]);
            for (dst, 0..) |*d, k| d.* = src[k] * inv;
        }
    }
};

/// exp for x <= 0 (softmax weights): 2^n * p(r), |rel err| < 2e-7; -inf and below -87 -> 0.
fn expV(x: V) V {
    const lo: V = @splat(-87.0);
    const valid = x >= lo;
    const xc = @max(x, lo);
    const n = @round(xc * @as(V, @splat(1.44269504088896341)));
    const r = xc - n * @as(V, @splat(0.693145751953125)) - n * @as(V, @splat(1.428606765330187e-6));
    var p: V = @splat(1.9875691500e-4);
    p = p * r + @as(V, @splat(1.3981999507e-3));
    p = p * r + @as(V, @splat(8.3334519073e-3));
    p = p * r + @as(V, @splat(4.1665795894e-2));
    p = p * r + @as(V, @splat(1.6666665459e-1));
    p = p * r + @as(V, @splat(5.0000001201e-1));
    p = p * r * r + r + @as(V, @splat(1.0));
    const ni: @Vector(8, i32) = @intFromFloat(n);
    const bits: @Vector(8, i32) = (ni + @as(@Vector(8, i32), @splat(127))) << @splat(23);
    const res = p * @as(V, @bitCast(bits));
    return @select(f32, valid, res, @as(V, @splat(0)));
}

test "expV matches @exp" {
    var x: f32 = -90;
    while (x <= 0) : (x += 0.137) {
        const got = expV(@splat(x))[0];
        try std.testing.expectApproxEqRel(@exp(x), got, @as(f32, if (x < -87) 1 else 3e-7));
    }
    try std.testing.expectEqual(@as(f32, 0), expV(@splat(-std.math.inf(f32)))[0]);
}

test "tiled attention matches the naive one (sizes off the tiles)" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(3);
    const r = prng.random();
    for ([_][3]usize{ .{ 5, 8, 2 }, .{ 70, 24, 2 }, .{ 131, 36, 3 } }) |cs| {
        const N, const H, const heads = cs;
        const hd = H / heads;
        const qkv = try a.alloc(f32, N * 3 * H);
        defer a.free(qkv);
        for (qkv) |*e| e.* = r.floatNorm(f32);
        const got = try a.alloc(f32, N * H);
        defer a.free(got);
        try run(a, null, qkv, N, H, heads, got);
        const w = try a.alloc(f32, N);
        defer a.free(w);
        for (0..N) |i| for (0..heads) |hh| {
            const q = qkv[i * 3 * H + hh * hd ..][0..hd];
            var mx: f32 = -std.math.inf(f32);
            for (0..N) |t| {
                var d: f32 = 0;
                for (q, qkv[t * 3 * H + H + hh * hd ..][0..hd]) |x, y| d += x * y;
                w[t] = d / @sqrt(@as(f32, @floatFromInt(hd)));
                mx = @max(mx, w[t]);
            }
            var sum: f32 = 0;
            for (w) |*e| {
                e.* = @exp(e.* - mx);
                sum += e.*;
            }
            for (0..hd) |k| {
                var o: f32 = 0;
                for (0..N) |t| o += w[t] * qkv[t * 3 * H + 2 * H + hh * hd + k];
                try std.testing.expectApproxEqAbs(o / sum, got[i * H + hh * hd + k], 1e-4);
            }
        };
    }
}
