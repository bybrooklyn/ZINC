//! Learned-indexer scores and top-k group selection: one token (decode) or a whole prefill
//! chunk at once. Both give the same scores bit for bit (each dot product sums d in order,
//! with no fused multiply-add), so the same groups.
const std = @import("std");
const Pool = @import("pool.zig").Pool;
const dot = @import("math.zig").dot;

/// Indexer score of every past group: sum over heads of relu(q_h . key) / sqrt(D). Long
/// contexts have thousands of groups a token, so ranges of them go to the pool (the same
/// arithmetic per group, so the same scores).
pub fn scoreGroups(pool: ?*Pool, iq: []const f32, keys: []const f32, ih: usize, D: usize, scores: []f32) void {
    const Job = struct {
        iq: []const f32,
        keys: []const f32,
        ih: usize,
        D: usize,
        scores: []f32,
        const per = 512;
        fn work(p: *anyopaque, t: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const inv_sqrt_d = 1.0 / @sqrt(@as(f32, @floatFromInt(j.D)));
            const g1 = @min(j.scores.len, (t + 1) * per);
            for (t * per..g1) |g| {
                const key = j.keys[g * j.D ..][0..j.D];
                var sum: f32 = 0.0;
                for (0..j.ih) |h| sum += @max(dot(j.iq[h * j.D ..][0..j.D], key), 0.0);
                j.scores[g] = sum * inv_sqrt_d;
            }
        }
    };
    var job: Job = .{ .iq = iq, .keys = keys, .ih = ih, .D = D, .scores = scores };
    const tasks = (scores.len + Job.per - 1) / Job.per;
    if (pool != null and tasks > 1) pool.?.run(tasks, &job, Job.work) else for (0..tasks) |t| Job.work(&job, t);
}

/// Tokens per block: one SIMD lane each.
pub const L = 16;
const V = @Vector(L, f32);
const max_qd = 1024; // ih * D a block's transposed queries hold

/// The chunk's selections. Token t (at position p0 + t, iq row t with `stride` floats, the
/// ih queries first) sees the n_g = (p0+t+1)/gsz groups closed by then; it gets groups
/// 0..n_g at or under the budget kb, else its top kb (ties to the lower index, ascending),
/// in sel[t*kb..][0..min(n_g, kb)]. Blocks of L tokens go to the pool; each streams over
/// key tiles into a heap per token, so no tokens x groups score matrix exists.
pub fn selectChunk(pool: ?*Pool, alloc: std.mem.Allocator, iq: []const f32, stride: usize, keys: []const f32, ih: usize, D: usize, p0: usize, n: usize, gsz: usize, kb: usize, sel: []u32) !void {
    std.debug.assert(ih * D <= max_qd and keys.len >= (p0 + n) / gsz * D);
    const hs = try alloc.alloc(f32, n * kb); // heap scores, beside the indices in sel
    defer alloc.free(hs);
    const Job = struct {
        iq: []const f32,
        stride: usize,
        keys: []const f32,
        ih: usize,
        D: usize,
        p0: usize,
        n: usize,
        gsz: usize,
        kb: usize,
        sel: []u32,
        hs: []f32,
        fn work(p: *anyopaque, b: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            selectBlock(j, b * L, @min(L, j.n - b * L));
        }
    };
    var job: Job = .{ .iq = iq, .stride = stride, .keys = keys, .ih = ih, .D = D, .p0 = p0, .n = n, .gsz = gsz, .kb = kb, .sel = sel, .hs = hs };
    const blocks = (n + L - 1) / L;
    if (pool) |pl| pl.run(blocks, &job, Job.work) else for (0..blocks) |b| Job.work(&job, b);
}

fn selectBlock(j: anytype, t0: usize, tn: usize) void {
    const kb = j.kb;
    const D = j.D;
    var ng: [L]usize = undefined;
    var cnt: [L]usize = @splat(0);
    for (0..tn) |i| {
        ng[i] = (j.p0 + t0 + i + 1) / j.gsz;
        if (ng[i] <= kb) for (j.sel[(t0 + i) * kb ..][0..ng[i]], 0..) |*s, g| {
            s.* = @intCast(g);
        };
    }
    const gmax = ng[tn - 1]; // the last token sees the most
    if (gmax <= kb) return;

    var qt: [max_qd]V = undefined; // [h*D + d] lane i = token t0+i
    for (0..j.ih * D) |k| {
        var v: [L]f32 = @splat(0);
        for (0..tn) |i| v[i] = j.iq[(t0 + i) * j.stride + k];
        qt[k] = v;
    }
    const tile = 64;
    var buf: [tile][L]f32 = undefined;
    var g: usize = 0;
    while (g < gmax) : (g += tile) {
        const gt = @min(tile, gmax - g);
        var k: usize = 0;
        while (k + 8 <= gt) : (k += 8) scoreBlock(8, qt[0 .. j.ih * D], j.keys, g + k, j.ih, D, buf[k..][0..8]);
        while (k < gt) : (k += 1) scoreBlock(1, qt[0 .. j.ih * D], j.keys, g + k, j.ih, D, buf[k..][0..1]);
        for (0..tn) |i| {
            if (ng[i] <= kb or ng[i] <= g) continue;
            const hs = j.hs[(t0 + i) * kb ..][0..kb];
            const hi = j.sel[(t0 + i) * kb ..][0..kb];
            for (0..@min(gt, ng[i] - g)) |gi| push(hs, hi, &cnt[i], buf[gi][i], @intCast(g + gi));
        }
    }
    for (0..tn) |i| if (ng[i] > kb) std.mem.sort(u32, j.sel[(t0 + i) * kb ..][0..kb], {}, std.sort.asc(u32));
}

/// Scores of groups g..g+nb for every lane, summed exactly as scoreGroups sums them.
inline fn scoreBlock(comptime nb: usize, qt: []const V, keys: []const f32, g: usize, ih: usize, D: usize, out: *[nb][L]f32) void {
    const zero: V = @splat(0);
    var sum: [nb]V = @splat(zero);
    for (0..ih) |h| {
        var acc: [nb]V = @splat(zero);
        const qh = qt[h * D ..][0..D];
        for (qh, 0..) |qv, d| {
            inline for (0..nb) |k| acc[k] += qv * @as(V, @splat(keys[(g + k) * D + d]));
        }
        inline for (0..nb) |k| sum[k] += @max(acc[k], zero);
    }
    const inv: V = @splat(1.0 / @sqrt(@as(f32, @floatFromInt(D))));
    inline for (0..nb) |k| out[k] = sum[k] * inv;
}

/// Group a (score sa) ranks below group b.
fn worse(sa: f32, a: u32, sb: f32, b: u32) bool {
    return sa < sb or (sa == sb and a > b);
}

/// math.selectTopK fed one group at a time: the same heap steps on the same scores.
fn push(hs: []f32, hi: []u32, cnt: *usize, s: f32, g: u32) void {
    const k = hs.len;
    if (cnt.* < k) {
        hs[cnt.*] = s;
        hi[cnt.*] = g;
        cnt.* += 1;
        if (cnt.* == k) {
            var i = k / 2;
            while (i > 0) {
                i -= 1;
                siftDown(hs, hi, i);
            }
        }
    } else if (worse(hs[0], hi[0], s, g)) {
        hs[0] = s;
        hi[0] = g;
        siftDown(hs, hi, 0);
    }
}

fn siftDown(hs: []f32, hi: []u32, start: usize) void {
    var i = start;
    while (true) {
        var m = i;
        const l = 2 * i + 1;
        const r = l + 1;
        if (l < hs.len and worse(hs[l], hi[l], hs[m], hi[m])) m = l;
        if (r < hs.len and worse(hs[r], hi[r], hs[m], hi[m])) m = r;
        if (m == i) return;
        std.mem.swap(f32, &hs[i], &hs[m]);
        std.mem.swap(u32, &hi[i], &hi[m]);
        i = m;
    }
}

/// The per-token path (attn.core) for each token of a chunk.
fn selectEach(pool: ?*Pool, alloc: std.mem.Allocator, iq: []const f32, stride: usize, keys: []const f32, ih: usize, D: usize, p0: usize, n: usize, gsz: usize, kb: usize, sel: []u32) !void {
    const scores = try alloc.alloc(f32, (p0 + n) / gsz);
    defer alloc.free(scores);
    for (0..n) |t| {
        const ng = (p0 + t + 1) / gsz;
        const s = sel[t * kb ..][0..@min(ng, kb)];
        if (ng <= kb) {
            for (s, 0..) |*v, g| v.* = @intCast(g);
        } else {
            scoreGroups(pool, iq[t * stride ..][0 .. ih * D], keys, ih, D, scores[0..ng]);
            @import("math.zig").selectTopK(scores[0..ng], s);
        }
    }
}

test "a chunk selects the same groups as token by token" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    const pool = try Pool.create(a, std.testing.io, 4);
    defer pool.destroy();
    const Case = struct { ih: usize, D: usize, kb: usize, groups: usize, n: usize, off: usize };
    const cases = [_]Case{
        .{ .ih = 4, .D = 128, .kb = 512, .groups = 600, .n = 512, .off = 0 }, // crosses the budget
        .{ .ih = 4, .D = 128, .kb = 512, .groups = 600, .n = 64, .off = 2 },
        .{ .ih = 4, .D = 128, .kb = 512, .groups = 1500, .n = 512, .off = 3 },
        .{ .ih = 4, .D = 128, .kb = 512, .groups = 1500, .n = 7, .off = 1 },
        .{ .ih = 4, .D = 128, .kb = 512, .groups = 1500, .n = 1, .off = 0 },
        .{ .ih = 4, .D = 128, .kb = 512, .groups = 1500, .n = 64, .off = 0 },
        .{ .ih = 3, .D = 16, .kb = 2, .groups = 40, .n = 37, .off = 1 }, // the tiny model's shape
    };
    for (cases) |cs| {
        const gsz = 4;
        const p0 = cs.groups * gsz + cs.off - cs.n; // groups close inside the chunk
        const stride = (cs.ih + 1) * cs.D;
        const iq = try a.alloc(f32, cs.n * stride);
        defer a.free(iq);
        const keys = try a.alloc(f32, cs.groups * cs.D);
        defer a.free(keys);
        for (iq) |*v| v.* = r.floatNorm(f32);
        for (keys) |*v| v.* = r.floatNorm(f32);
        // ties: a quarter of the keys repeat an earlier one, and some are coarse
        for (1..cs.groups) |g| switch (r.uintLessThan(u8, 8)) {
            0, 1 => @memcpy(keys[g * cs.D ..][0..cs.D], keys[r.uintLessThan(usize, g) * cs.D ..][0..cs.D]),
            2 => for (keys[g * cs.D ..][0..cs.D]) |*v| {
                v.* = @round(v.*);
            },
            else => {},
        };
        const want = try a.alloc(u32, cs.n * cs.kb);
        defer a.free(want);
        const got = try a.alloc(u32, cs.n * cs.kb);
        defer a.free(got);
        try selectEach(pool, a, iq, stride, keys, cs.ih, cs.D, p0, cs.n, gsz, cs.kb, want);
        for ([_]?*Pool{ null, pool }) |pl| {
            @memset(got, 0);
            try selectChunk(pl, a, iq, stride, keys, cs.ih, cs.D, p0, cs.n, gsz, cs.kb, got);
            for (0..cs.n) |t| {
                const m = @min((p0 + t + 1) / gsz, cs.kb);
                try std.testing.expectEqualSlices(u32, want[t * cs.kb ..][0..m], got[t * cs.kb ..][0..m]);
            }
        }
    }
}

test "indexer scores are the same with and without the pool" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(21);
    const r = prng.random();
    const ih = 4;
    const D = 128;
    const n = 2000;
    const iq = try a.alloc(f32, ih * D);
    defer a.free(iq);
    const keys = try a.alloc(f32, n * D);
    defer a.free(keys);
    for (iq) |*v| v.* = r.floatNorm(f32);
    for (keys) |*v| v.* = r.floatNorm(f32);
    const s1 = try a.alloc(f32, n);
    defer a.free(s1);
    const s2 = try a.alloc(f32, n);
    defer a.free(s2);
    scoreGroups(null, iq, keys, ih, D, s1);
    const pool = try Pool.create(a, std.testing.io, 4);
    defer pool.destroy();
    scoreGroups(pool, iq, keys, ih, D, s2);
    try std.testing.expectEqualSlices(f32, s1, s2);
}
