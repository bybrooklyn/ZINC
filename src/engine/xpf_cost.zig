//! A streamed-expert layer's time for a chunk, given which experts the GPU takes (xpf.zig
//! autoEg): the copy stream needs copy(eg); the main line needs the trunk, then the GPU's
//! expert kernels beside the CPU's share. Layer = max(copy, trunk + max(gpu, cpu)).
//! Rates at 8 of 256 2048x512 experts (3070 Ti, 9700X at 8 threads; docs/33), scaled.
const std = @import("std");

pub const Cost = struct {
    copy_gbs: f64 = 26, // pinned RAM -> VRAM
    trunk_us: f64 = 6, // a GDN layer's serial GPU work a token (round 3: ~3.8)
    gpu_us: f64 = 1.95, // the streamed expert kernels a token, every slot (4.0 ms at 2048)
    slot_us: f64 = 2.1, // the CPU's kernels a slot when compute-bound (17 us a token at 2048)
    read_us: f64 = 40, // the CPU reading an expert's weights (fits the sweep: 1/2, 3/8, 1/4 at 256-1024)
    trip_us: f64 = 0.5, // x down and y up a token when the CPU has a share
    trust: f64 = 0.5, // of a profile (else of the chunk before), the rest uniform: chunks drift
    run_us: f64 = 7, // a run of adjacent experts' four copies (6.7 -> 7.0 ms a layer, 256 tokens)

    /// ZINC_XPF_COST=copy_gbs,trunk_us,gpu_us,slot_us,read_us,trip_us,trust,run_us (empty
    /// keeps one).
    pub fn fromEnv() Cost {
        var c: Cost = .{};
        const v = std.c.getenv("ZINC_XPF_COST") orelse return c;
        var it = std.mem.splitScalar(u8, std.mem.span(v), ',');
        inline for (.{ "copy_gbs", "trunk_us", "gpu_us", "slot_us", "read_us", "trip_us", "trust", "run_us" }) |f| {
            if (it.next()) |s| @field(c, f) = std.fmt.parseFloat(f64, s) catch @field(c, f);
        }
        return c;
    }
};

/// A layer's shape: experts, top-k, and the scale of a slot (k*H*I) and an expert's bytes
/// against the reference (8 x 2048 x 512, 1.36 MB).
pub const Shape = struct {
    E: usize,
    k: usize,
    expert_bytes: usize,
    work: f64 = 1, // H * I / (2048 * 512)

    pub fn of(E: usize, k: usize, H: usize, I: usize, expert_bytes: usize) Shape {
        return .{ .E = E, .k = k, .expert_bytes = expert_bytes, .work = @as(f64, @floatFromInt(H * I)) / (2048 * 512) };
    }
};

/// ms for a layer of n tokens: share m[p] of the choices goes to the expert in place p, the
/// first eg on the GPU, copied in `runs` runs.
pub fn layerMs(c: Cost, s: Shape, m: []const f32, n: usize, eg: usize, runs: usize) f64 {
    const nf: f64 = @floatFromInt(n);
    const slots = nf * @as(f64, @floatFromInt(s.k));
    const xb: f64 = @floatFromInt(s.expert_bytes);
    const copy = xb * @as(f64, @floatFromInt(eg)) / (c.copy_gbs * 1e6) + c.run_us * @as(f64, @floatFromInt(runs)) / 1e3;
    const read = c.read_us * xb / 1359872;
    var hot: f64 = 0;
    var cpu: f64 = 0;
    for (m, 0..) |p, i| {
        const sl = slots * p;
        if (i < eg) {
            hot += p;
        } else {
            // an expert touched by few slots is bound by reading its weights
            cpu += @max(sl * c.slot_us * s.work, read * (1 - @exp(-sl)));
        }
    }
    if (eg < s.E) cpu += c.trip_us * nf * s.work;
    const gpu = c.gpu_us * nf * s.work * hot;
    return @max(copy, (c.trunk_us * nf + @max(gpu, cpu)) / 1e3);
}

/// Copy runs when the first eg of `rank` stream in ascending id, pieces of pe.
pub fn runsOf(rank: []const u16, eg: usize, pe: usize) usize {
    var on: [1024]bool = undefined;
    @memset(on[0..rank.len], false);
    for (rank[0..eg]) |e| on[e] = true;
    var runs: usize = 0;
    var p: usize = 0;
    for (on[0..rank.len], 0..) |o, e| if (o) {
        if (p % pe == 0 or !on[e - 1]) runs += 1;
        p += 1;
    };
    return runs;
}

/// Which experts the CPU takes: the coldest by rank (hot), the highest ids (id), or the
/// faster of the two a layer (auto). ZINC_XPF_ORDER.
pub const Order = enum { auto, hot, id };
pub const Choice = struct { ms: f64, hot: bool };

/// A layer with expected shares sc (by id) and rank: its ms in the faster allowed order.
pub fn layerBest(c: Cost, s: Shape, sc: []const f32, rank: []const u16, n: usize, eg: usize, pe: usize, o: Order) Choice {
    const ti = if (o == .hot) std.math.inf(f64) else layerMs(c, s, sc, n, eg, (eg + pe - 1) / pe);
    if (o == .id) return .{ .ms = ti, .hot = false };
    var m: [1024]f32 = undefined;
    for (m[0..s.E], rank) |*v, e| v.* = sc[e];
    const th = layerMs(c, s, m[0..s.E], n, eg, runsOf(rank, eg, pe));
    return if (th < ti) .{ .ms = th, .hot = true } else .{ .ms = ti, .hot = false };
}

/// The layers' summed ms at eg (sc and rank [layer][E]).
pub fn total(c: Cost, s: Shape, sc: []const f32, rank: []const u16, n: usize, eg: usize, pe: usize, o: Order) f64 {
    var t: f64 = 0;
    var l: usize = 0;
    while (l < sc.len) : (l += s.E) t += layerBest(c, s, sc[l..][0..s.E], rank[l..][0..s.E], n, eg, pe, o).ms;
    return t;
}

/// The GPU's experts for n tokens: whole pieces of pe, at least one, the least summed time;
/// ties keep more on the GPU.
pub fn pick(c: Cost, s: Shape, sc: []const f32, rank: []const u16, n: usize, pe: usize, o: Order) usize {
    var best: f64 = std.math.inf(f64);
    var at: usize = s.E;
    var eg: usize = s.E;
    while (true) {
        const t = total(c, s, sc, rank, n, eg, pe, o);
        if (t < best * (1 - 1e-9)) {
            best = t;
            at = eg;
        }
        if (eg <= pe) break;
        eg -= pe;
    }
    return at;
}

test "uniform routing at the real shape: half at 256, 3/8 at 512, 1/4 at 1024, none from 2048" {
    const s = Shape.of(256, 8, 2048, 512, 1359872);
    var m: [256]f32 = @splat(1.0 / 256.0);
    var id: [256]u16 = undefined;
    for (&id, 0..) |*v, e| v.* = @intCast(e);
    for ([_]usize{ 256, 512, 1024, 1536, 2048, 4096 }, [_]usize{ 128, 160, 192, 224, 256, 256 }) |n, eg| {
        try std.testing.expectEqual(eg, pick(.{}, s, &m, &id, n, 32, .auto));
    }
    // a skewed layer (Zipf 1, the hot experts at random ids): the cold tail is cheap, so
    // hottest first wins where the CPU has a share, despite its copy runs
    var r = std.Random.DefaultPrng.init(1);
    var rank = id;
    r.random().shuffle(u16, &rank);
    var sum: f32 = 0;
    for (rank, 1..) |e, k| {
        m[e] = 1 / @as(f32, @floatFromInt(k));
        sum += m[e];
    }
    for (&m) |*p| p.* /= sum;
    try std.testing.expect(layerBest(.{}, s, &m, &rank, 1024, 192, 32, .auto).hot);
    try std.testing.expectEqual(@as(usize, 8), runsOf(&id, 256, 32));
    try std.testing.expect(runsOf(&rank, 192, 32) > 8);
}

/// Shares in `rank` order from counts, `trust` of them and the rest uniform (all uniform
/// where a layer has none).
pub fn shares(cnt: []const u32, rank: []const u16, trust: f64, out: []f32) void {
    var all: f64 = 0;
    for (cnt) |v| all += @floatFromInt(v);
    const u = 1 / @as(f64, @floatFromInt(out.len));
    for (out, rank) |*o, e| o.* = if (all == 0) @floatCast(u) else @floatCast(trust * @as(f64, @floatFromInt(cnt[e])) / all + (1 - trust) * u);
}
