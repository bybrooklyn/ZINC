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
    read_us: f64 = 48, // the CPU reading an expert's weights (24 us a token at 512)
    trip_us: f64 = 0.5, // x down and y up a token when the CPU has a share
    trust: f64 = 0.5, // a profile's shares, blended with uniform: chunks are not the profile

    /// ZINC_XPF_COST=copy_gbs,trunk_us,gpu_us,slot_us,read_us,trip_us,trust (empty keeps one).
    pub fn fromEnv() Cost {
        var c: Cost = .{};
        const v = std.c.getenv("ZINC_XPF_COST") orelse return c;
        var it = std.mem.splitScalar(u8, std.mem.span(v), ',');
        inline for (.{ "copy_gbs", "trunk_us", "gpu_us", "slot_us", "read_us", "trip_us", "trust" }) |f| {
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

/// ms for a layer of n tokens with the experts ranked hottest first by share `m` (sums to
/// 1) and the first eg on the GPU.
pub fn layerMs(c: Cost, s: Shape, m: []const f32, n: usize, eg: usize) f64 {
    const nf: f64 = @floatFromInt(n);
    const slots = nf * @as(f64, @floatFromInt(s.k));
    const xb: f64 = @floatFromInt(s.expert_bytes);
    const copy = xb * @as(f64, @floatFromInt(eg)) / (c.copy_gbs * 1e6);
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

/// The GPU's experts for n tokens: whole pieces of pe, at least one, the least time summed
/// over the layers (ms[l] shares hottest first, E a layer); ties keep more on the GPU.
pub fn pick(c: Cost, s: Shape, ms: []const f32, n: usize, pe: usize) usize {
    var best: f64 = std.math.inf(f64);
    var at: usize = s.E;
    var eg: usize = s.E;
    while (true) {
        const t = sumMs(c, s, ms, n, eg);
        if (t < best * (1 - 1e-9)) {
            best = t;
            at = eg;
        }
        if (eg <= pe) break;
        eg -= pe;
    }
    return at;
}

/// The layers' summed ms at eg.
pub fn sumMs(c: Cost, s: Shape, ms: []const f32, n: usize, eg: usize) f64 {
    var t: f64 = 0;
    var l: usize = 0;
    while (l < ms.len) : (l += s.E) t += layerMs(c, s, ms[l..][0..s.E], n, eg);
    return t;
}

test "uniform routing at the real shape: half at 256, 3/8 at 512, 1/4 at 1024, none from 2048" {
    const s = Shape.of(256, 8, 2048, 512, 1359872);
    var m: [256]f32 = @splat(1.0 / 256.0);
    for ([_]usize{ 256, 512, 1024, 1536, 2048, 4096 }, [_]usize{ 128, 160, 192, 224, 256, 256 }) |n, eg| {
        try std.testing.expectEqual(eg, pick(.{}, s, &m, n, 32));
    }
    // a skewed layer (Zipf 1): the cold tail is cheap, so the CPU takes more of the experts
    var sum: f32 = 0;
    for (&m, 1..) |*p, r| {
        p.* = 1 / @as(f32, @floatFromInt(r));
        sum += p.*;
    }
    for (&m) |*p| p.* /= sum;
    try std.testing.expect(pick(.{}, s, &m, 2048, 32) < 256);
}

/// Shares in `rank` order from counts, `trust` of them and the rest uniform (all uniform
/// where a layer has none).
pub fn shares(cnt: []const u32, rank: []const u16, trust: f64, out: []f32) void {
    var all: f64 = 0;
    for (cnt) |v| all += @floatFromInt(v);
    const u = 1 / @as(f64, @floatFromInt(out.len));
    for (out, rank) |*o, e| o.* = if (all == 0) @floatCast(u) else @floatCast(trust * @as(f64, @floatFromInt(cnt[e])) / all + (1 - trust) * u);
}
