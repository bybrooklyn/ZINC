//! Synthetic route traces for `zn bench xcache --gen`: per layer, popularity by rank over a
//! random order (rank^-head exp(-rank / lam), lam drawn in [lam_lo, lam_hi]; Zipf in
//! [s_lo, s_hi] if lam_hi is 0), mixed with a topic's own order; topics
//! change every ~topic_len tokens (often back to a recent one); last token's experts get a
//! logit bonus (stick). k distinct experts are drawn by Gumbel top-k.
const std = @import("std");
const rt = @import("route_trace.zig");

pub const Gen = struct {
    layers: usize = 40,
    experts: usize = 256,
    k: usize = 8,
    tokens: usize = 8192,
    seed: u64 = 1,
    // with stick 3 these give 58% / 80% (docs/09: 53% / 81%), lru2 f2 at 102 slots 16%
    // (~15-20% measured on chat) and unlimited lru2 at 4 slots 12% (docs/21: 14-22%)
    lam_lo: f32 = 40,
    lam_hi: f32 = 80,
    head: f32 = 0.3,
    s_lo: f32 = 0.6,
    s_hi: f32 = 1.2,
    mix: f32 = 0.7, // topic share of the popularity
    stick: f32 = 3.0,
    topic_len: f32 = 512,
    topics: usize = 64, // pool; a switch revisits one of the last 4 half the time
    walk: u64 = 0, // another session of the same model: same popularity, other tokens
};

pub fn write(gpa: std.mem.Allocator, g: Gen, out: *std.Io.Writer) !void {
    var prng = std.Random.DefaultPrng.init(g.seed);
    const r0 = prng.random();
    const L = g.layers;
    const E = g.experts;
    // log popularity [topic][L][E], the global order mixed in
    const lp = try gpa.alloc(f32, g.topics * L * E);
    defer gpa.free(lp);
    const glob = try gpa.alloc(f32, E);
    defer gpa.free(glob);
    const top = try gpa.alloc(f32, E);
    defer gpa.free(top);
    const perm = try gpa.alloc(u16, E);
    defer gpa.free(perm);
    for (0..L) |l| {
        const u = r0.float(f32);
        const s = if (g.lam_hi > 0) -(g.lam_lo + (g.lam_hi - g.lam_lo) * u) else g.s_lo + (g.s_hi - g.s_lo) * u;
        zipf(r0, perm, glob, s, g.head);
        for (0..g.topics) |t| {
            zipf(r0, perm, top, s, g.head);
            for (lp[(t * L + l) * E ..][0..E], glob, top) |*o, a, b| o.* = @log(g.mix * b + (1 - g.mix) * a);
        }
    }
    var h: [12]u8 = undefined;
    @memcpy(h[0..4], rt.magic);
    for ([_]u16{ @intCast(L), @intCast(E), @intCast(g.k), 0 }, 0..) |v, i| std.mem.writeInt(u16, h[4 + 2 * i ..][0..2], v, .little);
    try out.writeAll(&h);
    const prev = try gpa.alloc(bool, L * E);
    defer gpa.free(prev);
    @memset(prev, false);
    var prng2 = std.Random.DefaultPrng.init(g.seed ^ (g.walk *% 0x9e3779b97f4a7c15));
    const r = if (g.walk == 0) r0 else prng2.random();
    var recent: [4]usize = .{ 0, 0, 0, 0 };
    var topic: usize = 0;
    const lg = try gpa.alloc(f32, E);
    defer gpa.free(lg);
    var sel: [64]u16 = undefined;
    for (0..g.tokens) |_| {
        if (r.float(f32) * g.topic_len < 1) {
            topic = if (r.boolean()) recent[r.uintLessThan(usize, 4)] else r.uintLessThan(usize, g.topics);
            std.mem.copyBackwards(usize, recent[1..], recent[0..3]);
            recent[0] = topic;
        }
        for (0..L) |l| {
            const base = lp[(topic * L + l) * E ..][0..E];
            const pv = prev[l * E ..][0..E];
            for (lg, base, pv) |*o, b, p| o.* = b + (if (p) g.stick else 0) - @log(-@log(r.float(f32) + 1e-12));
            @memset(pv, false);
            var wsum: f32 = 0;
            for (sel[0..g.k]) |*o| {
                const e = std.mem.indexOfMax(f32, lg);
                o.* = @intCast(e);
                pv[e] = true;
                wsum += @exp(base[e]);
                lg[e] = -std.math.inf(f32);
            }
            var rec: [4]u8 = undefined;
            std.mem.writeInt(u16, rec[0..2], @intCast(l), .little);
            std.mem.writeInt(u16, rec[2..4], 1, .little);
            try out.writeAll(&rec);
            for (sel[0..g.k]) |e| {
                std.mem.writeInt(u16, rec[0..2], e, .little);
                std.mem.writeInt(u16, rec[2..4], @bitCast(@as(f16, @floatCast(@exp(base[e]) / wsum))), .little);
                try out.writeAll(&rec);
            }
        }
    }
}

/// p: Zipf(s) over a fresh random order of the experts, normalized; s < 0:
/// rank^-head exp(rank / s).
fn zipf(r: std.Random, perm: []u16, p: []f32, s: f32, head: f32) void {
    for (perm, 0..) |*o, i| o.* = @intCast(i);
    r.shuffle(u16, perm);
    var sum: f32 = 0;
    for (perm, 0..) |e, rank| {
        const x: f32 = @floatFromInt(rank + 1);
        p[e] = if (s < 0) std.math.pow(f32, x, -head) * @exp(x / s) else std.math.pow(f32, x, -s);
        sum += p[e];
    }
    for (p) |*v| v.* /= sum;
}

pub const Stats = struct { top10: f64, top25: f64, unused: f64, reuse: f64 };

/// docs/09 item 3's figures over the first n decode steps: the share of choices of each
/// layer's busiest 10% and 25%, unused experts a layer, and the share of choices the last
/// token also made.
pub fn stats(gpa: std.mem.Allocator, t: *const rt.Trace, n: usize) !Stats {
    const L = t.layers;
    const E = t.experts;
    const cnt = try gpa.alloc(u32, L * E);
    defer gpa.free(cnt);
    @memset(cnt, 0);
    const last = try gpa.alloc(u32, L * E); // step of the last use (from 1)
    defer gpa.free(last);
    @memset(last, 0);
    var step: u32 = 0;
    var prev: i32 = std.math.maxInt(i32);
    var reuse: u64 = 0;
    var total: u64 = 0;
    for (t.recs) |rc| {
        if (rc.prefill) continue;
        if (@as(i32, rc.li) <= prev) step += 1;
        prev = rc.li;
        if (step > n) break;
        for (t.ex[rc.at..][0 .. @as(usize, rc.rows) * t.k]) |e| {
            if (e == rt.none or e >= E or rc.li >= L) continue;
            const i = @as(usize, rc.li) * E + e;
            cnt[i] += 1;
            total += 1;
            reuse += @intFromBool(last[i] != 0 and last[i] + 1 == step);
            last[i] = step;
        }
    }
    var s10: f64 = 0;
    var s25: f64 = 0;
    var unused: f64 = 0;
    for (0..L) |l| {
        const c = cnt[l * E ..][0..E];
        std.mem.sort(u32, c, {}, std.sort.desc(u32));
        var sum: f64 = 0;
        for (c) |v| sum += @floatFromInt(v);
        if (sum == 0) continue;
        var a: f64 = 0;
        for (c, 0..) |v, i| {
            a += @floatFromInt(v);
            if (i + 1 == (E + 5) / 10) s10 += a / sum;
            if (i + 1 == E / 4) s25 += a / sum;
            unused += @floatFromInt(@intFromBool(v == 0));
        }
    }
    const fl: f64 = @floatFromInt(L);
    return .{ .top10 = s10 / fl, .top25 = s25 / fl, .unused = unused / fl, .reuse = if (total == 0) 0 else @as(f64, @floatFromInt(reuse)) / @as(f64, @floatFromInt(total)) };
}
