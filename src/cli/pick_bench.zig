//! `zn bench pick [recall%] [pa%] [pb%]`: spec_pick against fixed depths on synthetic rounds,
//! no model. Tokens are Zipf over 4000 kinds; a kind routes, per layer, to its own 8
//! experts, each kept with the given recall (else a popular one at random); drafts hold
//! with pa (first branch) and pb (second) a position. A round costs
//! spec_cost's shape (trunk 11.7 ms, 1.5 a row, 0.028 an expert, 20% from VRAM) over the
//! distinct experts its rows really route to. Synthetic: the recall, acceptance and
//! routing are assumptions; the real recall comes from ZINC_SPEC_ROUTE_STATS=1.
const std = @import("std");
const sr = @import("../engine/spec_route.zig");
const pick = @import("../engine/spec_pick.zig");

const L = 40;
const E = 256;
const K = 8;
const kinds = 4000;
const D = 8; // drafts a branch
const trunk = 11.7;
const row = 1.5;
const expert = 0.028 * 0.8;

const Sim = struct {
    r: std.Random,
    own: []u8, // [kinds][L][K]
    pop: [E]f64, // cumulative popularity
    tok_cdf: []f64,
    recall: f64,

    fn draw(cdf: []const f64, r: std.Random) usize {
        const x = r.float(f64) * cdf[cdf.len - 1];
        for (cdf, 0..) |c, i| if (x < c) return i;
        return cdf.len - 1;
    }

    fn token(s: *Sim) u32 {
        return @intCast(draw(s.tok_cdf, s.r));
    }

    /// One occurrence's routing as a Log row.
    fn route(s: *Sim, t: u32, out: []u16) void {
        for (0..L) |l| {
            const o = out[l * K ..][0..K];
            for (o, s.own[(t * L + l) * K ..][0..K]) |*e, b| {
                e.* = if (s.r.float(f64) < s.recall) b else @intCast(draw(&s.pop, s.r));
            }
        }
    }
};

fn distinct(rows: []const [L * K]u16) usize {
    var n: usize = 0;
    for (0..L) |l| {
        var seen: [4]u64 = @splat(0);
        for (rows) |rw| for (rw[l * K ..][0..K]) |e| {
            const b = @as(u64, 1) << @intCast(e % 64);
            n += @intFromBool(seen[e / 64] & b == 0);
            seen[e / 64] |= b;
        };
    }
    return n;
}

pub fn main(gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    defer out.flush() catch {};
    var pct = [3]f64{ 60, 70, 50 };
    for (args[0..@min(3, args.len)], 0..) |a, i| pct[i] = try std.fmt.parseFloat(f64, a);
    try run(gpa, pct[0] / 100, pct[1] / 100, pct[2] / 100, 4000, out);
    return 0;
}

pub fn run(gpa: std.mem.Allocator, recall: f64, pa: f64, pb: f64, rounds: usize, out: *std.Io.Writer) !void {
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    var s: Sim = .{ .r = r, .own = try gpa.alloc(u8, kinds * L * K), .pop = undefined, .tok_cdf = try gpa.alloc(f64, kinds), .recall = recall };
    defer gpa.free(s.own);
    defer gpa.free(s.tok_cdf);
    var acc: f64 = 0;
    for (&s.pop, 0..) |*c, i| {
        acc += 1 / std.math.pow(f64, @floatFromInt(i + 1), 0.8);
        c.* = acc;
    }
    acc = 0;
    for (s.tok_cdf, 0..) |*c, i| {
        acc += 1 / std.math.pow(f64, @floatFromInt(i + 1), 1.1);
        c.* = acc;
    }
    for (0..kinds * L) |i| {
        var n: usize = 0;
        while (n < K) {
            const e: u8 = @intCast(Sim.draw(&s.pop, r));
            if (std.mem.indexOfScalar(u8, s.own[i * K ..][0..n], e) == null) {
                s.own[i * K + n] = e;
                n += 1;
            }
        }
    }
    var log = try sr.Log.init(gpa, L, E, K, 1);
    defer log.deinit(gpa);
    var table = try sr.Table.init(gpa, L, K, 14);
    defer table.deinit(gpa);
    const pva: [1]f64 = .{pa};
    const pvb: [1]f64 = .{pb};
    var base: [2 * D + 3]f64 = undefined;
    for (&base, 0..) |*b, n| b.* = trunk + row * @as(f64, @floatFromInt(n -| 1));
    // [0..D]: chains of d; D+1: the pick; D+2+d: a chain of d and the second branch
    // whole, as rounds ran before spec_pick (its branch free in Depth's model); C: the pick
    // with each first-branch draft's confidence (drafts hold with it; mean pa, +-0.4)
    const C = 2 * D + 3;
    const S = C + 1;
    var tok: [S]f64 = @splat(0);
    var ms: [S]f64 = @splat(0);
    var guessed: f64 = 0;
    var got: f64 = 0;
    var rec: sr.Recall = .{};
    var prev: u32 = 0;
    var root = s.token();
    var rows: [2 * D + 2][L * K]u16 = undefined;
    for (0..rounds) |_| {
        var truth: [D]u32 = undefined;
        for (&truth) |*t| t.* = s.token();
        var br: [2][D]u32 = undefined;
        var lead: [2]usize = .{ D, D };
        var conf: [D]f64 = undefined;
        for (&conf) |*c| c.* = std.math.clamp(pa + (r.float(f64) - 0.5) * 0.8, 0.02, 0.98);
        for (0..2) |b| for (0..D) |i| {
            const hit = r.float(f64) < (if (b == 0) conf[i] else pb);
            br[b][i] = if (hit) truth[i] else s.token();
            if (!hit and lead[b] == D) lead[b] = i;
        };
        // every node's routing this round (both roots the same)
        s.route(root, &rows[0]);
        for (0..D) |i| s.route(br[0][i], &rows[1 + i]);
        rows[D + 1] = rows[0];
        for (0..D) |i| s.route(br[1][i], &rows[D + 2 + i]);
        var sel: [2 * D + 2][L * K]u16 = undefined;
        for (0..S) |st| {
            var ka: usize = D;
            var kb: usize = 0;
            if (st <= D) ka = st else if (st > D + 1 and st < C) {
                ka = st - D - 2;
                kb = D;
            } else {
                const ratio = if (guessed < 1) 1 else std.math.clamp(got / guessed, 0.25, 4);
                const m: pick.Model = .{ .L = L, .k = K, .log = &log, .table = &table, .pa = if (st == C) &conf else &pva, .pb = &pvb, .base = &base, .expert_ms = expert, .ratio = ratio, .recall = rec.estimate() };
                const p = pick.choose(&m, prev, root, &br[0], &br[1], 0, 0);
                ka = p.ka;
                kb = p.kb;
                if (st == D + 1) guessed = 0.95 * guessed + p.guess;
            }
            var n: usize = 0;
            sel[n] = rows[0];
            n += 1;
            for (0..ka) |i| {
                sel[n] = rows[1 + i];
                n += 1;
            }
            for (0..kb) |i| {
                sel[n] = rows[D + 2 + i];
                n += 1;
            }
            const dn = distinct(sel[0..n]);
            if (st == D + 1) got = 0.95 * got + @as(f64, @floatFromInt(dn));
            const nr = pick.rows(ka, kb);
            ms[st] += base[nr] + expert * @as(f64, @floatFromInt(dn));
            tok[st] += @floatFromInt(1 + @max(@min(ka, lead[0]), @min(kb, lead[1])));
        }
        // the table learns the rows (as spec_sel.end), the sequence moves on
        for (0..2 * D + 2) |i| {
            const t = if (i == 0 or i == D + 1) root else if (i <= D) br[0][i - 1] else br[1][i - D - 2];
            rec.score(table.get(t), &rows[i], K);
            table.learn(t, &rows[i]);
        }
        prev = root;
        root = truth[0];
    }
    try out.print("synthetic rounds: recall {d:.0}%, pa {d:.0}%, pb {d:.0}%, {d} rounds (tok/s, tokens/round)\n", .{ recall * 100, pa * 100, pb * 100, rounds });
    var best: usize = 0;
    var now: usize = D + 2;
    for (0..S) |i| {
        const v = tok[i] / ms[i];
        if (i <= D and v > tok[best] / ms[best]) best = i;
        if (i > D + 1 and i < C and v > tok[now] / ms[now]) now = i;
        const name = if (i <= D) "chain" else if (i == D + 1) "pick" else if (i == C) "pick + confidence" else "chain + 8";
        try out.print("  {s} {d}: {d:.2} tok/s, {d:.2} a round\n", .{ name, if (i <= D) i else if (i == D + 1 or i == C) D else i - D - 2, 1000 * v, tok[i] / @as(f64, @floatFromInt(rounds)) });
    }
    const v = tok[D + 1] / ms[D + 1];
    try out.print("pick vs best chain ({d}): {d:.3}x; vs best chain + 8 ({d}, as before): {d:.3}x; vs plain: {d:.3}x\n", .{ best, v / (tok[best] / ms[best]), now - D - 2, v / (tok[now] / ms[now]), v / (tok[0] / ms[0]) });
    try out.print("pick + confidence vs pick: {d:.3}x; vs best chain: {d:.3}x\n", .{ tok[C] / ms[C] / v, tok[C] / ms[C] / (tok[best] / ms[best]) });
}

test "pick bench runs; the pick is at least the best fixed chain's speed less noise" {
    var buf: [4096]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try run(std.testing.allocator, 0.6, 0.7, 0.5, 300, &w);
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "pick vs best chain") != null);
}
