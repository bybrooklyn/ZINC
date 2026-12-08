//! Speculation's cost model: a round of n rows costs the trunk for n rows plus one read of
//! each distinct routed expert the CPU must run; it yields 1 + the accepted drafts. Picks
//! the draft depth (0: a plain step) with the most tokens a second.
const std = @import("std");

pub const Costs = struct {
    layers: f64 = 40,
    top_k: f64 = 8,
    experts: f64 = 256,
    /// Distinct experts of n consecutive tokens: top_k * n^beta (0.6 fits the Expert Bytes
    /// paper's 0.77 share at 2 tokens and 0.43 at 8, docs/24; 1 means no overlap).
    beta: f64 = 0.6,
    trunk_ms: f64, // a plain step without its routed experts (GPU trunk, trips, host work)
    row_ms: f64, // each further row of a round
    expert_ms: f64, // one routed expert read by the CPU (bytes / bandwidth)
    pair_ms: f64 = 0, // each (row, expert) pair's compute on the CPU
    vram: f64 = 0, // share of expert uses served from VRAM
    draft_ms: f64 = 0, // a drafted token (MTP head step; 0 for lookup)
    feed_ms: f64 = 0, // each emitted token fed to the MTP head (plain steps too, while it drafts)

    pub fn distinct(c: Costs, n: f64) f64 {
        return @min(c.experts, c.top_k * std.math.pow(f64, n, c.beta));
    }

    /// ms for a round of n rows with k = n - 1 drafts made sequentially before it.
    pub fn roundMs(c: Costs, n: usize) f64 {
        const f: f64 = @floatFromInt(n);
        const miss = 1 - c.vram;
        return c.trunk_ms + (f - 1) * (c.row_ms + c.draft_ms) + c.layers * miss * (c.distinct(f) * c.expert_ms + f * c.top_k * c.pair_ms);
    }
};

/// Expected tokens from a chain of k drafts: 1 + sum over i of P(drafts 1..i accepted);
/// p[i] is draft i+1's acceptance given the ones before it were (the last repeats).
pub fn chainTokens(p: []const f64, k: usize) f64 {
    var e: f64 = 1;
    var run: f64 = 1;
    for (0..k) |i| {
        run *= p[@min(i, p.len - 1)];
        e += run;
    }
    return e;
}

/// Two independent chains of ka and kb drafts verified together (a two-branch tree).
pub fn treeTokens(pa: []const f64, ka: usize, pb: []const f64, kb: usize) f64 {
    var e: f64 = 1;
    var ra: f64 = 1;
    var rb: f64 = 1;
    for (0..@max(ka, kb)) |i| {
        ra = if (i < ka) ra * pa[@min(i, pa.len - 1)] else 0;
        rb = if (i < kb) rb * pb[@min(i, pb.len - 1)] else 0;
        e += 1 - (1 - ra) * (1 - rb);
    }
    return e;
}

pub fn tokPerSec(c: Costs, p: []const f64, k: usize) f64 {
    const e = chainTokens(p, k);
    return 1000 * e / (c.roundMs(k + 1) + c.feed_ms * e);
}

/// The depth (0..max) with the most tokens a second.
pub fn best(c: Costs, p: []const f64, max: usize) usize {
    var k: usize = 0;
    var top = tokPerSec(c, p, 0);
    for (1..max + 1) |d| {
        const t = tokPerSec(c, p, d);
        if (t > top) {
            top = t;
            k = d;
        }
    }
    return k;
}

const tt = std.testing;

test "chain and tree tokens" {
    try tt.expectApproxEqAbs(1.0, chainTokens(&.{0.5}, 0), 1e-12);
    try tt.expectApproxEqAbs(1.75, chainTokens(&.{0.5}, 2), 1e-12);
    try tt.expectApproxEqAbs(1.9, chainTokens(&.{ 0.9, 0 }, 3), 1e-12);
    // a second branch never hurts, and one that never hits adds nothing
    try tt.expectApproxEqAbs(chainTokens(&.{0.6}, 3), treeTokens(&.{0.6}, 3, &.{0}, 3), 1e-12);
    try tt.expect(treeTokens(&.{0.6}, 3, &.{0.5}, 3) > chainTokens(&.{0.6}, 3));
}

test "depth: plain steps when drafts miss, deeper as they hit, shallower as drafts cost" {
    const c: Costs = .{ .trunk_ms = 10.9, .row_ms = 0.6, .expert_ms = 0.031, .vram = 0.2 };
    try tt.expectEqual(0, best(c, &.{0.05}, 8));
    const lo = best(c, &.{0.5}, 8);
    const hi = best(c, &.{0.9}, 8);
    try tt.expect(hi > lo and hi > 1);
    var dear = c;
    dear.draft_ms = 3;
    try tt.expect(best(dear, &.{0.9}, 8) < hi);
    // one row: a plain step's time
    try tt.expectApproxEqAbs(10.9 + 40 * 0.8 * 8 * 0.031, c.roundMs(1), 1e-9);
}

test "the head's feed: cheaper drafts and feeds go deeper and faster (bench mtp's costs)" {
    const c: Costs = .{ .trunk_ms = 11.7, .row_ms = 1.5, .expert_ms = 0.028, .vram = 0.2 };
    var before = c;
    before.draft_ms = 1.9;
    before.feed_ms = 1.0;
    var after = c;
    after.draft_ms = 0.6;
    after.feed_ms = 0.47;
    const p = [_]f64{0.75};
    const kb = best(before, &p, 8);
    const ka = best(after, &p, 8);
    try tt.expect(ka >= kb and tokPerSec(after, &p, ka) > 1.1 * tokPerSec(before, &p, kb));
}
