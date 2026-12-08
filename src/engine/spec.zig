pub const Drafter = struct {
    ctx: *anyopaque,
    /// History includes the pending last sample. Return the number of tokens
    /// written to out. The returned count must be at most out.len.
    propose: *const fn (ctx: *anyopaque, history: []const u32, out: []u32) usize,
    /// Called before prefill with the prefix already in the model state. If `kept` is true,
    /// the state came from the previous request or its prompt snapshot.
    prompt: ?*const fn (ctx: *anyopaque, prefix: []const u32, kept: bool) void = null,
    /// For stream-fed drafters. The state consumed `tokens` (a prefill chunk or a round
    /// starting with the old pending sample). Each token has one row in `streams`.
    accept: ?*const fn (ctx: *anyopaque, tokens: []const u32, streams: []const f32) void = null,
    /// Called when Session snapshots the state at the end of the prompt.
    mark: ?*const fn (ctx: *anyopaque) void = null,
    /// Feedback from a verifier round that received a proposal.
    observe: ?*const fn (ctx: *anyopaque, accepted: usize, drafted: usize) void = null,
};

/// Each batch with drafts copies the recurrent state once. Rejection
/// restores the snapshot and adds one batched replay of the retained inputs.
pub const Options = struct {
    drafter: Drafter,
    max_draft: usize = 4,
    /// Rounds without drafts (plain steps) for `pause` rounds whenever the running share
    /// of drafts accepted falls under this (0: never).
    min_accept: f32 = 0,
    pause: u32 = 16,
    /// A second drafter (prompt lookup next to MTP): when greedy on the device trunk, its
    /// draft is verified as a second branch of the same round (a two-branch tree).
    alt: ?Drafter = null,
    /// Depth from measured acceptance and round times (Depth), instead of max_draft always.
    adapt: bool = false,
};

/// gen and serve adapt the depth unless ZINC_SPEC_FIXED=1 (always max_draft, and the gate).
pub fn adaptDefault() bool {
    return std.c.getenv("ZINC_SPEC_FIXED") == null;
}

/// Online draft depth (Options.adapt): each draft position's acceptance (given the ones
/// before it held) and the ms of a round of n rows, running averages; picks the depth with
/// the most tokens a second (spec_cost), 0 when plain steps win. Every 8th round goes one
/// deeper than the best, so the next position's acceptance stays known (and plain steps
/// try a draft). Sizes not timed yet take the cost model's shape through the timed ones.
pub const Depth = struct {
    pub const max = 8;
    p: [max]f64 = @splat(0.5),
    ms: [max + 2]f64 = @splat(0), // [rows], 0: not timed yet
    draft_ms: f64 = 0,
    rounds: u64 = 0,

    pub fn observe(d: *Depth, accepted: usize, drafted: usize) void {
        for (0..@min(drafted, max, accepted + 1)) |i| {
            const hit: f64 = @floatFromInt(@intFromBool(i < accepted));
            d.p[i] += 0.15 * (hit - d.p[i]);
        }
    }

    /// A round of `rows` took ns, its drafts draft_ns.
    pub fn timed(d: *Depth, rows: usize, ns: u64, draft_ns: u64, drafted: usize) void {
        if (rows == 0 or rows >= d.ms.len) return;
        ema(&d.ms[rows], @as(f64, @floatFromInt(ns)) / 1e6);
        if (drafted > 0) ema(&d.draft_ms, @as(f64, @floatFromInt(draft_ns)) / 1e6 / @as(f64, @floatFromInt(drafted)));
    }

    fn ema(x: *f64, v: f64) void {
        x.* = if (x.* == 0) v else x.* + 0.2 * (v - x.*);
    }

    pub fn roundMs(d: *const Depth, n: usize) f64 {
        if (d.ms[n] > 0) return d.ms[n];
        const shape: cost.Costs = .{ .trunk_ms = 10.9, .row_ms = 0.6, .expert_ms = 0.031, .vram = 0.2 };
        var near: usize = 0; // the closest timed size
        for (1..d.ms.len) |i| if (d.ms[i] > 0 and (near == 0 or absDiff(i, n) < absDiff(near, n))) {
            near = i;
        };
        if (near == 0) return shape.roundMs(n);
        return d.ms[near] * shape.roundMs(n) / shape.roundMs(near);
    }

    fn absDiff(a: usize, b: usize) usize {
        return if (a > b) a - b else b - a;
    }

    pub fn pick(d: *Depth, most: usize) usize {
        const top = @min(most, max);
        d.rounds += 1;
        var k: usize = 0;
        var best: f64 = 1 / d.roundMs(1);
        for (1..top + 1) |i| {
            const v = cost.chainTokens(&d.p, i) / (d.roundMs(i + 1) + @as(f64, @floatFromInt(i)) * d.draft_ms);
            if (v > best) {
                best = v;
                k = i;
            }
        }
        if (d.rounds % 8 == 0) return @min(top, k + 1);
        return k;
    }
};

const cost = @import("spec_cost.zig");

test "Depth: deep while drafts hold, plain steps once they miss, back when they hold again" {
    var d: Depth = .{};
    for (1..10) |n| d.timed(n, (10 + n) * std.time.ns_per_ms, 0, 0); // cheap rows
    for (0..60) |_| {
        const k = d.pick(8);
        d.observe(k, k); // every draft holds
    }
    try std.testing.expect(d.pick(8) >= 6);
    for (0..60) |_| {
        const k = d.pick(8);
        d.observe(0, k);
    }
    var plain: usize = 0;
    for (0..16) |_| plain += @intFromBool(d.pick(8) == 0);
    try std.testing.expect(plain >= 14);
    for (0..200) |_| {
        const k = d.pick(8);
        d.observe(k, k);
    }
    try std.testing.expect(d.pick(8) >= 4);
    // dear rows: shallower
    var e: Depth = .{};
    for (1..10) |n| e.timed(n, 10 * n * std.time.ns_per_ms, 0, 0);
    @memset(&e.p, 0.7);
    try std.testing.expect(e.pick(8) <= 1);
}

pub const RoundTiming = struct {
    rounds: u64 = 0,
    total_ns: u64 = 0,
    propose_ns: u64 = 0,
    sample_ns: u64 = 0,
};

pub const Stats = struct {
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    /// Emitted tokens from verifier rounds, excluding the initial sample and stops.
    tokens: u64 = 0,
    /// Classify by the number of valid draft tokens passed to verification.
    draft: RoundTiming = .{},
    no_draft: RoundTiming = .{},
    save_ns: u64 = 0,
    verify_ns: u64 = 0,
    restore_ns: u64 = 0,
    replay_ns: u64 = 0,
    plain_ns: u64 = 0,
    device_verify_ns: u64 = 0,
    device_cutback_ns: u64 = 0,
    save_bytes: u64 = 0,
    restore_bytes: u64 = 0,
    /// Spent in the drafter (proposing and taking each round's streams): time, GPU trips.
    head_ns: u64 = 0,
    /// Rounds that verified two branches, and those the second drafter's branch won.
    tree_rounds: u64 = 0,
    alt_wins: u64 = 0,
    head_trips: u64 = 0,

    pub fn tokensPerRound(self: Stats) f64 {
        if (self.rounds == 0) return 0;
        return @as(f64, @floatFromInt(self.tokens)) / @as(f64, @floatFromInt(self.rounds));
    }
};

pub const default_lookup_depth: usize = 8;

pub const Lookup = @import("spec_ngram.zig").Lookup;

/// Greedy MTP drafts, chained: the head reads the main model's streams for the last
/// consumed position and the pending sample, then its own streams for each further draft.
/// The MTP cache holds a teacher-forced entry per consumed position, the prompt's included
/// (fed a chunk at a time during prefill); chained entries are dropped after each proposal.
/// Sampling verifies the drafts as point masses (sampler.verify), as for any drafter.
pub const MtpDrafter = struct {
    mtp: *Mtp,
    alloc: std.mem.Allocator,
    hidden: []f32, // the main model's final streams at the last consumed position
    /// The main state's tokens the drafter has seen; the cache covers base..len-1 (entry j
    /// pairs position base+j's streams with token base+j+1), `hidden` is position len-1's.
    seen: std.ArrayList(u32) = .empty,
    base: usize = 0, // where the cache starts: past a prefix whose streams it never saw
    ready: bool = false, // false until prompt, and after a failed feed
    fed: bool = false, // the cache already holds the entry for `hidden`
    mark_len: usize = 0, // seen.len at the last mark (0: none), and `hidden` then
    mark_hidden: []f32,

    pub fn init(alloc: std.mem.Allocator, mtp: *Mtp) !MtpDrafter {
        const w = mtp.state.streams.len;
        const hidden = try alloc.alloc(f32, 2 * w);
        return .{ .mtp = mtp, .alloc = alloc, .hidden = hidden[0..w], .mark_hidden = hidden[w..] };
    }

    pub fn deinit(self: *MtpDrafter, alloc: std.mem.Allocator) void {
        alloc.free(self.hidden.ptr[0 .. 2 * self.hidden.len]);
        self.seen.deinit(self.alloc);
    }

    pub fn drafter(self: *MtpDrafter) Drafter {
        return .{ .ctx = self, .propose = propose, .prompt = prompt, .accept = accept, .mark = mark };
    }

    /// Bring the cache to `prefix`: keep it, cut it back to the last mark, or start empty
    /// at prefix.len (positions whose streams are gone: a disk-cache hit, a rebuilt state).
    fn prompt(ctx: *anyopaque, prefix: []const u32, kept: bool) void {
        const self: *MtpDrafter = @ptrCast(@alignCast(ctx));
        const m = self.mtp;
        const n = prefix.len;
        if (self.ready and self.fed) m.truncate(m.state.pos - 1) catch unreachable;
        self.fed = false;
        const same = kept and self.ready and n <= self.seen.items.len and std.mem.eql(u32, prefix, self.seen.items[0..n]);
        if (same and n == self.seen.items.len) return;
        if (same and n == self.mark_len and n > self.base) {
            m.truncate(n - 1 - self.base) catch unreachable;
            self.seen.shrinkRetainingCapacity(n);
            @memcpy(self.hidden, self.mark_hidden);
            return;
        }
        m.reset();
        self.seen.clearRetainingCapacity();
        self.base = n;
        self.mark_len = 0;
        self.ready = true;
        self.seen.appendSlice(self.alloc, prefix) catch self.stop();
    }

    fn mark(ctx: *anyopaque) void {
        const self: *MtpDrafter = @ptrCast(@alignCast(ctx));
        self.mark_len = 0;
        if (!self.ready or self.seen.items.len <= self.base) return;
        self.mark_len = self.seen.items.len;
        @memcpy(self.mark_hidden, self.hidden);
    }

    fn propose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const self: *MtpDrafter = @ptrCast(@alignCast(ctx));
        const m = self.mtp;
        // history ends with the pending sample; anything else means the cache fell behind
        if (!self.ready or out.len == 0 or self.seen.items.len <= self.base or history.len != self.seen.items.len + 1) return 0;
        if (self.fed) {
            m.truncate(m.state.pos - 1) catch unreachable; // a proposal without accept
            self.fed = false;
        }
        const pos = m.state.pos;
        out[0] = m.draftNext(self.hidden, history[history.len - 1], pos) catch return 0;
        self.fed = true;
        var n: usize = 1;
        while (n < out.len) : (n += 1) {
            out[n] = m.draftNext(m.hidden(), out[n - 1], pos + n) catch break;
        }
        m.truncate(pos + 1) catch unreachable; // keep only the teacher-forced entry
        return n;
    }

    fn accept(ctx: *anyopaque, tokens: []const u32, streams: []const f32) void {
        const self: *MtpDrafter = @ptrCast(@alignCast(ctx));
        const m = self.mtp;
        const w = self.hidden.len;
        if (!self.ready or tokens.len == 0) return;
        self.seen.ensureUnusedCapacity(self.alloc, tokens.len) catch return self.stop();
        // the first token pairs with `hidden`, unless the cache starts here
        if (self.seen.items.len > self.base and !self.fed) m.feed(self.hidden, tokens[0], m.state.pos) catch return self.stop();
        m.feedBatch(streams[0 .. (tokens.len - 1) * w], tokens[1..]) catch return self.stop();
        @memcpy(self.hidden, streams[(tokens.len - 1) * w ..][0..w]);
        self.seen.appendSliceAssumeCapacity(tokens);
        self.fed = false;
    }

    fn stop(self: *MtpDrafter) void {
        self.ready = false; // out of memory: no drafts until the next prompt rebuilds
    }
};

const std = @import("std");
const Mtp = @import("mtp.zig").Mtp;

test "MTP drafter: after rounds that accept 0..k drafts, it drafts as a teacher-forced head" {
    const gpa = std.testing.allocator;
    const engine = @import("model.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var ckpt = engine.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(gpa, &ckpt, engine.testdata.config);
    defer model.deinit();
    var mckpt = engine.Checkpoint.init(gpa);
    defer mckpt.deinit();
    try mckpt.addSafetensors(try @import("mtp.zig").tinyMtpFile(arena.allocator(), model.cfg));
    var heads: [2]Mtp = undefined;
    var drafters: [2]MtpDrafter = undefined;
    for (&heads, &drafters) |*h, *d| {
        h.* = try Mtp.init(gpa, &model, &mckpt);
        d.* = try MtpDrafter.init(gpa, h);
    }
    defer for (&heads, &drafters) |*h, *d| {
        d.deinit(gpa);
        h.deinit();
    };
    const da = drafters[0].drafter(); // fed verify-batch rows, rounds restored on rejection
    const db = drafters[1].drafter(); // a fresh head fed one step at a time
    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    var ref = try engine.State.init(gpa, &model);
    defer ref.deinit();
    var snap = try @import("snapshot.zig").Snapshot.init(gpa, &st);
    defer snap.deinit();
    const V = model.cfg.vocab_size;
    const W = st.streams.len;
    const logits = try arena.allocator().alloc(f32, 5 * V);
    const rows = try arena.allocator().alloc(f32, 5 * W);

    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    var history: std.ArrayList(u32) = .empty;
    defer history.deinit(gpa);
    try history.appendSlice(gpa, &prompt);
    // the prompt: chunks of 2 into one head, single steps into the other
    da.prompt.?(da.ctx, &.{}, false);
    db.prompt.?(db.ctx, &.{}, false);
    st.prefill_chunk = 2;
    _ = try model.prefillFed(&st, &prompt, false, null, .{ .ctx = da.ctx, .f = da.accept.? });
    for (prompt) |t| {
        _ = try model.step(&ref, t, false);
        db.accept.?(db.ctx, &.{t}, ref.streams);
    }
    try std.testing.expectEqual(prompt.len - 1, heads[0].state.pos);
    var last: u32 = 100;
    var accepted_counts: [5]usize = @splat(0);
    for (0..16) |r| {
        const k = 1 + r % 4;
        const a = (r * 3) % (k + 1);
        accepted_counts[a] += 1;
        var tokens: [5]u32 = undefined;
        var other: [4]u32 = undefined;
        try history.append(gpa, last);
        try std.testing.expectEqual(k, da.propose(da.ctx, history.items, tokens[1..][0..k]));
        try std.testing.expectEqual(k, db.propose(db.ctx, history.items, other[0..k]));
        _ = history.pop();
        try std.testing.expectEqualSlices(u32, other[0..k], tokens[1..][0..k]);
        for (heads[0].state.logits, heads[1].state.logits) |x, y| try std.testing.expectApproxEqAbs(y, x, 1e-3);
        try std.testing.expectEqual(heads[1].state.pos, heads[0].state.pos);

        // verify all k drafts in one batch, as Session does, but accept only a of them
        tokens[0] = last;
        try snap.save(&st);
        try model.decodeBatchStreams(&st, tokens[0 .. k + 1], logits[0 .. (k + 1) * V], rows[0 .. (k + 1) * W]);
        const consumed = a + 1;
        if (consumed < k + 1) {
            try snap.restore(&st);
            try model.decodeBatch(&st, tokens[0..consumed], null);
        }
        da.accept.?(da.ctx, tokens[0..consumed], rows[0 .. consumed * W]);
        for (tokens[0..consumed]) |t| {
            _ = try model.step(&ref, t, false);
            db.accept.?(db.ctx, &.{t}, ref.streams);
        }
        try history.appendSlice(gpa, tokens[0..consumed]);
        last = @intCast((tokens[a] + 1 + r) % V); // a replacement unlike the draft
    }
    for (accepted_counts) |n| try std.testing.expect(n > 0);
    try std.testing.expectEqual(history.items.len - 1, heads[0].state.pos);
}
