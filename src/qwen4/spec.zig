pub const Drafter = struct {
    ctx: *anyopaque,
    /// History includes the pending last sample. Return the number of tokens
    /// written to out. The returned count must be at most out.len.
    propose: *const fn (ctx: *anyopaque, history: []const u32, out: []u32) usize,
    /// Optional, for drafters fed the main model's final HC streams (MTP). `begin`: a reply
    /// starts; `streams` is the last consumed position's. `accept`: a round consumed
    /// `tokens` (the old pending sample first), `streams` holds each one's [n][width].
    begin: ?*const fn (ctx: *anyopaque, streams: []const f32) void = null,
    accept: ?*const fn (ctx: *anyopaque, tokens: []const u32, streams: []const f32) void = null,
};

/// Each batch with drafts copies the recurrent state once. Rejection
/// restores the snapshot and adds one batched replay of the retained inputs.
pub const Options = struct {
    drafter: Drafter,
    max_draft: usize = 4,
};

pub const Stats = struct {
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    /// Emitted tokens from verifier rounds, excluding the initial sample and stops.
    tokens: u64 = 0,

    pub fn tokensPerRound(self: Stats) f64 {
        if (self.rounds == 0) return 0;
        return @as(f64, @floatFromInt(self.tokens)) / @as(f64, @floatFromInt(self.rounds));
    }
};

/// Prompt lookup: the most recent earlier occurrence of the last n tokens (longest n
/// first) predicts what follows. Costs no weights; pays off where text repeats, as code,
/// tool output and quoted context do in agent sessions.
pub const Lookup = struct {
    min_ngram: usize = 3,
    max_ngram: usize = 5,
    /// How far back to search, so a long context does not make every round slow.
    window: usize = 16384,
    /// A failed draft still costs a batched verify that reads every drafted token's
    /// experts, so drafting pauses while few drafts are accepted (e.g. while thinking).
    min_accept: f32 = 0.4,
    pause: u32 = 16,

    rate: f32 = 1, // running share of drafted tokens accepted
    paused: u32 = 0,
    last: [16]u32 = undefined, // the previous proposal, to score against what came
    last_n: usize = 0,
    last_len: usize = 0,

    pub fn drafter(self: *Lookup) Drafter {
        return .{ .ctx = self, .propose = propose };
    }

    /// Score the previous proposal against the tokens that actually followed it.
    fn score(self: *Lookup, history: []const u32) void {
        if (self.last_n == 0 or history.len <= self.last_len) return;
        const came = history[self.last_len..];
        var ok: usize = 0;
        while (ok < self.last_n and ok < came.len and came[ok] == self.last[ok]) ok += 1;
        const r = @as(f32, @floatFromInt(ok)) / @as(f32, @floatFromInt(self.last_n));
        self.rate = 0.7 * self.rate + 0.3 * r;
        if (self.rate < self.min_accept) {
            self.paused = self.pause;
            self.rate = self.min_accept; // retry after the pause with a clean slate
        }
        self.last_n = 0;
    }

    fn propose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const self: *Lookup = @ptrCast(@alignCast(ctx));
        self.score(history);
        if (self.paused > 0) {
            self.paused -= 1;
            return 0;
        }
        const n_out = self.find(history, out);
        self.last_n = @min(n_out, self.last.len);
        @memcpy(self.last[0..self.last_n], out[0..self.last_n]);
        self.last_len = history.len;
        return n_out;
    }

    fn find(self: *const Lookup, history: []const u32, out: []u32) usize {
        const len = history.len;
        var n = @min(self.max_ngram, len -| 1);
        while (n >= self.min_ngram) : (n -= 1) {
            const suffix = history[len - n ..];
            const lo = len -| self.window;
            var i = len - n; // candidate starts strictly before the suffix itself
            while (i > lo) {
                i -= 1;
                if (!std.mem.eql(u32, history[i..][0..n], suffix)) continue;
                const from = i + n;
                const count = @min(out.len, len - from);
                @memcpy(out[0..count], history[from..][0..count]);
                return count;
            }
        }
        return 0;
    }
};

/// Greedy MTP drafts, chained: the head reads the main model's streams for the last
/// consumed position and the pending sample, then its own streams for each further draft.
/// The MTP cache starts empty at each reply and holds a teacher-forced entry per consumed
/// position; chained entries are dropped after each proposal. Sampling verifies the drafts
/// as point masses (sampler.verify), as for any drafter.
pub const MtpDrafter = struct {
    mtp: *Mtp,
    hidden: []f32, // the main model's final streams at the last consumed position
    ready: bool = false, // false until begin, and after a failed feed
    fed: bool = false, // the cache already holds the entry for `hidden`

    pub fn init(alloc: std.mem.Allocator, mtp: *Mtp) !MtpDrafter {
        return .{ .mtp = mtp, .hidden = try alloc.alloc(f32, mtp.state.streams.len) };
    }

    pub fn deinit(self: *MtpDrafter, alloc: std.mem.Allocator) void {
        alloc.free(self.hidden);
    }

    pub fn drafter(self: *MtpDrafter) Drafter {
        return .{ .ctx = self, .propose = propose, .begin = begin, .accept = accept };
    }

    fn begin(ctx: *anyopaque, streams: []const f32) void {
        const self: *MtpDrafter = @ptrCast(@alignCast(ctx));
        self.mtp.reset();
        @memcpy(self.hidden, streams);
        self.ready = true;
        self.fed = false;
    }

    fn propose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const self: *MtpDrafter = @ptrCast(@alignCast(ctx));
        const m = self.mtp;
        if (!self.ready or out.len == 0) return 0;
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
        if (!self.fed) m.feed(self.hidden, tokens[0], m.state.pos) catch return self.stop();
        for (tokens[1..], 0..) |token, j| {
            m.feed(streams[j * w ..][0..w], token, m.state.pos) catch return self.stop();
        }
        @memcpy(self.hidden, streams[(tokens.len - 1) * w ..][0..w]);
        self.fed = false;
    }

    fn stop(self: *MtpDrafter) void {
        self.ready = false; // out of memory: no drafts until the next reply
    }
};

const std = @import("std");
const Mtp = @import("mtp.zig").Mtp;

test "prompt lookup proposes what followed the last occurrence of the suffix" {
    var l: Lookup = .{ .min_ngram = 2 };
    const d = l.drafter();
    var out: [4]u32 = undefined;
    // ... 7 8 9 10 11 ... 7 8 9 -> propose 10 11 (then whatever followed)
    const h = [_]u32{ 1, 7, 8, 9, 10, 11, 12, 5, 7, 8, 9 };
    try std.testing.expectEqual(@as(usize, 4), d.propose(d.ctx, &h, &out));
    try std.testing.expectEqualSlices(u32, &.{ 10, 11, 12, 5 }, &out);
    // no earlier match: nothing proposed
    const none = [_]u32{ 1, 2, 3, 4 };
    try std.testing.expectEqual(@as(usize, 0), d.propose(d.ctx, &none, &out));
    // the continuation is cut at the end of the history
    const tail = [_]u32{ 3, 4, 3, 4 };
    try std.testing.expectEqual(@as(usize, 2), d.propose(d.ctx, &tail, &out));
    try std.testing.expectEqualSlices(u32, &.{ 3, 4 }, out[0..2]);
}

test "prompt lookup pauses after its drafts keep failing" {
    var l: Lookup = .{ .min_ngram = 2 };
    const d = l.drafter();
    var out: [4]u32 = undefined;
    var h: std.ArrayList(u32) = .empty;
    defer h.deinit(std.testing.allocator);
    try h.appendSlice(std.testing.allocator, &.{ 1, 2, 3, 4, 1, 2 });
    // every round a new token follows "1 2", so each draft is wrong from its first token
    var rounds_with_draft: usize = 0;
    for (0..12) |i| {
        if (d.propose(d.ctx, h.items, &out) > 0) rounds_with_draft += 1;
        try h.appendSlice(std.testing.allocator, &.{ @as(u32, @intCast(100 + i)), 1, 2 });
    }
    // misses take the rate 1 -> 0.7 -> 0.49 -> 0.34 < 0.4: three drafts, then a pause
    try std.testing.expectEqual(@as(usize, 3), rounds_with_draft);
}

test "MTP drafter: after rounds that accept 0..k drafts, it drafts as a teacher-forced head" {
    const gpa = std.testing.allocator;
    const qwen4 = @import("model.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var ckpt = qwen4.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(qwen4.testdata.model);
    var model = try qwen4.Model.init(gpa, &ckpt, qwen4.testdata.config);
    defer model.deinit();
    var mckpt = qwen4.Checkpoint.init(gpa);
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
    var st = try qwen4.State.init(gpa, &model);
    defer st.deinit();
    var ref = try qwen4.State.init(gpa, &model);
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
    _ = try model.prefill(&st, &prompt, false, null);
    _ = try model.prefill(&ref, &prompt, false, null);
    da.begin.?(da.ctx, st.streams);
    db.begin.?(db.ctx, ref.streams);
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
        snap.save(&st);
        try model.decodeBatchStreams(&st, tokens[0 .. k + 1], logits[0 .. (k + 1) * V], rows[0 .. (k + 1) * W]);
        const consumed = a + 1;
        if (consumed < k + 1) {
            snap.restore(&st);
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
    try std.testing.expectEqual(history.items.len - prompt.len, heads[0].state.pos);
}
