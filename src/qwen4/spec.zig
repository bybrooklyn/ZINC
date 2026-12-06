pub const Drafter = struct {
    ctx: *anyopaque,
    /// History includes the pending last sample. Return the number of tokens
    /// written to out. The returned count must be at most out.len.
    propose: *const fn (ctx: *anyopaque, history: []const u32, out: []u32) usize,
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

const std = @import("std");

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
