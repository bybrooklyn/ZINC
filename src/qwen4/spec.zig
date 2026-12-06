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
    min_ngram: usize = 2,
    max_ngram: usize = 4,
    /// How far back to search, so a long context does not make every round slow.
    window: usize = 16384,

    pub fn drafter(self: *Lookup) Drafter {
        return .{ .ctx = self, .propose = propose };
    }

    fn propose(ctx: *anyopaque, history: []const u32, out: []u32) usize {
        const self: *Lookup = @ptrCast(@alignCast(ctx));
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
    var l: Lookup = .{};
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
