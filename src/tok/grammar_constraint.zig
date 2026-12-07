//! One request's constraint, between the sampler and the grammar: thinking and (with
//! tool_choice auto) prose stay free; the answer or a `<tool_call>` body is masked. When
//! the grammar allows one byte string only, its tokens are queued as forced.
const std = @import("std");
const bpe = @import("bpe.zig");
const grammar = @import("grammar.zig");
const Grammar = @import("grammar_schema.zig").Grammar;
const Vocab = @import("grammar_vocab.zig").Vocab;

pub const Mode = enum { json, tools_auto, tools_required };
const Phase = enum { think, free, active, done, off };

pub const Constraint = struct {
    gpa: std.mem.Allocator,
    vocab: *const Vocab,
    tok: *const bpe.Tokenizer,
    g: *const Grammar,
    mode: Mode,
    phase: Phase,
    st: grammar.State = .{},
    stops: [2]u32,
    bits: []u64,
    /// recent text, for spotting </think> and <tool_call>
    tail: [16]u8 = undefined,
    tail_len: u8 = 0,
    queue: [64]u32 = undefined,
    qhead: u8 = 0,
    qlen: u8 = 0,
    /// feed forced runs in one batch (off: one decode step a token, for A/B)
    batch: bool = true,
    forced_tokens: usize = 0,
    masks: usize = 0,
    mask_ns: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, vocab: *const Vocab, tok: *const bpe.Tokenizer, g: *const Grammar, mode: Mode, thinking: bool, stops: [2]u32) !Constraint {
        var c: Constraint = .{ .gpa = gpa, .vocab = vocab, .tok = tok, .g = g, .mode = mode, .phase = .think, .stops = stops, .bits = try gpa.alloc(u64, (vocab.rows + 63) / 64) };
        if (!thinking) c.afterThink();
        return c;
    }

    pub fn deinit(c: *Constraint) void {
        c.gpa.free(c.bits);
    }

    fn afterThink(c: *Constraint) void {
        switch (c.mode) {
            .json => c.start(grammar.jsonRoot()),
            .tools_required => c.start(grammar.callsRoot()),
            .tools_auto => c.phase = .free,
        }
    }

    fn start(c: *Constraint, s: grammar.State) void {
        c.st = s;
        c.phase = .active;
    }

    /// Only a stop token can come next.
    pub fn finished(c: *const Constraint) bool {
        return c.phase == .done;
    }

    fn isStop(c: *const Constraint, id: u32) bool {
        return id == c.stops[0] or id == c.stops[1];
    }

    /// The sampled or forced token `id` was produced.
    pub fn advance(c: *Constraint, id: u32) void {
        if (c.qlen > 0 and c.queue[c.qhead] == id) {
            c.qhead += 1;
            c.qlen -= 1;
        } else c.qlen = 0;
        if (c.isStop(id) or id >= c.vocab.rows) {
            c.phase = .done;
            return;
        }
        for (c.vocab.text[id]) |b| c.byte(b);
    }

    fn byte(c: *Constraint, b: u8) void {
        switch (c.phase) {
            .think, .free => {
                if (c.tail_len == c.tail.len) {
                    std.mem.copyForwards(u8, c.tail[0 .. c.tail.len - 1], c.tail[1..]);
                    c.tail_len -= 1;
                }
                c.tail[c.tail_len] = b;
                c.tail_len += 1;
                const t = c.tail[0..c.tail_len];
                if (c.phase == .think and std.mem.endsWith(u8, t, "</think>")) {
                    c.tail_len = 0;
                    c.afterThink();
                } else if (c.phase == .free and std.mem.endsWith(u8, t, "<tool_call>")) {
                    c.tail_len = 0;
                    c.start(grammar.callBody());
                }
            },
            .active => {
                // a byte the mask did not allow (a stray drafted or spelled-out tag): stop constraining
                if (!grammar.step(c.g, &c.st, b)) {
                    c.phase = .off;
                    return;
                }
                if (c.st.len == 0) c.phase = if (c.mode == .tools_auto) .free else .done;
            },
            .done, .off => {},
        }
    }

    /// Tokens the grammar forces next (empty if it allows a choice).
    pub fn forced(c: *Constraint) []const u32 {
        if (c.qlen > 0) return c.queue[c.qhead..][0..c.qlen];
        if (c.phase != .active) return &.{};
        var t: grammar.State = undefined;
        c.st.copy(&t);
        var buf: [256]u8 = undefined;
        var n: usize = 0;
        while (n < 192 and t.len > 0 and !grammar.canEnd(c.g, &t)) {
            const next = grammar.nextBytes(c.g, &t);
            if (next.count() != 1) break;
            buf[n] = @intCast(next.findFirstSet().?);
            _ = grammar.step(c.g, &t, buf[n]);
            n += 1;
        }
        n = utf8Whole(buf[0..n]);
        if (n == 0) return &.{};
        const ids = c.tok.encode(c.gpa, buf[0..n]) catch return &.{};
        defer c.gpa.free(ids);
        // keep tokens that decode to the forced bytes exactly
        var at: usize = 0;
        var k: usize = 0;
        for (ids) |id| {
            if (k == c.queue.len or id >= c.vocab.rows) break;
            const s = c.vocab.text[id];
            if (!std.mem.startsWith(u8, buf[at..n], s) or s.len == 0) break;
            c.queue[k] = id;
            k += 1;
            at += s.len;
        }
        c.qhead = 0;
        c.qlen = @intCast(k);
        c.forced_tokens += k;
        return c.queue[0..k];
    }

    /// Mask `row` (a full row, or the compact row of `ids`) to the allowed tokens: -inf
    /// elsewhere. Returns how many stay; a free phase leaves the row untouched.
    pub fn apply(c: *Constraint, row: []f32, ids: ?[]const u32) usize {
        switch (c.phase) {
            .think, .free, .off => return row.len,
            .done, .active => {},
        }
        _ = c.forced(); // a forced token is the only one allowed, as when it is fed unsampled
        const t0 = now();
        defer {
            c.masks += 1;
            c.mask_ns += now() - t0;
        }
        if (c.qlen > 0) {
            @memset(c.bits, 0);
            set(c.bits, c.queue[c.qhead]);
        } else if (c.phase == .done) {
            @memset(c.bits, 0);
        } else {
            c.vocab.mask(c.g, &c.st, c.bits);
        }
        if (c.qlen == 0 and (c.phase == .done or grammar.canEnd(c.g, &c.st))) {
            for (c.stops) |s| if (s < c.vocab.rows) set(c.bits, s);
        }
        var kept: usize = 0;
        for (row, 0..) |*x, i| {
            const id: usize = if (ids) |l| l[i] else i;
            if (id < c.vocab.rows and c.bits[id >> 6] & (@as(u64, 1) << @intCast(id & 63)) != 0) {
                kept += 1;
            } else x.* = -std.math.inf(f32);
        }
        return kept;
    }
};

fn now() u64 {
    return @intCast(std.Io.Timestamp.now(std.Io.Threaded.global_single_threaded.io(), .awake).nanoseconds);
}

fn set(bits: []u64, id: u32) void {
    bits[id >> 6] |= @as(u64, 1) << @intCast(id & 63);
}

/// The length of s without a trailing incomplete UTF-8 sequence.
fn utf8Whole(s: []const u8) usize {
    var i = s.len;
    var back: usize = 0;
    while (i > 0 and back < 4) {
        i -= 1;
        back += 1;
        const b = s[i];
        if (b & 0xc0 == 0x80) continue;
        const need: usize = if (b < 0x80) 1 else if (b >> 5 == 6) 2 else if (b >> 4 == 14) 3 else 4;
        return if (back >= need) s.len else i;
    }
    return s.len;
}
