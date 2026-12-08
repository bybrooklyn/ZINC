//! States at the end of prompt prefixes that conversations share (an agent's system prompt
//! and tool list), for every slot: a new conversation whose prompt starts with one restores
//! it instead of prefilling it. GDN state is a copy at that position; KV pages are forks
//! (refcounted, kv/pages.zig). Least recently used entries go past the byte budget.
const std = @import("std");
const State = @import("state.zig").State;
const Snapshot = @import("snapshot.zig").Snapshot;
const Image = @import("session.zig").Image;

pub const Entry = struct {
    tokens: []u32,
    hash: u64,
    snap: Snapshot,
    bytes: usize,
    used: u64,
    len: usize,
};

/// Where a chat prompt's shareable prefixes end (0: none): after its first turn (the
/// tools) and after its leading system turns, each at the next turn's <|im_start|> (`turn`).
/// Turns are told apart by their role's first token; data never holds control tokens.
pub fn turnMarks(prompt: []const u32, turn: u32) [2]usize {
    var m: [2]usize = @splat(0);
    if (prompt.len < 2 or prompt[0] != turn) return m;
    var i: usize = 1;
    while (std.mem.indexOfScalarPos(u32, prompt, i, turn)) |at| {
        if (m[0] == 0) m[0] = at;
        m[1] = at;
        if (at + 1 >= prompt.len or prompt[at + 1] != prompt[1]) break;
        i = at + 1;
    }
    return m;
}

pub const Cache = struct {
    gpa: std.mem.Allocator,
    entries: std.ArrayList(*Entry) = .empty,
    budget: usize,
    /// Shorter prefixes are not worth a snapshot.
    min_len: usize = 256,
    clock: u64 = 0,
    held: usize = 0,
    hits: u64 = 0,
    puts: u64 = 0,
    evictions: u64 = 0,
    rejected: u64 = 0, // states larger than the whole budget

    pub fn init(gpa: std.mem.Allocator, budget: usize) Cache {
        return .{ .gpa = gpa, .budget = budget };
    }

    pub fn deinit(c: *Cache) void {
        for (c.entries.items) |e| c.drop(e);
        c.entries.deinit(c.gpa);
    }

    fn drop(c: *Cache, e: *Entry) void {
        e.snap.deinit();
        c.gpa.free(e.tokens);
        c.gpa.destroy(e);
    }

    /// The longest entry that is a proper prefix of `prompt` with no image inside it.
    pub fn match(c: *Cache, prompt: []const u32, images: []const Image) ?*Entry {
        var best: ?*Entry = null;
        for (c.entries.items) |e| {
            if (e.len >= prompt.len or (best != null and e.len <= best.?.len)) continue;
            if (images.len > 0 and images[0].start < e.len) continue;
            if (!std.mem.eql(u32, e.tokens, prompt[0..e.len])) continue;
            best = e;
        }
        if (best) |e| {
            c.clock += 1;
            e.used = c.clock;
        }
        return best;
    }

    /// Keep st's state as the end of `tokens` (st.pos == tokens.len), unless held already.
    pub fn put(c: *Cache, st: *State, tokens: []const u32) !void {
        std.debug.assert(st.pos == tokens.len);
        if (tokens.len < c.min_len) return;
        const h = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(tokens));
        c.clock += 1;
        for (c.entries.items) |e| if (e.hash == h and std.mem.eql(u32, e.tokens, tokens)) {
            e.used = c.clock;
            return;
        };
        const e = try c.gpa.create(Entry);
        errdefer c.gpa.destroy(e);
        e.tokens = try c.gpa.dupe(u32, tokens);
        errdefer c.gpa.free(e.tokens);
        e.snap = try Snapshot.init(c.gpa, st);
        errdefer e.snap.deinit();
        try e.snap.save(st);
        e.* = .{ .tokens = e.tokens, .hash = h, .snap = e.snap, .bytes = bytesOf(&e.snap), .used = c.clock, .len = tokens.len };
        if (e.bytes > c.budget) {
            c.rejected += 1;
            return error.TooLarge;
        }
        try c.entries.append(c.gpa, e);
        c.held += e.bytes;
        c.puts += 1;
        while (c.held > c.budget) c.evict();
    }

    fn evict(c: *Cache) void {
        var at: usize = 0;
        for (c.entries.items, 0..) |e, i| if (e.used < c.entries.items[at].used) {
            at = i;
        };
        const e = c.entries.swapRemove(at);
        c.held -= e.bytes;
        c.evictions += 1;
        c.drop(e);
    }
};

/// Copied state plus every KV page held (shared ones too: they stay pinned).
fn bytesOf(s: *const Snapshot) usize {
    var n = s.copy_bytes;
    for (s.layers) |l| if (l.kv) |kv| for (kv) |r| {
        n += r.heldBytes();
    };
    return n;
}

const testing = std.testing;
const testdata = @import("testdata.zig");
const model_zig = @import("model.zig");

test "prefix cache: a longest proper prefix restores, LRU entries go past the budget" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var m = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer m.deinit();
    var toks: [40]u32 = undefined;
    for (&toks, 0..) |*t, i| t.* = @intCast((i * 37 + 5) % 250);
    var st = try State.init(gpa, &m);
    defer st.deinit();
    _ = try m.prefill(&st, toks[0..16], false, null);
    var c = Cache.init(gpa, std.math.maxInt(usize));
    defer c.deinit();
    c.min_len = 8;
    try c.put(&st, toks[0..16]);
    c.budget = c.held * 5 / 2; // room for two entries
    try c.put(&st, toks[0..16]); // held already
    try testing.expectEqual(@as(u64, 1), c.puts);
    _ = try m.prefill(&st, toks[16..24], false, null);
    try c.put(&st, toks[0..24]);
    try testing.expectEqual(@as(usize, 24), c.match(&toks, &.{}).?.len);
    try testing.expectEqual(@as(usize, 16), c.match(toks[0..20], &.{}).?.len);
    try testing.expect(c.match(toks[0..16], &.{}) == null); // not a proper prefix
    var other = toks;
    other[3] +%= 1;
    try testing.expect(c.match(&other, &.{}) == null);
    const img = [_]Image{.{ .start = 20, .h = 1, .w = 1, .emb = &.{}, .hash = 0 }};
    try testing.expectEqual(@as(usize, 16), c.match(&toks, &img).?.len);
    // the restored state continues as the original did
    var a = try State.init(gpa, &m);
    defer a.deinit();
    try c.match(toks[0..30], &.{}).?.snap.restore(&a);
    const want = try gpa.dupe(f32, (try m.prefill(&st, toks[24..30], true, null)).?);
    defer gpa.free(want);
    const got = (try m.prefill(&a, toks[24..30], true, null)).?;
    for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4);
    // the budget: older entries go, the newest stays
    _ = try m.prefill(&st, toks[30..36], false, null);
    try c.put(&st, toks[0..36]);
    try testing.expect(c.held <= c.budget);
    try testing.expect(c.evictions > 0);
    try testing.expectEqual(@as(usize, 36), c.match(&toks, &.{}).?.len);
}

test "prefix cache: turn marks end the first and the leading system turns" {
    const t = 9; // <|im_start|>; 1: system, 2: user
    try testing.expectEqual([2]usize{ 4, 8 }, turnMarks(&.{ t, 1, 5, 6, t, 1, 5, 6, t, 2, 7 }, t));
    try testing.expectEqual([2]usize{ 3, 3 }, turnMarks(&.{ t, 1, 5, t, 2, 7, t, 1 }, t));
    try testing.expectEqual([2]usize{ 0, 0 }, turnMarks(&.{ 1, 5, t, 2 }, t)); // no chat
    try testing.expectEqual([2]usize{ 0, 0 }, turnMarks(&.{ t, 1, 5 }, t));
}
