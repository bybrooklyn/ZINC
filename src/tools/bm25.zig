//! Huge documents: paragraph-aligned chunks ranked by BM25 (no embedding model).
const std = @import("std");

pub const Chunk = struct { doc: []const u8, text: []const u8, line: usize, score: f32 = 0 };

/// Split `text` into chunks of about `size` bytes at line breaks.
pub fn chunks(a: std.mem.Allocator, doc: []const u8, text: []const u8, size: usize, out: *std.ArrayList(Chunk)) !void {
    var start: usize = 0;
    var line: usize = 1;
    while (start < text.len) {
        var end = @min(text.len, start + size);
        if (end < text.len) if (std.mem.lastIndexOfScalar(u8, text[start..end], '\n')) |nl| {
            if (nl > size / 2) end = start + nl + 1;
        };
        try out.append(a, .{ .doc = doc, .text = text[start..end], .line = line });
        line += std.mem.count(u8, text[start..end], "\n");
        start = end;
    }
}

fn words(a: std.mem.Allocator, s: []const u8) ![][]const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    var i: usize = 0;
    while (i < s.len) {
        while (i < s.len and !std.ascii.isAlphanumeric(s[i]) and s[i] < 0x80) i += 1;
        const b = i;
        while (i < s.len and (std.ascii.isAlphanumeric(s[i]) or s[i] >= 0x80)) i += 1;
        if (i > b) try out.append(a, try std.ascii.allocLowerString(a, s[b..i]));
    }
    return out.items;
}

/// The `k` best chunks for `query`, best first (score 0 ones dropped).
pub fn search(a: std.mem.Allocator, list: []Chunk, query: []const u8, k: usize) ![]Chunk {
    const q = try words(a, query);
    if (q.len == 0 or list.len == 0) return &.{};
    const toks = try a.alloc([][]const u8, list.len);
    var total: usize = 0;
    for (list, toks) |*c, *t| {
        c.score = 0;
        t.* = try words(a, c.text);
        total += t.len;
    }
    const avg = @as(f32, @floatFromInt(total)) / @as(f32, @floatFromInt(list.len));
    const n: f32 = @floatFromInt(list.len);
    for (q) |term| {
        var df: f32 = 0;
        for (toks) |t| {
            for (t) |w| if (std.mem.eql(u8, w, term)) {
                df += 1;
                break;
            };
        }
        if (df == 0) continue;
        const idf = @log(1 + (n - df + 0.5) / (df + 0.5));
        for (list, toks) |*c, t| {
            var tf: f32 = 0;
            for (t) |w| tf += @floatFromInt(@intFromBool(std.mem.eql(u8, w, term)));
            const len: f32 = @floatFromInt(t.len);
            c.score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len / @max(avg, 1)));
        }
    }
    const S = struct {
        fn gt(_: void, x: Chunk, y: Chunk) bool {
            return x.score > y.score;
        }
    };
    std.mem.sort(Chunk, list, {}, S.gt);
    var m: usize = 0;
    while (m < @min(k, list.len) and list[m].score > 0) m += 1;
    return list[0..m];
}

test "the chunk about the query ranks first" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var list: std.ArrayList(Chunk) = .empty;
    var doc: std.ArrayList(u8) = .empty;
    for (0..20) |_| try doc.appendSlice(a, "cats sleep a lot\nthe sun is warm\n");
    try doc.appendSlice(a, "zebra stripes are black and white\nzebras run\n");
    for (0..20) |_| try doc.appendSlice(a, "the sun is warm\n");
    try chunks(a, "d", doc.items, 64, &list);
    const top = try search(a, list.items, "Zebra stripes", 3);
    try std.testing.expect(top.len >= 1);
    try std.testing.expect(std.mem.indexOf(u8, top[0].text, "zebra stripes") != null);
    try std.testing.expect(top[0].line > 1);
    try std.testing.expectEqual(@as(usize, 0), (try search(a, list.items, "nothing-here", 3)).len);
}
