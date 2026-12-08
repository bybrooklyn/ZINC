//! The MTP head's draft vocabulary: drafts are the argmax over a fixed subset (32K of 248K
//! tokens, an eighth of the lm_head's reads); verification still sees every token, so output
//! is unchanged. Chosen by count over text, then by id (BPE ids follow merge order, roughly
//! frequency); the tokenizer's added tokens always. Side file `<head>.vocab`: "ZDV1", u32 n,
//! then n u32 ids, ascending, little-endian.
const std = @import("std");

pub const default_n = 32768;

/// ZINC_DRAFT_VOCAB=N: the size (0: the whole vocabulary); default_n otherwise.
pub fn wanted() usize {
    const v = std.c.getenv("ZINC_DRAFT_VOCAB") orelse return default_n;
    return std.fmt.parseInt(usize, std.mem.span(v), 10) catch default_n;
}

/// Each id's count in `tokens`.
pub fn count(a: std.mem.Allocator, vocab: usize, tokens: []const u32) ![]u32 {
    const c = try a.alloc(u32, vocab);
    @memset(c, 0);
    for (tokens) |t| if (t < vocab) {
        c[t] +|= 1;
    };
    return c;
}

/// n ids (at most vocab): `always`, then by count (most first), ties and the rest by id.
pub fn build(a: std.mem.Allocator, vocab: usize, n_want: usize, counts: ?[]const u32, always: []const u32) ![]u32 {
    const n = @min(n_want, vocab);
    const order = try a.alloc(u32, vocab);
    defer a.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    const Ctx = struct {
        c: ?[]const u32,
        fn less(ctx: @This(), x: u32, y: u32) bool {
            if (ctx.c) |c| if (c[x] != c[y]) return c[x] > c[y];
            return x < y;
        }
    };
    if (counts != null) std.sort.pdq(u32, order, Ctx{ .c = counts }, Ctx.less);
    var pick = try std.DynamicBitSet.initEmpty(a, vocab);
    defer pick.deinit();
    var k: usize = 0;
    for (always) |t| if (t < vocab and k < n and !pick.isSet(t)) {
        pick.set(t);
        k += 1;
    };
    for (order) |t| {
        if (k == n) break;
        if (pick.isSet(t)) continue;
        pick.set(t);
        k += 1;
    }
    const out = try a.alloc(u32, n);
    var it = pick.iterator(.{});
    var i: usize = 0;
    while (it.next()) |t| : (i += 1) out[i] = @intCast(t);
    return out;
}

pub fn sidePath(a: std.mem.Allocator, head: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{s}.vocab", .{head});
}

pub fn save(io: std.Io, path: []const u8, ids: []const u32) !void {
    const tmp_path = try std.fmt.allocPrint(std.heap.page_allocator, "{s}.tmp", .{path});
    defer std.heap.page_allocator.free(tmp_path);
    const f = try std.Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true });
    {
        defer f.close(io);
        var buf: [1 << 14]u8 = undefined;
        var w = f.writer(io, &buf);
        try w.interface.writeAll("ZDV1");
        try w.interface.writeInt(u32, @intCast(ids.len), .little);
        for (ids) |t| try w.interface.writeInt(u32, t, .little);
        try w.interface.flush();
    }
    try std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), path, io);
}

/// The ids in `path`, or null if there is no such file.
pub fn load(io: std.Io, a: std.mem.Allocator, path: []const u8, vocab: usize) !?[]u32 {
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(4 * vocab + 8)) catch |e| switch (e) {
        error.FileNotFound => return null,
        else => return e,
    };
    defer a.free(bytes);
    if (bytes.len < 8 or !std.mem.eql(u8, bytes[0..4], "ZDV1")) return error.BadDraftVocab;
    const n = std.mem.readInt(u32, bytes[4..8], .little);
    if (n == 0 or bytes.len != 8 + 4 * @as(usize, n)) return error.BadDraftVocab;
    const ids = try a.alloc(u32, n);
    errdefer a.free(ids);
    for (ids, 0..) |*t, i| {
        t.* = std.mem.readInt(u32, bytes[8 + 4 * i ..][0..4], .little);
        if (t.* >= vocab or (i > 0 and t.* <= ids[i - 1])) return error.BadDraftVocab;
    }
    return ids;
}

/// Position of each id in `ids` (or null): maps targets into the subset.
pub fn index(a: std.mem.Allocator, vocab: usize, ids: []const u32) ![]?u32 {
    const m = try a.alloc(?u32, vocab);
    @memset(m, null);
    for (ids, 0..) |t, i| m[t] = @intCast(i);
    return m;
}

const tt = std.testing;

test "draft vocab: added tokens, then by count, then by id; saved and loaded" {
    const a = tt.allocator;
    const counts = try count(a, 10, &.{ 7, 7, 7, 3, 3, 9 });
    defer a.free(counts);
    const ids = try build(a, 10, 5, counts, &.{8});
    defer a.free(ids);
    try tt.expectEqualSlices(u32, &.{ 0, 3, 7, 8, 9 }, ids);
    const plain = try build(a, 10, 3, null, &.{9});
    defer a.free(plain);
    try tt.expectEqualSlices(u32, &.{ 0, 1, 9 }, plain);
    const all = try build(a, 4, 99, null, &.{});
    defer a.free(all);
    try tt.expectEqual(4, all.len);

    var tmp = tt.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ tt.TmpDir.parent_dir_path, tmp.sub_path });
    defer a.free(dir);
    const h = try std.fmt.allocPrint(a, "{s}/h", .{dir});
    defer a.free(h);
    const p = try sidePath(a, h);
    defer a.free(p);
    try save(tt.io, p, ids);
    const back = (try load(tt.io, a, p, 10)).?;
    defer a.free(back);
    try tt.expectEqualSlices(u32, ids, back);
    try tt.expectError(error.BadDraftVocab, load(tt.io, a, p, 9));
    try tt.expectEqual(null, try load(tt.io, a, "/nonexistent/zz.vocab", 10));
}
