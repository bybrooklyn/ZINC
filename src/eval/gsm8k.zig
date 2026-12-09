//! GSM8K test problems by manifest id ("gsm8k/LINE"); scored as an exact number (math.zig).
const std = @import("std");
const math = @import("math.zig");

/// The items for `ids`, in that order, from the test.jsonl bytes.
pub fn load(a: std.mem.Allocator, body: []const u8, ids: []const []const u8) ![]math.Item {
    var rows: std.ArrayList([]const u8) = .empty;
    var it = std.mem.tokenizeScalar(u8, body, '\n');
    while (it.next()) |l| try rows.append(a, l);
    const out = try a.alloc(math.Item, ids.len);
    for (ids, out) |id, *o| {
        const slash = std.mem.lastIndexOfScalar(u8, id, '/') orelse return error.BadId;
        const i = std.fmt.parseInt(usize, id[slash + 1 ..], 10) catch return error.BadId;
        if (i >= rows.items.len) return error.BadId;
        const r = try std.json.parseFromSliceLeaky(struct { question: []const u8, answer: []const u8 }, a, rows.items[i], .{ .ignore_unknown_fields = true });
        const hash = std.mem.lastIndexOf(u8, r.answer, "####") orelse return error.BadDataset;
        const ans = std.mem.trim(u8, r.answer[hash + 4 ..], " \n");
        o.* = .{ .id = id, .q = r.question, .a = try std.mem.replaceOwned(u8, a, ans, ",", "") };
    }
    return out;
}

test "gsm8k: items by line id, answers after ####" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const body = "{\"question\":\"A?\",\"answer\":\"x <<1+1=2>>2\\n#### 2\"}\n{\"question\":\"B?\",\"answer\":\"so\\n#### 1,250\"}\n";
    const got = try load(arena.allocator(), body, &.{ "gsm8k/1", "gsm8k/0" });
    try std.testing.expectEqualStrings("B?", got[0].q);
    try std.testing.expectEqualStrings("1250", got[0].a);
    try std.testing.expectEqualStrings("2", got[1].a);
    try std.testing.expectError(error.BadId, load(arena.allocator(), body, &.{"gsm8k/9"}));
}

test "gsm8k: an id without a slash is BadId, not a null unwrap" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const body = "{\"question\":\"A?\",\"answer\":\"x\\n#### 2\"}\n";
    try std.testing.expectError(error.BadId, load(arena.allocator(), body, &.{"0"}));
    try std.testing.expectError(error.BadId, load(arena.allocator(), body, &.{""}));
}
