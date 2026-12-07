//! Datasets: every *.jsonl under DIR/SUB (sorted by name), one item a line.
const std = @import("std");

/// Fed every file read, so a record names the exact data it ran on.
pub var hash: std.hash.Wyhash = .init(0);

pub fn load(comptime T: type, io: std.Io, a: std.mem.Allocator, dir: []const u8, sub: []const u8) ![]T {
    const path = try std.fs.path.join(a, &.{ dir, sub });
    var d = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer d.close(io);
    var names: std.ArrayList([]const u8) = .empty;
    var it = d.iterate();
    while (try it.next(io)) |e| if (std.mem.endsWith(u8, e.name, ".jsonl")) try names.append(a, try a.dupe(u8, e.name));
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    var out: std.ArrayList(T) = .empty;
    for (names.items) |n| {
        const body = try d.readFileAlloc(io, n, a, .limited(64 << 20));
        hash.update(body);
        var lines = std.mem.tokenizeScalar(u8, body, '\n');
        while (lines.next()) |l| try out.append(a, std.json.parseFromSliceLeaky(T, a, l, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch return error.BadDataset);
    }
    return out.items;
}

/// `n` items spread evenly over `items` (all when n is 0 or covers them).
pub fn pick(comptime T: type, a: std.mem.Allocator, items: []const T, n: usize) ![]const T {
    if (n == 0 or n >= items.len) return items;
    const out = try a.alloc(T, n);
    for (out, 0..) |*o, i| o.* = items[i * items.len / n];
    return out;
}

test "pick spreads evenly" {
    const xs = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const p = try pick(u8, std.testing.allocator, &xs, 4);
    defer std.testing.allocator.free(p);
    try std.testing.expectEqualSlices(u8, &.{ 0, 2, 5, 7 }, p);
    try std.testing.expectEqual(@as(usize, 10), (try pick(u8, std.testing.allocator, &xs, 0)).len);
}
