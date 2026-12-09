//! Calibration text: `--text FILE[:W]`, each file getting W shares of the token budget
//! (default 1). A file short of its share leaves the rest to the others, in order.
const std = @import("std");
const bpe = @import("../tok/bpe.zig");

/// Path and weight of one `--text` argument.
pub fn parse(arg: []const u8) struct { path: []const u8, weight: f64 } {
    if (std.mem.lastIndexOfScalar(u8, arg, ':')) |i| {
        if (std.fmt.parseFloat(f64, arg[i + 1 ..])) |w| {
            if (w > 0 and std.math.isFinite(w)) return .{ .path = arg[0..i], .weight = w };
        } else |_| {}
    }
    return .{ .path = arg, .weight = 1 };
}

/// The first tokens of each part by weight, concatenated, up to `tokens` in all.
pub fn mix(arena: std.mem.Allocator, parts: []const []const u32, weights: []const f64, tokens: usize) ![]u32 {
    var sum: f64 = 0;
    for (weights) |w| sum += w;
    const take = try arena.alloc(usize, parts.len);
    var left = tokens;
    for (parts, weights, take) |p, w, *t| {
        var share = @as(f64, @floatFromInt(tokens)) * w / sum;
        // (a weight near the f64 limit: the product or the sum is inf; the ratio is not)
        if (!std.math.isFinite(share)) share = @as(f64, @floatFromInt(tokens)) * (w / sum);
        t.* = @min(p.len, @as(usize, @intFromFloat(@floor(share))), left);
        left -= t.*;
    }
    for (parts, take) |p, *t| {
        const more = @min(left, p.len - t.*);
        t.* += more;
        left -= more;
    }
    var out: std.ArrayList(u32) = .empty;
    for (parts, take) |p, t| try out.appendSlice(arena, p[0..t]);
    return out.items;
}

/// Read and tokenize every `--text` argument, then mix. Null (after a message) if one is unreadable.
pub fn load(io: std.Io, arena: std.mem.Allocator, tok: *const bpe.Tokenizer, args: []const []const u8, tokens: usize, cmd: []const u8, out: *std.Io.Writer) !?[]u32 {
    const parts = try arena.alloc([]const u32, args.len);
    const weights = try arena.alloc(f64, args.len);
    for (args, parts, weights) |a, *p, *w| {
        const s = parse(a);
        const text = std.Io.Dir.cwd().readFileAlloc(io, s.path, arena, .limited(256 << 20)) catch {
            try out.print("zn {s}: cannot read '{s}'\n", .{ cmd, s.path });
            return null;
        };
        p.* = try tok.encode(arena, text);
        w.* = s.weight;
    }
    return try mix(arena, parts, weights, tokens);
}

test "--text weights split the budget; a short file leaves its share to the others" {
    var a = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer a.deinit();
    const p = parse("calib/chat.txt:3");
    try std.testing.expectEqualStrings("calib/chat.txt", p.path);
    try std.testing.expectEqual(@as(f64, 3), p.weight);
    try std.testing.expectEqual(@as(f64, 1), parse("a:b.txt").weight);
    try std.testing.expectEqualStrings("x:0", parse("x:0").path);
    const big: [100]u32 = @splat(1);
    const big3: [100]u32 = @splat(3);
    const small: [10]u32 = @splat(2);
    const m = try mix(a.allocator(), &.{ &big, &big3 }, &.{ 3, 1 }, 40);
    try std.testing.expectEqual(@as(usize, 40), m.len);
    try std.testing.expectEqual(@as(usize, 30), std.mem.count(u32, m, &.{1}));
    const s = try mix(a.allocator(), &.{ &small, &big }, &.{ 1, 1 }, 60);
    try std.testing.expectEqual(@as(usize, 10), std.mem.count(u32, s, &.{2}));
    try std.testing.expectEqual(@as(usize, 60), s.len);
}

test "--text weights near the f64 limit still split the budget (no inf or NaN to cast)" {
    var a = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer a.deinit();
    const big: [100]u32 = @splat(1);
    const big3: [100]u32 = @splat(3);
    const w = parse("a.txt:1e308").weight; // finite, so parse() takes it
    try std.testing.expectEqual(@as(f64, 1e308), w);
    // one file: tokens * w overflows to inf
    const one = try mix(a.allocator(), &.{&big}, &.{w}, 40);
    try std.testing.expectEqual(@as(usize, 40), one.len);
    // two files: the sum is inf, and inf / inf is NaN
    const two = try mix(a.allocator(), &.{ &big, &big3 }, &.{ w, w }, 40);
    try std.testing.expectEqual(@as(usize, 40), two.len);
}
