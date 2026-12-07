//! The line after a reply: the most detailed form that fits the width.
const std = @import("std");
const Stats = @import("turn.zig").Stats;
const text = @import("text.zig");
const wrap = @import("wrap.zig");

/// 85 -> "85", 1536 -> "1.5K", 32768 -> "32K", 1048576 -> "1M".
pub fn count(buf: []u8, n: usize) []const u8 {
    const f: f64 = @floatFromInt(n);
    const r = if (n < 1024)
        std.fmt.bufPrint(buf, "{d}", .{n})
    else if (n < 10 * 1024)
        std.fmt.bufPrint(buf, "{d:.1}K", .{f / 1024})
    else if (n < 1 << 20)
        std.fmt.bufPrint(buf, "{d:.0}K", .{f / 1024})
    else
        std.fmt.bufPrint(buf, "{d:.0}M", .{f / (1 << 20)});
    const s = r catch return "?";
    return if (std.mem.endsWith(u8, s, ".0K")) blk: {
        buf[s.len - 3] = 'K';
        break :blk s[0 .. s.len - 2];
    } else s;
}

pub fn line(buf: []u8, s: Stats, width: usize) []const u8 {
    var a: [16]u8 = undefined;
    var b: [16]u8 = undefined;
    const ctx = .{ count(&a, s.context), count(&b, s.limit) };
    const pre = @as(f64, @floatFromInt(s.prefill_ns)) / 1e9;
    const flag = if (s.interrupted) " · stopped" else if (s.truncated) " · hit /max" else "";
    var tmp: [256]u8 = undefined;
    const forms = [_]?[]const u8{
        std.fmt.bufPrint(&tmp, "{d} tok · {d:.1} tok/s · prefill {d:.2}s ({d} new, {d} reused) · ctx {s}/{s}{s}", .{ s.tokens, s.tokPerS(), pre, s.prompt -| s.reused, s.reused, ctx[0], ctx[1], flag }) catch null,
        std.fmt.bufPrint(buf, "{d} tok · {d:.1} tok/s · prefill {d:.1}s · ctx {s}/{s}{s}", .{ s.tokens, s.tokPerS(), pre, ctx[0], ctx[1], flag }) catch null,
    };
    for (forms) |f| if (f) |t| if (text.width(t) <= width) {
        if (t.ptr != buf.ptr) @memcpy(buf[0..t.len], t);
        return buf[0..t.len];
    };
    const short = std.fmt.bufPrint(buf, "{d} tok · {d:.1} tok/s · ctx {s}/{s}{s}", .{ s.tokens, s.tokPerS(), ctx[0], ctx[1], flag }) catch return "";
    const t = wrap.truncate(&tmp, short, width);
    if (t.ptr != buf.ptr) @memcpy(buf[0..t.len], t);
    return buf[0..t.len];
}

test "token counts in K and M" {
    var b: [16]u8 = undefined;
    try std.testing.expectEqualStrings("85", count(&b, 85));
    try std.testing.expectEqualStrings("1.5K", count(&b, 1536));
    try std.testing.expectEqualStrings("32K", count(&b, 32768));
    try std.testing.expectEqualStrings("4K", count(&b, 4096));
    try std.testing.expectEqualStrings("1M", count(&b, 1 << 20));
}

test "the stats line drops detail to fit" {
    var buf: [256]u8 = undefined;
    const s: Stats = .{ .tokens = 62, .prompt = 23, .prefill_ns = 1_990_000_000, .decode_ns = 2_541_666_667, .context = 85, .limit = 32768 };
    try std.testing.expectEqualStrings("62 tok · 24.0 tok/s · prefill 1.99s (23 new, 0 reused) · ctx 85/32K", line(&buf, s, 80));
    try std.testing.expectEqualStrings("62 tok · 24.0 tok/s · prefill 2.0s · ctx 85/32K", line(&buf, s, 60));
    try std.testing.expectEqualStrings("62 tok · 24.0 tok/s · ctx 85/32K", line(&buf, s, 40));
    try std.testing.expect(text.width(line(&buf, s, 20)) <= 20);
}
