const std = @import("std");

threadlocal var buf: [256]u8 = undefined;

/// Why the last load failed (which tensor / config key), for the CLI to print.
pub threadlocal var last: []const u8 = "";

pub fn set(comptime fmt: []const u8, args: anytype) void {
    last = std.fmt.bufPrint(&buf, fmt, args) catch &buf;
}
