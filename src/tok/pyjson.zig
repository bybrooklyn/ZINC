const std = @import("std");

/// Python's `json.dumps(v, ensure_ascii=False)`: ", " and ": " separators, non-ASCII kept.
/// The model saw tool schemas and arguments in exactly this form.
/// Nesting past max_depth is error.InvalidRequest (a re-parsed argument string can nest
/// however deep the request did).
pub fn dumps(alloc: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value) error{ OutOfMemory, InvalidRequest }!void {
    return dumpsAt(alloc, out, v, 0);
}

fn dumpsAt(alloc: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value, depth: usize) error{ OutOfMemory, InvalidRequest }!void {
    if (depth > max_depth) return error.InvalidRequest;
    switch (v) {
        .null => try out.appendSlice(alloc, "null"),
        .bool => |b| try out.appendSlice(alloc, if (b) "true" else "false"),
        .integer => |i| try out.print(alloc, "{d}", .{i}),
        .float => |f| try out.print(alloc, "{d}", .{f}),
        .number_string => |s| try out.appendSlice(alloc, s),
        .string => |s| try string(alloc, out, s),
        .array => |a| {
            try out.append(alloc, '[');
            for (a.items, 0..) |item, i| {
                if (i > 0) try out.appendSlice(alloc, ", ");
                try dumpsAt(alloc, out, item, depth + 1);
            }
            try out.append(alloc, ']');
        },
        .object => |o| {
            try out.append(alloc, '{');
            var it = o.iterator();
            var first = true;
            while (it.next()) |kv| {
                if (!first) try out.appendSlice(alloc, ", ");
                first = false;
                try string(alloc, out, kv.key_ptr.*);
                try out.appendSlice(alloc, ": ");
                try dumpsAt(alloc, out, kv.value_ptr.*, depth + 1);
            }
            try out.append(alloc, '}');
        },
    }
}

/// Nesting past this is refused before any recursive walk (dumps, the message readers).
pub const max_depth = 128;

/// Whether `v` nests deeper than `max` (recursion bounded by `max`).
pub fn deeperThan(v: std.json.Value, max: usize) bool {
    const items: []const std.json.Value = switch (v) {
        .array => |a| a.items,
        .object => |o| o.values(),
        else => return false,
    };
    if (max == 0) return true;
    for (items) |x| if (deeperThan(x, max - 1)) return true;
    return false;
}

pub fn string(alloc: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(alloc, '"');
    for (s) |c| switch (c) {
        '"' => try out.appendSlice(alloc, "\\\""),
        '\\' => try out.appendSlice(alloc, "\\\\"),
        '\n' => try out.appendSlice(alloc, "\\n"),
        '\r' => try out.appendSlice(alloc, "\\r"),
        '\t' => try out.appendSlice(alloc, "\\t"),
        0x08 => try out.appendSlice(alloc, "\\b"),
        0x0c => try out.appendSlice(alloc, "\\f"),
        else => if (c < 0x20) try out.print(alloc, "\\u{x:0>4}", .{c}) else try out.append(alloc, c),
    };
    try out.append(alloc, '"');
}

test "dumps matches Python json.dumps(ensure_ascii=False)" {
    const alloc = std.testing.allocator;
    const src =
        \\{"a":1,"b":[true,null,"x\ny"],"c":{"d":2.50,"é":"\u0001\""}}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, src, .{ .parse_numbers = false });
    defer parsed.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(alloc);
    try dumps(alloc, &out, parsed.value);
    try std.testing.expectEqualStrings(
        \\{"a": 1, "b": [true, null, "x\ny"], "c": {"d": 2.50, "é": "\u0001\""}}
    , out.items);
}
