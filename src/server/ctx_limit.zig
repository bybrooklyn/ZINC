//! A request's own context window: `"max_context": N` (the chat UI's setting) caps prompt plus
//! reply at N tokens, at most the server's --ctx, with no reload. Over it is ContextTooLong,
//! as for --ctx; the reply stops at the limit (finish_reason "length").
const std = @import("std");

/// The most tokens the reply may have under the request's limit; null: no limit asked.
pub fn budget(root: ?std.json.ObjectMap, prompt_len: usize, server_max: usize) !?usize {
    const v = (root orelse return null).get("max_context") orelse return null;
    const limit: usize = switch (v) {
        .null => return null,
        .integer => |n| if (n > 0 and n <= server_max) @intCast(n) else return error.InvalidContextLimit,
        else => return error.InvalidContextLimit,
    };
    if (prompt_len >= limit) return error.ContextTooLong;
    return limit - prompt_len;
}

fn parse(text: []const u8) !std.json.Parsed(std.json.Value) {
    return std.json.parseFromSlice(std.json.Value, std.testing.allocator, text, .{});
}

test "max_context: absent, within, too long, invalid" {
    const cases = .{
        .{ "{}", @as(?usize, null) },
        .{ "{\"max_context\":null}", @as(?usize, null) },
        .{ "{\"max_context\":100}", @as(?usize, 90) },
        .{ "{\"max_context\":1000}", @as(?usize, 990) },
    };
    inline for (cases) |c| {
        var p = try parse(c[0]);
        defer p.deinit();
        try std.testing.expectEqual(c[1], try budget(p.value.object, 10, 1000));
    }
    inline for (.{ "{\"max_context\":0}", "{\"max_context\":1001}", "{\"max_context\":\"8k\"}", "{\"max_context\":1.5}" }) |t| {
        var p = try parse(t);
        defer p.deinit();
        try std.testing.expectError(error.InvalidContextLimit, budget(p.value.object, 10, 1000));
    }
    var p = try parse("{\"max_context\":10}");
    defer p.deinit();
    try std.testing.expectError(error.ContextTooLong, budget(p.value.object, 10, 1000));
    try std.testing.expectEqual(@as(?usize, null), try budget(null, 10, 1000));
}
