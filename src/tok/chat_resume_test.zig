//! A saved conversation is its end-of-prompt state (engine/conv_store.zig): it only comes
//! back if the next turn's prompt starts with the last one, segment for segment (segments
//! are tokenized one by one, so the token ids do too).
const std = @import("std");
const chat = @import("chat.zig");

fn expectPrefix(a: std.mem.Allocator, api: chat.Api, one: []const u8, two: []const u8) !void {
    const p1 = try chat.encode(a, api, one, .{});
    const p2 = try chat.encode(a, api, two, .{});
    try std.testing.expect(p1.segments.len < p2.segments.len);
    for (p1.segments, p2.segments[0..p1.segments.len]) |x, y| {
        try std.testing.expectEqualStrings(x.text, y.text);
        try std.testing.expectEqual(x.special, y.special);
    }
}

test "chat resume: the next turn's prompt extends the last one, thinking on or off" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // thinking on (reasoning kept, or dropped), off (the reply has none)
    const cases = .{
        .{ "", "\"reasoning_content\":\"greet\"," },
        .{ "\"chat_template_kwargs\":{\"preserve_thinking\":false},", "\"reasoning_content\":\"greet\"," },
        .{ "\"chat_template_kwargs\":{\"enable_thinking\":false},", "" },
    };
    inline for (cases) |c| {
        const head = "{" ++ c[0] ++ "\"messages\":[{\"role\":\"system\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":\"Hi\"}";
        try expectPrefix(a, .openai, head ++ "]}", head ++ ",{\"role\":\"assistant\"," ++ c[1] ++ "\"content\":\" Hello! \"},{\"role\":\"user\",\"content\":\"More\"}]}");
    }
    try expectPrefix(a, .anthropic,
        \\{"system":"S","messages":[{"role":"user","content":"Hi"}]}
    ,
        \\{"system":"S","messages":[{"role":"user","content":"Hi"},
        \\{"role":"assistant","content":[{"type":"thinking","thinking":"t"},{"type":"text","text":"Hello"}]},
        \\{"role":"user","content":"More"}]}
    );
}
