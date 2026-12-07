const std = @import("std");
const fuzz = @import("../fuzz.zig");
const chat = @import("chat.zig");
const bpe = @import("bpe.zig");

const cases_json = @embedFile("../testdata/chat_cases.json");

const extra = [_][]const u8{
    \\{"messages":[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"image_url","image_url":{"url":"data:image/png;base64,QUJD"}}]}],"chat_template_kwargs":{"enable_thinking":false}}
    ,
    \\{"system":[{"type":"text","text":"s"}],"thinking":{"type":"enabled","budget_tokens":10},"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"QUJD"}}]},{"role":"assistant","content":[{"type":"tool_use","id":"t","name":"f","input":{"a":[1,{"b":null}]}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":[{"type":"text","text":"r"}]}]}],"tools":[{"name":"f","description":"d","input_schema":{"type":"object"}}]}
    ,
    \\{"instructions":"x","reasoning":{"effort":"low"},"input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"abc"},{"type":"input_image","image_url":"data:image/jpeg;base64,QUJD"}]},{"type":"function_call","call_id":"c","name":"f","arguments":"{\"a\":1}"},{"type":"function_call_output","call_id":"c","output":"ok"}],"tools":[{"type":"function","name":"f","parameters":{}},{"type":"namespace","name":"n","tools":[{"type":"function","name":"g"}]}]}
    ,
    \\{"messages":[{"role":"assistant","content":null,"reasoning_content":"r","tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":"{\"x\":[1,2]}"}}]},{"role":"tool","tool_call_id":"1","content":"o"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"reasoning_effort":"xhigh"}
};

const Ctx = struct { tok: *const bpe.Tokenizer };

fn encodeOne(ctx: Ctx, a: std.mem.Allocator, in: []const u8) !void {
    for ([_]chat.Api{ .openai, .anthropic, .responses }) |api| for ([_]bool{ false, true }) |ascii| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const p = chat.encode(arena.allocator(), api, in, .{ .ascii_only = ascii }) catch continue;
        const ids = try ctx.tok.encodeSegments(a, p.segments);
        a.free(ids);
    };
}

pub fn seeds(gpa: std.mem.Allocator) !std.json.Parsed(std.json.Value) {
    return std.json.parseFromSlice(std.json.Value, gpa, cases_json, .{});
}

test "fuzz: chat requests (OpenAI, Anthropic, Responses) to prompt tokens" {
    const gpa = std.testing.allocator;
    var cases = try seeds(gpa);
    defer cases.deinit();
    var list: std.ArrayList([]const u8) = .empty;
    defer list.deinit(gpa);
    for (cases.value.array.items) |c| try list.append(gpa, c.object.get("request").?.string);
    try list.appendSlice(gpa, &extra);
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(gpa,
        \\{"added_tokens":[{"id":4,"content":"<|im_end|>","special":true},{"id":5,"content":"<|im_start|>","special":true}],
        \\ "model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"hi":3},"merges":[]}}
    );
    defer tok.deinit();
    try fuzz.run("chat_encode", list.items, .{ .json = true, .iters = 300 }, Ctx{ .tok = &tok }, encodeOne);
}

/// `pre`, `n` opening brackets, then their closers and `post`.
pub fn nested(gpa: std.mem.Allocator, pre: []const u8, n: usize, post: []const u8) ![]u8 {
    const s = try gpa.alloc(u8, pre.len + 2 * n + post.len);
    @memcpy(s[0..pre.len], pre);
    @memset(s[pre.len..][0..n], '[');
    @memset(s[pre.len + n ..][0..n], ']');
    @memcpy(s[pre.len + 2 * n ..], post);
    return s;
}

test "deeply nested tools, arguments and content are a 400, not a stack overflow" {
    const gpa = std.testing.allocator;
    const shapes = [_][3][]const u8{
        .{ "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":", "}}]}", "openai" },
        .{ "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[{\"name\":\"f\",\"input_schema\":", "}]}", "anthropic" },
        .{ "{\"messages\":[{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t\",\"name\":\"f\",\"input\":{\"a\":", "}}]}]}", "anthropic" },
        .{ "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t\",\"content\":", "}]}]}", "anthropic" },
        .{ "{\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"c\",\"output\":", "}]}", "responses" },
        .{ "{\"input\":\"x\",\"tools\":[{\"type\":\"function\",\"name\":\"f\",\"parameters\":", "}]}", "responses" },
    };
    for (shapes) |s| {
        const body = try nested(gpa, s[0], 1 << 20, s[1]);
        defer gpa.free(body);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const api = std.meta.stringToEnum(chat.Api, s[2]).?;
        try std.testing.expectError(error.InvalidRequest, chat.encode(arena.allocator(), api, body, .{}));
    }
}

test "deep JSON inside a tool-call argument string is a 400 too (it is parsed again)" {
    const gpa = std.testing.allocator;
    const shapes = [_][3][]const u8{
        .{ "{\"messages\":[{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"1\",\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\":", "}\"}}]}]}", "openai" },
        .{ "{\"input\":[{\"type\":\"function_call\",\"call_id\":\"c\",\"name\":\"f\",\"arguments\":\"{\\\"a\\\":", "}\"}]}", "responses" },
    };
    for (shapes) |s| {
        const body = try nested(gpa, s[0], 1 << 20, s[1]);
        defer gpa.free(body);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const api = std.meta.stringToEnum(chat.Api, s[2]).?;
        try std.testing.expectError(error.InvalidRequest, chat.encode(arena.allocator(), api, body, .{}));
    }
}

test "Responses namespaces nested deep flatten one level, without recursing" {
    const gpa = std.testing.allocator;
    const n = 1 << 18;
    var b: std.ArrayList(u8) = .empty;
    defer b.deinit(gpa);
    try b.appendSlice(gpa, "{\"tools\":[");
    for (0..n) |_| try b.appendSlice(gpa, "{\"type\":\"namespace\",\"name\":\"n\",\"tools\":[");
    for (0..n) |_| try b.appendSlice(gpa, "]}");
    try b.appendSlice(gpa, "]}");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const root = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), b.items, .{});
    const tools = try chat.requestTools(arena.allocator(), .responses, root.object);
    try std.testing.expectEqual(@as(usize, 0), tools.len);
}
