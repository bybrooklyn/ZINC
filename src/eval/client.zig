//! The OpenAI chat API of a running `zn serve`, as the eval uses it.
const std = @import("std");
const hc = @import("../cli/hclient.zig");
const Value = std.json.Value;

pub const Call = struct { id: []const u8 = "", name: []const u8, arguments: []const u8 };

pub const Msg = struct {
    role: []const u8,
    content: ?[]const u8 = null,
    tool_calls: ?[]const OutCall = null,
    tool_call_id: ?[]const u8 = null,
};
pub const OutCall = struct {
    id: []const u8,
    type: []const u8 = "function",
    function: struct { name: []const u8, arguments: []const u8 },
};

pub const Reply = struct {
    content: []const u8 = "",
    reasoning: []const u8 = "",
    calls: []const Call = &.{},
    finish: []const u8 = "",
    prompt_tokens: usize = 0,
    cached: usize = 0, // prompt tokens the server reused (timings.cache_n)
    tokens: usize = 0,
};

pub const Opts = struct { think: bool = false, max_tokens: usize = 1024, tools: ?Value = null };

pub const Client = struct {
    port: u16,
    key: ?[]const u8 = null,
    seed: u64 = 1,
    temperature: f32 = 0, // 0: greedy
    timeout_s: i64 = 3600, // a non-streamed reply: the whole prefill and decode
    last_error: []const u8 = "",

    /// One greedy completion; error.Http for a non-200 (its body in last_error).
    pub fn chat(c: *Client, a: std.mem.Allocator, msgs: []const Msg, o: Opts) !Reply {
        const body = try std.json.Stringify.valueAlloc(a, .{
            .messages = msgs,
            .temperature = c.temperature,
            .seed = c.seed,
            .max_tokens = o.max_tokens,
            .chat_template_kwargs = .{ .enable_thinking = o.think },
            .tools = o.tools,
        }, .{ .emit_null_optional_fields = false });
        const r = try hc.fetch(a, "POST", c.port, "/v1/chat/completions", c.key, body, c.timeout_s);
        if (r.status != 200) {
            c.last_error = try std.fmt.allocPrint(a, "HTTP {d}: {s}", .{ r.status, r.body[0..@min(r.body.len, 300)] });
            return error.Http;
        }
        return parse(a, r.body);
    }

    pub fn get(c: *Client, a: std.mem.Allocator, path: []const u8) !Value {
        const r = try hc.fetch(a, "GET", c.port, path, c.key, "", 10);
        if (r.status != 200) return error.Http;
        return std.json.parseFromSliceLeaky(Value, a, r.body, .{});
    }

    /// Tokens in `text` by the server's tokenizer.
    pub fn count(c: *Client, a: std.mem.Allocator, text: []const u8) !usize {
        const body = try std.json.Stringify.valueAlloc(a, .{ .content = text }, .{});
        const r = try hc.fetch(a, "POST", c.port, "/tokenize", c.key, body, 120);
        if (r.status != 200) return error.Http;
        const v = try std.json.parseFromSliceLeaky(Value, a, r.body, .{});
        const toks = field(v, "tokens") orelse return error.BadReply;
        return if (toks == .array) toks.array.items.len else error.BadReply;
    }
};

pub fn field(v: Value, k: []const u8) ?Value {
    return if (v == .object) v.object.get(k) else null;
}

fn str(v: ?Value) []const u8 {
    const x = v orelse return "";
    return if (x == .string) x.string else "";
}

fn int(v: ?Value) usize {
    const x = v orelse return 0;
    return if (x == .integer and x.integer > 0) @intCast(x.integer) else 0;
}

pub fn parse(a: std.mem.Allocator, body: []const u8) !Reply {
    const v = std.json.parseFromSliceLeaky(Value, a, body, .{ .allocate = .alloc_always }) catch return error.BadReply;
    const ch = field(v, "choices") orelse return error.BadReply;
    if (ch != .array or ch.array.items.len == 0) return error.BadReply;
    const c0 = ch.array.items[0];
    const m = field(c0, "message") orelse return error.BadReply;
    var calls: std.ArrayList(Call) = .empty;
    if (field(m, "tool_calls")) |tc| if (tc == .array) for (tc.array.items) |x| {
        const f = field(x, "function") orelse continue;
        try calls.append(a, .{ .id = str(field(x, "id")), .name = str(field(f, "name")), .arguments = str(field(f, "arguments")) });
    };
    const u = field(v, "usage");
    const tm = field(v, "timings");
    return .{
        .content = str(field(m, "content")),
        .reasoning = str(field(m, "reasoning_content")),
        .calls = calls.items,
        .finish = str(field(c0, "finish_reason")),
        .prompt_tokens = if (u) |x| int(field(x, "prompt_tokens")) else 0,
        .cached = if (tm) |x| int(field(x, "cache_n")) else 0,
        .tokens = if (u) |x| int(field(x, "completion_tokens")) else 0,
    };
}

test "client: parse a reply with thinking and tool calls" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const r = try parse(arena.allocator(),
        \\{"choices":[{"index":0,"message":{"role":"assistant","content":"","reasoning_content":"hm",
        \\"tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Oslo\"}"}}]},
        \\"finish_reason":"tool_calls"}],"timings":{"cache_n":600},"usage":{"prompt_tokens":632,"completion_tokens":40}}
    );
    try std.testing.expectEqualStrings("hm", r.reasoning);
    try std.testing.expectEqualStrings("get_weather", r.calls[0].name);
    try std.testing.expectEqualStrings("{\"city\":\"Oslo\"}", r.calls[0].arguments);
    try std.testing.expectEqualStrings("tool_calls", r.finish);
    try std.testing.expectEqual(@as(usize, 632), r.prompt_tokens);
    try std.testing.expectEqual(@as(usize, 600), r.cached);
    try std.testing.expectError(error.BadReply, parse(arena.allocator(), "{\"error\":{}}"));
}
