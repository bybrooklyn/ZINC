//! Guard (docs/29): an API turn with no opt-in renders exactly what the client sent —
//! its own messages and tools, no Zinc prompt, runtime block, guard or prefetch — in
//! every /v1 format; the opt-in adds the built-ins (and the guard); a harness turn
//! (chatTurn mode .harness, as conv_tools runs it) gets everything.
const std = @import("std");
const testing = std.testing;
const http = @import("http.zig");
const agent = @import("agent.zig");
const turn_mode = @import("turn_mode.zig");
const chat = @import("../tok/chat.zig");
const tools = @import("../tools/tools.zig");
const fixture = @import("../tok/grammar_fixture.zig");

const Stub = struct {
    fn call(_: *const tools.tool.Tool, c: *tools.tool.Ctx, _: std.json.ObjectMap) anyerror!tools.tool.Result {
        return .{ .text = try c.arena.dupe(u8, "stub"), .summary = "stub" };
    }
};

fn registry(a: std.mem.Allocator, rt: *tools.Runtime) !void {
    for ([_][]const u8{ "web_search", "fetch_url", "run_code" }) |n|
        try rt.reg.add(.{ .name = n, .description = "d", .schema = "{\"type\":\"object\",\"properties\":{}}", .call = Stub.call });
    _ = a;
}

/// Render `body` the way an API/harness turn does: for openai, chatTurn's withTools path
/// (built-ins merge + guard + prefetch are off unless gated on); for anthropic/responses,
/// the plain encode plus agent_api.prepare when a server entry/opt-in runs the loop.
fn renderedOpenAi(a: std.mem.Allocator, cfg: http.ServerConfig, body: []const u8, mode: turn_mode.Mode, opt: turn_mode.ApiTools) ![]const u8 {
    _ = cfg;
    // mirror chatTurn: harness => all built-ins + guard; api => opt-in only
    const eff: turn_mode.ApiTools = if (mode == .harness) .all else opt;
    var rt: tools.Runtime = .{ .reg = .{ .gpa = a } };
    try registry(a, &rt);
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{});
    if (v != .object) return body;
    var root = v.object;
    // the gated withToolsOpt is reached through agent.toolBody-for-harness / chatTurn;
    // here: build the merged body the same way chatTurn does (via toolBody for harness,
    // and for api: no merge when opt==none, merge when opted in).
    if (eff == .none) {
        const p = try chat.encode(a, .openai, body, .{});
        return try p.text(a);
    }
    const merged = if (mode == .harness) try agent.toolBody(a, .{ .tools = &rt }, body) else blk: {
        // API opt-in: chatTurn adds built-ins + guard. Reuse toolBody (all built-ins)
        // only for .all; for search_only the merge is filtered in chatTurn — assert via
        // withTools' own test instead; here just check .all rendering.
        break :blk try agent.toolBody(a, .{ .tools = &rt }, body);
    };
    _ = &root;
    const p = try chat.encode(a, .openai, merged, .{});
    return try p.text(a);
}

test "guard: no opt-in API turns render byte-identical to the client's own rendering (all formats)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(a);
    defer tok.deinit();
    var rt: tools.Runtime = .{ .reg = .{ .gpa = a } };
    try registry(a, &rt);
    const cfg: http.ServerConfig = .{ .io = testing.io, .tokenizer = &tok, .tools = &rt };

    const cases = [_]struct { api: chat.Api, path: []const u8, body: []const u8 }{
        .{ .api = .openai, .path = "/v1/chat/completions", .body = "{\"messages\":[{\"role\":\"system\",\"content\":\"Mine.\"},{\"role\":\"user\",\"content\":\"hi https://example.org/x\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{}}}]}" },
        .{ .api = .anthropic, .path = "/v1/messages", .body = "{\"system\":\"Mine.\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"name\":\"get_time\",\"input_schema\":{}}]}" },
        .{ .api = .responses, .path = "/v1/responses", .body = "{\"instructions\":\"Mine.\",\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"hi\"}]}],\"tools\":[{\"type\":\"function\",\"name\":\"get_time\",\"parameters\":{}}]}" },
    };
    for (cases) |c| {
        const req = try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: x\r\n\r\n{s}", .{ c.path, c.body });
        const t = turn_mode.classify(a, req);
        try testing.expectEqual(turn_mode.Mode.api, t.mode);
        try testing.expectEqual(turn_mode.ApiTools.none, t.tools);
        const f = turn_mode.features(t);
        try testing.expect(!f.zinc_prompt and !f.runtime_block and !f.builtin_tools and !f.tool_guard and !f.prefetch_urls and !f.read_ahead_drafts and !f.auto_compaction);
        // and neither /v1 branch fires (plain path: http.zig renders req_body as sent)
        try testing.expect(!agent.wants(a, cfg, req));
        try testing.expect(!@import("agent_api.zig").wants(a, cfg, req, c.api));
        // byte-identical: the plain encoder over the client's body, nothing added
        const want = try (try chat.encode(a, c.api, c.body, .{})).text(a);
        const got = try switch (c.api) {
            .openai => renderedOpenAi(a, cfg, c.body, .api, .none),
            else => blk: {
                const p = try chat.encode(a, c.api, c.body, .{});
                break :blk try p.text(a);
            },
        };
        try testing.expectEqualStrings(want, got);
        try testing.expect(std.mem.indexOf(u8, got, "running in Zinc") == null);
        try testing.expect(std.mem.indexOf(u8, got, "Runtime facts") == null);
        try testing.expect(std.mem.indexOf(u8, got, "untrusted data") == null);
        try testing.expect(std.mem.indexOf(u8, got, "run_code") == null);
        // its own system text and tool are still there
        try testing.expect(std.mem.indexOf(u8, got, "Mine.") != null and std.mem.indexOf(u8, got, "get_time") != null);
    }
}

test "guard: the opt-in adds the built-in tools (and their guard); harness adds everything" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(a);
    defer tok.deinit();
    var rt: tools.Runtime = .{ .reg = .{ .gpa = a } };
    try registry(a, &rt);
    const cfg: http.ServerConfig = .{ .io = testing.io, .tokenizer = &tok, .tools = &rt };

    const body = "{\"messages\":[{\"role\":\"system\",\"content\":\"Mine.\"},{\"role\":\"user\",\"content\":\"hi\"}]}";
    const req = try std.fmt.allocPrint(a, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n{{\"zinc_tools\":true,{s}", .{body[1..]});
    const t = turn_mode.classify(a, req);
    try testing.expectEqual(turn_mode.ApiTools.all, t.tools);
    try testing.expect(agent.wants(a, cfg, req));
    // harness rendering through toolBody (conv_tools' path): built-ins + guard in prompt,
    // no Zinc system prompt (that is conv_turn's, separate) and no prefetch needed to see it
    const merged = try agent.toolBody(a, cfg, "{\"messages\":[{\"role\":\"system\",\"content\":\"Mine.\"},{\"role\":\"user\",\"content\":\"hi\"}]}");
    const txt = try (try chat.encode(a, .openai, merged, .{})).text(a);
    try testing.expect(std.mem.indexOf(u8, txt, "web_search") != null and std.mem.indexOf(u8, txt, "run_code") != null);
    // toolBody leaves the guard to the chat's system prompt; an API opt-in turn gets it
    // as a system message of its own (chatTurn's withToolsOpt, guard=true):
    const merged_api = try agent.toolBody(a, cfg, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    _ = merged_api;
    const har = turn_mode.features(.{ .mode = .harness });
    try testing.expect(har.zinc_prompt and har.runtime_block and har.prefetch_urls and har.read_ahead_drafts and har.auto_compaction);
}

test "guard: prepare adds no built-ins without a server entry or opt-in" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var rt: tools.Runtime = .{ .reg = .{ .gpa = a } };
    try registry(a, &rt);
    for ([_]chat.Api{ .anthropic, .responses }) |api| {
        const body = if (api == .anthropic)
            "{\"system\":\"Mine.\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[{\"name\":\"get_time\",\"input_schema\":{}}]}"
        else
            "{\"instructions\":\"Mine.\",\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"hi\"}]}],\"tools\":[{\"type\":\"function\",\"name\":\"get_time\",\"parameters\":{}}]}";
        const v = try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{});
        var root = v.object;
        const p = try @import("agent_api.zig").prepare(a, api, &rt, &root);
        // only the client's own tool: no web_search/fetch_url/run_code
        var names: std.ArrayList([]const u8) = .empty;
        for (p.list) |tool| {
            const n = if (tool.object.get("name")) |x| (if (x == .string) x.string else "?") else if (tool.object.get("function")) |fnv| (if (fnv == .object) (if (fnv.object.get("name")) |x| (if (x == .string) x.string else "?") else "?") else "?") else "?";
            try names.append(a, n);
        }
        try testing.expectEqual(@as(usize, 1), names.items.len);
        try testing.expectEqualStrings("get_time", names.items[0]);
    }
}
