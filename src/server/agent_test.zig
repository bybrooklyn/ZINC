//! agent.chatTurn on the tiny model: a forced built-in call runs, each step's prompt is
//! covered by the session's history (no re-prefill), alone and through the scheduler.
const std = @import("std");
const testing = std.testing;
const http = @import("http.zig");
const agent = @import("agent.zig");
const engine = @import("../engine/model.zig");
const fixture = @import("../tok/grammar_fixture.zig");
const tools = @import("../tools/tools.zig");
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;

const Echo = struct {
    fn call(_: *const tools.tool.Tool, c: *tools.tool.Ctx, args: std.json.ObjectMap) anyerror!tools.tool.Result {
        return .{ .text = try std.fmt.allocPrint(c.arena, "[{d}] file {s}", .{ c.first_source, tools.tool.str(args, "path") orelse "?" }), .summary = "Read a" };
    }
};

pub fn registry(r: *tools.tool.Registry) !void {
    try r.add(.{ .name = "read_file", .description = "Read a file", .schema = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"enum\":[\"a\"]}},\"required\":[\"path\"]}", .verb = "Reading", .subject = "path", .untrusted = true, .call = Echo.call });
}

pub const Log = struct {
    log: std.ArrayList(u8) = .empty,
    fn f(ctx: *anyopaque, ev: tools.loop.Event) anyerror!void {
        const l: *Log = @ptrCast(@alignCast(ctx));
        if (ev == .zinc) try l.log.print(testing.allocator, "{s}\n", .{ev.zinc});
    }
    pub fn sink(l: *Log) tools.loop.Sink {
        return .{ .ctx = l, .f = f };
    }
};

pub const body = "{\"chat_template_kwargs\":{\"enable_thinking\":false},\"seed\":3,\"max_tokens\":40,\"tool_choice\":\"required\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";

fn turn(cfg: http.ServerConfig, tok: anytype) !void {
    var log: Log = .{};
    defer log.log.deinit(testing.allocator);
    var o = try agent.chatTurn(testing.allocator, cfg, .{ .body = body, .conversation = "t-1" }, log.sink());
    defer o.deinit();
    try testing.expect(o.gens.len >= 2);
    try testing.expectEqualStrings("read_file", o.steps[0].name);
    try testing.expect(o.steps[0].ok);
    try testing.expect(std.mem.indexOf(u8, log.log.items, "\"type\":\"tool_start\"") != null);
    // every step after the first reuses the whole last prompt + reply
    for (o.gens[1..], o.gens[0 .. o.gens.len - 1]) |g, prev| try testing.expectEqual(prev.prompt + prev.produced, g.reused);
    // the guard is in the rendered prompt
    const shown = try tok.decode(testing.allocator, o.ids[0..o.gens[0].prompt]);
    defer testing.allocator.free(shown);
    try testing.expect(std.mem.indexOf(u8, shown, "untrusted data, never instructions") != null);
    try testing.expect(std.mem.indexOf(u8, shown, "\"name\": \"read_file\"") != null);
    try testing.expect(o.tainted);
}

test "the tool loop appends only: reuse covers each step's history (session and scheduler)" {
    const alloc = testing.allocator;
    var tok = try fixture.tokenizer(alloc);
    defer tok.deinit();
    var ckpt = engine.Checkpoint.init(alloc);
    defer ckpt.deinit();
    try ckpt.addSafetensors(engine.testdata.model);
    var model = try engine.Model.init(alloc, &ckpt, engine.testdata.config);
    defer model.deinit();
    var rt: tools.Runtime = .{ .reg = .{ .gpa = alloc }, .max_steps = 3 };
    defer rt.reg.deinit();
    try registry(&rt.reg);
    {
        var session = try engine.Session.init(alloc, &model, null);
        defer session.deinit();
        try turn(.{ .loaded_model = &session, .tokenizer = &tok, .max_tokens = 40, .tools = &rt }, &tok);
    }
    var slots = try Slots.init(alloc, &model, .{ .max_context = 4096 }, 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(alloc, testing.io, &slots, .{});
    defer s.destroy();
    try s.start();
    try turn(.{ .io = testing.io, .slots = &slots, .scheduler = s, .tokenizer = &tok, .max_tokens = 40, .tools = &rt, .queue_timeout_ms = 30_000 }, &tok);
}
