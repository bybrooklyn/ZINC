//! A conversation turn through zn's tool loop (agent.chatTurn, docs/29): its events go to
//! the turn's stream, its steps are stored as the reply's `tools` (with the whole result
//! in `text`, so later turns resend the calls and results), and untrusted content in the
//! history marks the next turns tainted.
const std = @import("std");
const agent = @import("agent.zig");
const tools = @import("../tools/tools.zig");
const cs = @import("conv_store.zig");
const ct = @import("conv_turn.zig");
const shutdown = @import("../sys/shutdown.zig");
const Value = std.json.Value;

/// Run `t` with the tools (the caller holds the model, as for any conversation turn).
pub fn run(t: *ct.Turn, attachments: []const []const u8, tainted: bool) !void {
    var tap: Tap = .{ .t = t };
    var o = try agent.chatTurn(t.a, t.cfg, .{ .body = t.body, .msgs = t.msgs, .conversation = t.conv_id, .attachments = attachments, .tainted = tainted, .guard = false, .mode = .harness }, tap.sink());
    defer o.deinit();
    const a = t.a;
    t.content.clearRetainingCapacity();
    t.content_parts.clearRetainingCapacity();
    t.reasoning_parts.clearRetainingCapacity();
    // content_parts come from the loop (per reply); t.content stays their join
    var joined: std.ArrayList(u8) = .empty;
    for (o.content_parts) |p| {
        try joined.appendSlice(a, p);
        try t.content_parts.append(a, try a.dupe(u8, p));
    }
    try t.content.appendSlice(a, joined.items);
    for (o.reasoning_parts) |p| try t.reasoning_parts.append(a, try a.dupe(u8, p));
    if (t.content_parts.items.len == 0) try t.content_parts.append(a, try a.dupe(u8, o.content));
    if (t.reasoning_parts.items.len == 0) try t.reasoning_parts.append(a, try a.dupe(u8, o.reasoning));
    t.reasoning.clearRetainingCapacity();
    try t.reasoning.appendSlice(a, o.reasoning);
    for (o.steps) |s| try t.tools.append(a, try std.json.parseFromSliceLeaky(Value, a, try std.json.Stringify.valueAlloc(a, s, .{}), .{}));
    t.tainted = o.tainted;
    // the turn's tokens after its first prompt: replies and tool turns (conv_ids.splice)
    t.ids.clearRetainingCapacity();
    if (o.gens.len > 0 and o.ids.len >= o.gens[0].prompt and o.client_calls.len == 0) {
        try t.ids.appendSlice(a, o.ids[o.gens[0].prompt..]);
        t.after_end_think = !o.thinking;
        t.ids_steps = o.gens.len > 1;
    }
    var s: ct.Stats = .{ .stopped = tap.stopped, .truncated = o.truncated and !tap.stopped };
    for (o.gens, 0..) |g, i| {
        if (i == 0) s.cache_n = g.reused;
        s.prompt_n += g.prompt -| g.reused;
        s.predicted_n += g.produced;
        s.prompt_ms += @as(f64, @floatFromInt(g.prompt_ns)) / std.time.ns_per_ms;
        s.predicted_ms += @as(f64, @floatFromInt(g.work_ns)) / std.time.ns_per_ms;
    }
    s.rates();
    t.stats = s;
}

/// The loop's events into the turn's stream; /stop or a server stop ends the generation
/// at the next token (a normal end: what came stays).
const Tap = struct {
    t: *ct.Turn,
    stopped: bool = false,
    saved_ms: i64 = 0,
    round: usize = 0,

    fn sink(p: *Tap) tools.loop.Sink {
        return .{ .ctx = p, .f = f, .tick = tick, .answer_now = p.t.answer_now };
    }
    fn ensureRound(t: *ct.Turn, k: usize) !void {
        while (t.content_parts.items.len <= k) {
            try t.content_parts.append(t.a, try t.a.dupe(u8, ""));
            try t.reasoning_parts.append(t.a, try t.a.dupe(u8, ""));
        }
    }

    fn extend(dst: *[]const u8, a: std.mem.Allocator, s: []const u8) !void {
        const joined = try std.mem.concat(a, u8, &.{ dst.*, s });
        dst.* = joined;
    }

    fn f(ctx: *anyopaque, ev: tools.loop.Event) anyerror!void {
        const p: *Tap = @ptrCast(@alignCast(ctx));
        const t = p.t;
        switch (ev) {
            .round_start => |k| {
                p.round = k;
                try ensureRound(t, k);
                t.sink.zinc(t.a, .{ .type = "text_round", .round = k });
                t.sink.zinc(t.a, .{ .type = "reasoning_round", .round = k });
            },
            .round_end => |k| {
                p.round = k;
                try ensureRound(t, k);
            },
            .reasoning => |x| {
                try ensureRound(t, p.round);
                try extend(&t.reasoning_parts.items[p.round], t.a, x);
                try t.reasoning.appendSlice(t.a, x);
                t.sink.delta(t.a, "reasoning_content", x);
            },
            .content => |x| {
                try ensureRound(t, p.round);
                try extend(&t.content_parts.items[p.round], t.a, x);
                try t.content.appendSlice(t.a, x);
                t.sink.delta(t.a, "content", x);
            },
            .zinc => |z| t.sink.write(try std.fmt.allocPrint(t.a, "event: zinc\ndata: {s}\n\n", .{z})),
            .client_call, .step, .answer_now => {}, // conversations send no client tools
        }
        const now = cs.nowMs();
        if (t.progress) |cb| if (now - p.saved_ms >= 2000) {
            if (p.saved_ms != 0) cb(t);
            p.saved_ms = now;
        };
        if (t.stop.load(.acquire) or shutdown.requested()) {
            p.stopped = true;
            return error.StopSequence;
        }
    }
    fn tick(ctx: *anyopaque) anyerror!void {
        const p: *Tap = @ptrCast(@alignCast(ctx));
        p.t.sink.write(": keep-alive\n\n");
    }
};

/// Whether an earlier reply brought untrusted content in (its `tainted` flag).
pub fn taintedHistory(msgs: []const Value) bool {
    for (msgs) |m| if (m.object.get("tainted")) |v| if (v == .bool and v.bool) return true;
    return false;
}

/// The last user message's attachment ids.
pub fn lastAttachments(a: std.mem.Allocator, msgs: []const Value) ![]const []const u8 {
    var i = msgs.len;
    while (i > 0) {
        i -= 1;
        const o = msgs[i].object;
        if (!std.mem.eql(u8, cs.str(o, "role") orelse "", "user")) continue;
        var out: std.ArrayList([]const u8) = .empty;
        if (o.get("attachments")) |v| if (v == .array) for (v.array.items) |x| switch (x) {
            .string => |s| try out.append(a, s),
            .object => |xo| if (cs.str(xo, "id")) |id| try out.append(a, id),
            else => {},
        };
        return out.items;
    }
    return &.{};
}

/// The stored steps of an assistant message as the OpenAI messages before its answer: an
/// assistant message with the calls, then one tool message per result.
pub fn writeSteps(j: *std.json.Stringify, a: std.mem.Allocator, steps: []const Value) !void {
    var any = false;
    for (steps) |s| any = any or s == .object;
    if (!any) return;
    try j.beginObject();
    try j.objectField("role");
    try j.write("assistant");
    try j.objectField("content");
    try j.write("");
    try j.objectField("tool_calls");
    try j.beginArray();
    for (steps) |s| if (s == .object) {
        const args = try std.json.Stringify.valueAlloc(a, s.object.get("args") orelse Value{ .object = .empty }, .{});
        try j.write(.{ .id = cs.str(s.object, "id") orelse "", .type = "function", .function = .{ .name = cs.str(s.object, "name") orelse "", .arguments = args } });
    };
    try j.endArray();
    try j.endObject();
    for (steps) |s| if (s == .object) {
        try j.write(.{ .role = "tool", .tool_call_id = cs.str(s.object, "id") orelse "", .content = cs.str(s.object, "text") orelse cs.str(s.object, "preview") orelse "" });
    };
}

/// Write one reply's tool call(s) (steps of round k) as assistant+tool messages, the
/// reply's own visible text and reasoning kept exactly (byte-stable prefix across reloads).
fn writeRound(j: *std.json.Stringify, a: std.mem.Allocator, content: []const u8, reasoning: []const u8, steps: []const Value) !void {
    try j.beginObject();
    try j.objectField("role");
    try j.write("assistant");
    try j.objectField("content");
    try j.write(content);
    try j.objectField("reasoning_content");
    try j.write(if (reasoning.len > 0) reasoning else @as(?[]const u8, null));
    try j.objectField("tool_calls");
    try j.beginArray();
    for (steps) |s| {
        const args = try std.json.Stringify.valueAlloc(a, s.object.get("args") orelse Value{ .object = .empty }, .{});
        try j.write(.{ .id = cs.str(s.object, "id") orelse "", .type = "function", .function = .{ .name = cs.str(s.object, "name") orelse "", .arguments = args } });
    }
    try j.endArray();
    try j.endObject();
    for (steps) |s| {
        try j.write(.{ .role = "tool", .tool_call_id = cs.str(s.object, "id") orelse "", .content = cs.str(s.object, "text") orelse cs.str(s.object, "preview") orelse "" });
    }
}

/// The stored reply as the messages before the next prompt: one assistant reply per
/// round that made calls (its `content_parts[k]` text, that round's calls, then the
/// tool results), then the final answer (the last part). Without `content_parts`
/// (legacy), the old shape: one empty-content tool_calls message, then the answer;
/// the caller writes the final message itself.
pub fn writeReply(j: *std.json.Stringify, a: std.mem.Allocator, m: Value) !void {
    const o = m.object;
    var steps: std.ArrayList(Value) = .empty;
    if (o.get("tools")) |st| if (st == .array) for (st.array.items) |s| if (s == .object) try steps.append(a, s);
    if (steps.items.len == 0) return;
    const parts = try partsOf(a, o, "content_parts");
    if (parts.len == 0) {
        try writeSteps(j, a, steps.items);
        return;
    }
    const rparts = try partsOf(a, o, "reasoning_parts");
    const last = parts.len - 1;
    // a call round k (< last) becomes assistant(content_parts[k]) + tool_calls + tools;
    // steps on the last round (the loop ended there) ride with the final message's round
    var k: usize = 0;
    while (k < last) : (k += 1) {
        var mine: std.ArrayList(Value) = .empty;
        for (steps.items) |s| {
            const rv = s.object.get("round") orelse Value{ .integer = 0 };
            const kr: usize = if (rv == .integer and rv.integer >= 0) @intCast(rv.integer) else 0;
            if (kr == k) try mine.append(a, s);
        }
        if (mine.items.len == 0) continue;
        try writeRound(j, a, parts[k], if (k < rparts.len) rparts[k] else "", mine.items);
    }
}

fn partsOf(a: std.mem.Allocator, o: std.json.ObjectMap, key: []const u8) ![]const []const u8 {
    const v = o.get(key) orelse return &.{};
    if (v != .array) return &.{};
    const res = try a.alloc([]const u8, v.array.items.len);
    for (v.array.items, res) |x, *r| r.* = if (x == .string) x.string else "";
    return res;
}
