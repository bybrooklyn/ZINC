//! The agent loop (docs/29): generate; run the built-in calls; append the results in the
//! chat template's tool format; generate again, up to a step limit. Each step's prompt is
//! the last prompt + its reply + the tool turns, token for token, so the session's history
//! is a prefix and nothing is prefilled twice. Calls to the client's own tools end the
//! turn and go back to it.
const std = @import("std");
const bpe = @import("../tok/bpe.zig");
const tool_call = @import("../server/tool_call.zig");
const tool = @import("tool.zig");
const approvals = @import("approvals.zig");
const settings = @import("settings.zig");
const Value = std.json.Value;

pub const Event = union(enum) {
    reasoning: []const u8,
    content: []const u8,
    zinc: []const u8, // one `event: zinc` payload (JSON)
    client_call: struct { name: []const u8, arguments: []const u8 },
};

pub const Sink = struct {
    ctx: *anyopaque,
    f: *const fn (ctx: *anyopaque, ev: Event) anyerror!void,
    /// Runs while a call waits for approval: keep-alives, and an error when the client left.
    tick: ?*const fn (ctx: *anyopaque) anyerror!void = null,

    pub fn send(s: Sink, ev: Event) !void {
        return s.f(s.ctx, ev);
    }
};

/// tool_choice of one step: the request's (first step), auto, or none (the last).
pub const Choice = enum { request, auto, none };

pub const StepOut = struct {
    ids: []const u32, // the reply's tokens (no stop token)
    calls: []const []const u8, // raw <tool_call> bodies
    truncated: bool = false,
    reused: usize = 0, // prompt tokens the session already had
};

/// One generation: stream reasoning/content to the sink, return the reply. Allocate from
/// `arena`.
pub const Generator = struct {
    ctx: *anyopaque,
    step: *const fn (ctx: *anyopaque, arena: std.mem.Allocator, prompt: []const u32, choice: Choice, sink: Sink) anyerror!StepOut,
};

pub const Env = struct {
    tok: *const bpe.Tokenizer,
    gen: Generator,
    reg: *const tool.Registry,
    tenv: *const tool.Env,
    mode: settings.Mode = .auto,
    max_steps: usize = 8,
    approval_timeout_ms: u64 = 10 * 60 * 1000,
};

pub const Turn = struct {
    prompt: []const u32,
    /// The prompt ends inside <think> (else "<think></think>" was written for the model).
    thinking: bool,
    /// Every tool the prompt shows (client's and built-ins), OpenAI shape: types arguments.
    tools: ?Value = null,
    conversation: []const u8 = "",
};

pub const Step = struct {
    id: []const u8,
    name: []const u8,
    args: Value,
    ok: bool,
    summary: []const u8,
    ms: u64,
    preview: []const u8,
    sources: []const tool.Source = &.{},
    files: []const tool.FileOut = &.{},
};

/// A generation's figures: the reuse test checks `reused` covers all of the last history.
pub const Gen = struct { prompt: usize, reused: usize, produced: usize };

pub const Call = struct { name: []const u8, arguments: []const u8 };

pub const Outcome = struct {
    arena: std.heap.ArenaAllocator,
    content: []const u8 = "",
    reasoning: []const u8 = "",
    steps: []const Step = &.{},
    gens: []const Gen = &.{},
    client_calls: []const Call = &.{},
    /// The last prompt + reply: the conversation's tokens so far.
    ids: []const u32 = &.{},
    truncated: bool = false,

    pub fn deinit(o: *Outcome) void {
        o.arena.deinit();
    }

    pub fn finish(o: *const Outcome) []const u8 {
        return if (o.client_calls.len > 0) "tool_calls" else if (o.truncated) "length" else "stop";
    }
};

/// Collects the text the generator streams, and passes it on.
const Tee = struct {
    a: std.mem.Allocator,
    out: Sink,
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,

    fn f(ctx: *anyopaque, ev: Event) anyerror!void {
        const t: *Tee = @ptrCast(@alignCast(ctx));
        switch (ev) {
            .content => |s| try t.content.appendSlice(t.a, s),
            .reasoning => |s| try t.reasoning.appendSlice(t.a, s),
            else => {},
        }
        try t.out.send(ev);
    }

    fn tick(ctx: *anyopaque) anyerror!void {
        const t: *Tee = @ptrCast(@alignCast(ctx));
        if (t.out.tick) |k| try k(t.out.ctx);
    }

    fn sink(t: *Tee) Sink {
        return .{ .ctx = t, .f = f, .tick = tick };
    }
};

pub fn run(gpa: std.mem.Allocator, env: Env, turn: Turn, out: Sink) !Outcome {
    var o: Outcome = .{ .arena = .init(gpa) };
    errdefer o.deinit();
    const a = o.arena.allocator();
    var tee: Tee = .{ .a = a, .out = out };
    const sink = tee.sink();
    var steps: std.ArrayList(Step) = .empty;
    var gens: std.ArrayList(Gen) = .empty;
    var ids: []const u32 = turn.prompt;
    var n: usize = 0;
    while (true) : (n += 1) {
        const last = n + 1 >= env.max_steps;
        const choice: Choice = if (last) .none else if (n == 0) .request else .auto;
        const r = env.gen.step(env.gen.ctx, a, ids, choice, sink) catch |e| {
            // a later step past the context ends the turn with what it has
            if (n > 0 and (e == error.ContextTooLong or e == error.ContextTooLargeForMemory)) break;
            return e;
        };
        try gens.append(a, .{ .prompt = ids.len, .reused = r.reused, .produced = r.ids.len });
        const history = try std.mem.concat(a, u32, &.{ ids, r.ids });
        o.ids = history;
        o.truncated = r.truncated;
        if (r.truncated or r.calls.len == 0 or last) break;

        var builtin: std.ArrayList(tool_call.Parsed) = .empty;
        var client: std.ArrayList(Call) = .empty;
        for (r.calls) |raw| {
            const p = try tool_call.parse(a, raw, turn.tools);
            if (env.reg.find(p.name) != null) try builtin.append(a, p) else try client.append(a, .{ .name = p.name, .arguments = p.arguments });
        }
        if (client.items.len > 0) { // the client's tools: back to it (built-ins beside them wait)
            for (client.items) |c| try out.send(.{ .client_call = .{ .name = c.name, .arguments = c.arguments } });
            o.client_calls = client.items;
            break;
        }
        var segs: std.ArrayList(Seg) = .empty;
        try segs.append(a, .{ .text = "<|im_end|>\n", .special = true });
        for (builtin.items) |p| {
            const s = try callOne(a, env, turn, p, sink);
            try steps.append(a, s.step);
            try segs.append(a, .{ .text = "<|im_start|>tool\n", .special = true });
            try segs.append(a, .{ .text = s.text, .special = false });
            try segs.append(a, .{ .text = "\n<|im_end|>\n", .special = true });
        }
        try segs.append(a, .{ .text = if (turn.thinking) "<|im_start|>assistant\n<think>" else "<|im_start|>assistant\n<think></think>", .special = true });
        const tail = try env.tok.encodeSegments(a, segs.items);
        ids = try std.mem.concat(a, u32, &.{ history, tail });
    }
    o.content = tee.content.items;
    o.reasoning = tee.reasoning.items;
    o.steps = steps.items;
    o.gens = gens.items;
    return o;
}

const Seg = struct { text: []const u8, special: bool };

fn nowMs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1000 + @as(u64, @intCast(ts.nsec)) / 1_000_000;
}

/// Approve (manual mode), run, report one built-in call; its text for the model.
fn callOne(a: std.mem.Allocator, env: Env, turn: Turn, p: tool_call.Parsed, sink: Sink) !struct { step: Step, text: []const u8 } {
    const t = env.reg.find(p.name).?;
    var idb: [24]u8 = undefined;
    const id = try a.dupe(u8, approvals.nextId(&idb));
    const args: Value = std.json.parseFromSliceLeaky(Value, a, p.arguments, .{}) catch .{ .object = .empty };
    const obj = if (args == .object) args.object else std.json.ObjectMap.empty;
    var step: Step = .{ .id = id, .name = t.name, .args = args, .ok = false, .summary = "", .ms = 0, .preview = "" };

    if (env.mode == .manual and !approvals.alwaysAllowed(t.name)) {
        try sink.send(.{ .zinc = try std.json.Stringify.valueAlloc(a, .{ .type = "tool_approval", .id = id, .name = t.name, .args = args, .conversation = turn.conversation }, .{}) });
        const d = try approvals.wait(id, turn.conversation, t.name, env.approval_timeout_ms, sink.ctx, sink.tick);
        if (d == .deny) {
            step.summary = "Denied";
            try sendEnd(a, sink, step);
            return .{ .step = step, .text = "The user denied this tool call." };
        }
    }
    const subject = tool.str(obj, t.subject) orelse "";
    const start = if (subject.len > 0) try std.fmt.allocPrint(a, "{s} \u{201c}{s}\u{201d}", .{ t.verb, subject }) else t.verb;
    try sink.send(.{ .zinc = try std.json.Stringify.valueAlloc(a, .{ .type = "tool_start", .id = id, .name = t.name, .args = args, .summary = start }, .{}) });
    const t0 = nowMs();
    var ctx: tool.Ctx = .{ .arena = a, .env = env.tenv, .conversation = turn.conversation };
    const res: tool.Result = t.call(t, &ctx, obj) catch |e| .{ .ok = false, .text = try std.fmt.allocPrint(a, "error: {s}", .{@errorName(e)}), .summary = @errorName(e) };
    const text = try tool.clip(a, res.text, env.tenv.max_result);
    step.ok = res.ok;
    step.summary = res.summary;
    step.ms = nowMs() - t0;
    step.preview = try tool.clip(a, text, 300);
    step.sources = res.sources;
    step.files = res.files;
    try sendEnd(a, sink, step);
    return .{ .step = step, .text = text };
}

fn sendEnd(a: std.mem.Allocator, sink: Sink, s: Step) !void {
    try sink.send(.{ .zinc = try std.json.Stringify.valueAlloc(a, .{ .type = "tool_end", .id = s.id, .ok = s.ok, .summary = s.summary, .ms = s.ms, .preview = s.preview, .sources = s.sources, .files = s.files }, .{}) });
}

test {
    _ = @import("loop_test.zig");
}
