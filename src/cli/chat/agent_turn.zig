//! `zn chat`'s own tool loop for headless mode (docs/29, harness-only): the same engine
//! generation as turn.zig, driven through tools/loop.zig with zn's built-ins (and the
//! user's MCP servers) gated by `--allowed-tools`. The session's own prefix reuse and
//! marks apply as in an interactive chat; /v1 turns never come here.
const std = @import("std");
const engine = @import("../../engine/model.zig");
const chat_mod = @import("../../tok/chat.zig");
const sd = @import("../../tok/stream_decoder.zig");
const think_budget = @import("../../engine/think_budget.zig");
const think_level = @import("../../tok/think_level.zig");
const bpe = @import("../../tok/bpe.zig");
const grammar_req = @import("../../tok/grammar_req.zig");
const loop = @import("../../tools/loop.zig");
const tools_mod = @import("../../tools/tools.zig");
const guard = @import("../../tools/guard.zig");
const conv_mod = @import("convo.zig");
const turn = @import("turn.zig");
const files_mod = @import("../../tools/files.zig");
const shutdown = @import("../../sys/shutdown.zig");

/// One finished step's figures, for --output-format json (the last step's).
pub const GenStats = struct {
    prompt: usize = 0,
    reused: usize = 0,
    tokens: usize = 0,
    prefill_ns: u64 = 0,
    decode_ns: u64 = 0,
    truncated: bool = false,
};

/// The agent turn: prompt ids and thinking flag, as chat.Encode gives them, plus the
/// tool definitions to offer (OpenAI shape, only the allowed ones).
pub const Prepared = struct {
    ids: []u32,
    thinking: bool,
    tools: []const std.json.Value,
};

pub const Agent = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    eng: *turn.Engine,
    /// The built-ins this process registered; only `allowed` ones are offered.
    reg: *const tools_mod.tool.Registry,
    /// null: every registered tool; else the names from --allowed-tools.
    allowed: ?[]const []const u8 = null,
    tenv: tools_mod.tool.Env,
    /// Grammar-constrained tool calls (valid JSON, known names), built per step from the
    /// offered tools; null vocab: a fresh trie per step.
    grammar_vocab: ?*const grammar_req.Vocab = null,
    /// Headless JSON events (or null): sink events for text, tool calls and results.
    events: ?*const fn (ctx: *anyopaque, ev: loop.Event) anyerror!void = null,
    events_ctx: *anyopaque = &.{},
    /// The stop hook for one-shot runs: true stops generation (Ctrl+C / timeout). Checked
    /// between tokens, after each prefill chunk, and between loop steps (after tool calls).
    stop_requested: ?*const fn (ctx: *anyopaque) bool = null,
    stop_ctx: *anyopaque = &.{},
    /// grpc-style outcome of the last turn, for stats and the exit code.
    last: GenStats = .{},

    pub fn wantStop(a: Agent) bool {
        const f = a.stop_requested orelse return false;
        return f(a.stop_ctx);
    }

    pub fn allowedName(a: Agent, name: []const u8) bool {
        const list = a.allowed orelse return true;
        for (list) |n| if (std.mem.eql(u8, n, name)) return true;
        return false;
    }

    /// The prompt ids for `convo` with `tools` offered (and the guard first, when tools
    /// are on: docs/29). The caller owns the arena the ids live in.
    pub fn prepare(a: Agent, arena: std.mem.Allocator, convo: *const conv_mod.Convo, tools: []const std.json.Value) !Prepared {
        var root = try std.json.parseFromSliceLeaky(std.json.Value, arena, try convo.toJson(arena), .{});
        if (root != .object) return error.InvalidRequest;
        if (tools.len > 0) {
            try root.object.put(arena, "tools", .{ .array = std.json.Array.fromOwnedSlice(arena, try arena.dupe(std.json.Value, tools)) });
            try guard.inject(arena, &root.object);
        }
        const body = try std.json.Stringify.valueAlloc(arena, root, .{});
        const p = try chat_mod.encode(arena, .openai, body, .{ .ascii_only = a.eng.ascii_only, .stable_effort = true });
        var ids = try a.eng.tok.encodeSegments(arena, p.segments);
        const images = try a.eng.expandImages(arena, &ids, p.images);
        // the images ride along in `last_images`, keyed to this prompt for later steps
        const duped = try a.gpa.dupe(@import("../../engine/session.zig").Image, images);
        a.eng.last_images = duped;
        if (images.len > 0) a.eng.last_thinking = p.effort != .off;
        return .{ .ids = ids, .thinking = p.effort != .off, .tools = tools };
    }

    /// Run the tool loop once over `convo` (which ends with a user message): text and
    /// reasoning stream to `sink`, built-in calls run here. `conv_id` names the
    /// workspace; the reply's text is appended to `convo` by the caller.
    pub fn run(a: *Agent, convo: *conv_mod.Convo, sink: loop.Sink) !loop.Outcome {
        return a.runMax(convo, sink, 0);
    }

    /// `max_steps` 0: the registry's default (8).
    pub fn runMax(a: *Agent, convo: *conv_mod.Convo, sink: loop.Sink, max_steps: usize) !loop.Outcome {
        var arena_state = std.heap.ArenaAllocator.init(a.gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const offered_tools = try a.offered(arena);
        const prep = try a.prepare(arena, convo, offered_tools);
        // the offered values, in the shape loop.runInto wants
        const tools_val: std.json.Value = .{ .array = std.json.Array.fromOwnedSlice(arena, try arena.dupe(std.json.Value, offered_tools)) };
        var gen: Gen = .{ .a = a, .run_arena = arena, .tools = offered_tools, .thinking = prep.thinking };
        // the generation's own token budget: the thinking cap, then the answer cap
        const last = convo.last();
        gen.cap = if (prep.thinking) think_level.budget(convo.think, if (last) |m| m.content else "") else null;
        gen.seed = a.eng.seed;
        const env: loop.Env = .{
            .tok = a.eng.tok,
            .gen = .{ .ctx = &gen, .step = Gen.step },
            .reg = a.reg,
            .tenv = &a.tenv,
            .mode = .auto,
            .max_steps = if (max_steps > 0) max_steps else 8,
        };
        const conv_id = try std.fmt.allocPrint(arena, "chat-{x:0>12}", .{convNonce()});
        var o: loop.Outcome = .{ .arena = .init(a.gpa) };
        errdefer o.deinit();
        try loop.runInto(&o, env, .{ .prompt = prep.ids, .thinking = prep.thinking, .tools = tools_val, .conversation = conv_id }, sink);
        // stats from the last generation
        if (o.gens.len > 0) {
            const g = o.gens[o.gens.len - 1];
            a.last = .{ .prompt = g.prompt, .reused = g.reused, .tokens = g.produced, .prefill_ns = g.prompt_ns, .decode_ns = g.work_ns, .truncated = o.truncated };
        }
        return o;
    }

    /// The tools this turn offers: registered, allowed, in registration order.
    pub fn offered(a: Agent, arena: std.mem.Allocator) ![]std.json.Value {
        const all = try a.reg.values(arena);
        var list: std.ArrayList(std.json.Value) = .empty;
        for (all, a.reg.list.items) |v, t| if (a.allowedName(t.name)) try list.append(arena, v);
        return list.items;
    }
};

/// Random hex for a workspace id (the loop's own ids are the server's, conv_store.newId).
fn convNonce() u64 {
    var b: [8]u8 = undefined;
    std.Io.Threaded.global_single_threaded.io().random(&b);
    return std.mem.readInt(u64, &b, .little);
}

/// One generation on the local session (agent.zig's Gen.step, for the local engine):
/// the marks and prefix reuse of turn.zig, with a tool grammar when tools are on.
const Gen = struct {
    a: *Agent,
    run_arena: std.mem.Allocator,
    tools: []const std.json.Value,
    thinking: bool,
    cap: ?usize = null,
    seed: ?u64 = null,
    n: u64 = 0,

    fn step(ctx: *anyopaque, arena: std.mem.Allocator, prompt: []const u32, choice: loop.Choice, sink: loop.Sink) anyerror!loop.StepOut {
        const g: *Gen = @ptrCast(@alignCast(ctx));
        // timeout (or Ctrl+C) between steps -- e.g. after a tool call just ran: stop
        // before generating anything more; the partial reply stands (loop breaks on no calls)
        if (g.a.wantStop()) return .{ .ids = &.{}, .calls = &.{}, .truncated = true };
        const e = g.a.eng;
        const s = e.session;
        if (prompt.len >= s.max_context) return error.ContextTooLong;
        // the session's saved state, as turn.Engine.run does
        try e.rewind(prompt);
        const images = e.last_images;
        if (g.seed) |seed| s.prng = .init(seed +% g.n);
        g.n += 1;

        const im_end = e.tok.special_to_id.get("<|im_end|>");
        const answer = e.answerCap(prompt.len + (g.cap orelse 0));
        var budget = if (g.cap) |c| try think_budget.init(arena, e.tok, c, answer) else null;
        if (budget) |*b| s.think = b;
        defer s.think = null;
        const max = if (budget) |b| b.limit + b.bridge.len + 1 + answer else answer;
        const was = shutdown.active();
        shutdown.install() catch {};
        defer if (!was) shutdown.uninstall();
        // a headless stop (timeout / Ctrl+C) ends this step like a client leaving:
        // Live.wantStop reads it between tokens; the chunk hook covers a long prefill
        // the same way turn.zig's Gen does (its flag is read in onToken too).
        // grammar for the offered tools (valid JSON calls), as agent.zig does; choice
        // "none" (the loop's last step) still constrains the reply to plain text.
        var active: ?*grammar_req.Active = null;
        if (g.tools.len > 0 and e.session.constraint == null) {
            var root: std.json.ObjectMap = .empty;
            const tc: std.json.Value = .{ .string = if (choice == .none) "none" else "auto" };
            try root.put(arena, "tool_choice", tc);
            active = grammar_req.start(g.a.gpa, e.tok, g.a.grammar_vocab, e.session.model.cfg.vocab_size, .openai, root, g.tools, g.thinking, .{ im_end orelse e.session.model.cfg.eos_token_id, e.session.model.cfg.eos_token_id }) catch null;
        }
        if (active) |act| s.constraint = &act.c;
        defer if (active) |act| {
            s.constraint = null;
            act.deinit(g.a.gpa);
        };
        var usage: engine.Session.GenerationUsage = .{};
        const spec0 = s.spec_stats;
        s.generation_usage = &usage;
        defer s.generation_usage = null;
        var live: Live = .{ .g = g, .a = arena, .dec = .initWithThinking(arena, g.thinking), .sink = sink };
        defer live.dec.deinit();
        defer live.ids.deinit(g.a.gpa);
        defer live.out.deinit(g.a.gpa);
        defer live.think.deinit(g.a.gpa);
        s.images = images;
        // a long prefill stops between chunks too, not only between tokens (#4)
        const saved_hook = s.st.chunk_hook;
        s.st.chunk_hook = .{ .ctx = &live, .f = Live.onChunk };
        defer s.st.chunk_hook = saved_hook;
        const n = s.generateStream(arena, prompt, max, im_end, e.params, &live, Live.onToken) catch |err|
            if (err == error.ClientDisconnected and live.stopped) 0 else return err;
        _ = n;
        try live.dec.flush(&live, Live.onEvent);
        e.takeMark();
        const cut = s.truncated and !live.stopped;
        e.keepLast(if (cut) prompt else &.{}, live.ids.items, images, g.thinking);
        e.last_cap = g.cap orelse 0;
        e.last_thought = if (budget) |b| b.thought else 0;
        e.last = .{
            .prompt = prompt.len,
            .reused = s.reused_tokens,
            .tokens = live.ids.items.len,
            .prefill_ns = usage.prompt_ns,
            .decode_ns = usage.decodeNs(),
            .context = prompt.len + live.ids.items.len,
            .limit = s.max_context,
            .interrupted = live.stopped,
            .ttft_ns = usage.ttftNs() orelse 0,
            .drafted = s.spec_stats.drafted -| spec0.drafted,
            .accepted = s.spec_stats.accepted -| spec0.accepted,
            .truncated = cut,
            .thought = if (budget) |*b| b.thought else 0,
            .think_cut = if (budget) |*b| b.cut else false,
            .max = answer,
        };
        return .{
            .ids = live.ids.items,
            .calls = live.calls.items,
            .truncated = cut or live.dec.cut_tool,
            .reused = s.reused_tokens,
            .prompt_ns = usage.prompt_ns,
            .work_ns = usage.work_ns,
            .ttft_ns = usage.ttftNs(),
        };
    }
};

/// Streaming one generation: decode, split thinking/text/tool calls, forward to the sink.
const Live = struct {
    g: *Gen,
    a: std.mem.Allocator,
    dec: sd.StreamDecoder,
    sink: loop.Sink,
    ids: std.ArrayList(u32) = .empty,
    calls: std.ArrayList([]const u8) = .empty,
    out: std.ArrayList(u8) = .empty,
    think: std.ArrayList(u8) = .empty,
    stopped: bool = false,

    fn onToken(l: *Live, id: u32) !void {
        const e = l.g.a.eng;
        if (shutdown.requested() or l.wantStop()) {
            l.stopped = true;
            return error.StopSequence;
        }
        try l.ids.append(l.g.a.gpa, id);
        if (e.tok.special_to_id.get("</think>") == id) l.g.thinking = false;
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(l.g.a.gpa);
        try e.tok.appendDecodedToken(l.g.a.gpa, &buf, id);
        try l.dec.feed(buf.items, l, onEvent);
    }

    fn wantStop(l: *Live) bool {
        return l.g.a.wantStop();
    }

    /// After each prefill chunk: a timeout (or Ctrl+C) stops the prefill like a client leaving.
    fn onChunk(ctx: *anyopaque) anyerror!void {
        const l: *Live = @ptrCast(@alignCast(ctx));
        if (shutdown.requested() or l.wantStop()) {
            l.stopped = true;
            return error.ClientDisconnected;
        }
    }

    fn onEvent(l: *Live, ev: sd.Event) !void {
        switch (ev.kind) {
            .thinking => {
                try l.think.appendSlice(l.g.a.gpa, ev.data);
                try l.sink.send(.{ .reasoning = ev.data });
            },
            .text, .tool_call => {
                if (ev.kind == .tool_call) {
                    try l.calls.append(l.g.a.gpa, try l.g.a.gpa.dupe(u8, ev.data));
                } else {
                    try l.out.appendSlice(l.g.a.gpa, ev.data);
                    try l.sink.send(.{ .content = ev.data });
                }
            },
            .stop => {},
        }
    }
};

// The local engine's run for one step follows turn.zig's Engine.run shape (above).

test "allowed tools filter the registry" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var reg: tools_mod.tool.Registry = .{ .gpa = std.testing.allocator };
    defer reg.deinit();
    const T = struct {
        fn call(_: *const tools_mod.tool.Tool, _: *tools_mod.tool.Ctx, _: std.json.ObjectMap) anyerror!tools_mod.tool.Result {
            return .{ .text = "x" };
        }
    };
    try reg.add(.{ .name = "read_file", .description = "r", .schema = "{}", .call = T.call });
    try reg.add(.{ .name = "run_code", .description = "c", .schema = "{}", .call = T.call });
    // build a fake engine-free Agent just for the filter via a dummy session-free path:
    // allowedName does not touch the engine.
    var ag: Agent = .{ .gpa = a, .io = std.testing.io, .eng = undefined, .reg = &reg, .tenv = .{}, .allowed = &.{"run_code"} };
    try std.testing.expect(!ag.allowedName("read_file"));
    try std.testing.expect(ag.allowedName("run_code"));
    ag.allowed = null;
    try std.testing.expect(ag.allowedName("read_file"));
}
