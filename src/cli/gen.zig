const std = @import("std");
const qwen4 = @import("../qwen4/model.zig");
const diag = @import("../qwen4/diag.zig");
const bpe = @import("../tok/bpe.zig");
const sampler = @import("../tok/sampler.zig");
const chat = @import("../tok/chat.zig");
const ascii = @import("../tok/ascii.zig");
const wizard = @import("wizard.zig");
const pyjson = @import("../tok/pyjson.zig");
const gpu_opt = @import("gpu_opt.zig");
const load = @import("load.zig");

fn seconds(io: std.Io, since: std.Io.Timestamp) f64 {
    const ns = since.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
    return @as(f64, @floatFromInt(ns)) / 1e9;
}

fn readFirst(io: std.Io, alloc: std.mem.Allocator, dir: []const u8, names: []const []const u8) ![]u8 {
    for (names) |n| {
        const path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ dir, n });
        if (std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(256 * 1024 * 1024))) |raw| return raw else |_| {}
    }
    return error.FileNotFound;
}

/// `q4z gen --model <dir> (--prompt <raw text> | --user <chat message>) [--max-tokens N] [--ascii-only | --no-ascii-only] [--ascii-output]`
/// Greedy completion straight from the original safetensors weights.
pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var dir: ?[]const u8 = null;
    var prompt: []const u8 = "The capital of France is";
    var max_tokens: usize = 32;
    var user: ?[]const u8 = null;
    var threads: usize = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    const home = std.mem.span(std.c.getenv("HOME") orelse "/tmp");
    var ascii_only = wizard.loadDeviceConfig(io, home).ascii_only;
    var gpu_spec: gpu_opt.Spec = .{};
    var experts: ?[]const u8 = null;
    var ascii_output = false;
    var i: usize = 0;
    while (i < args.len) {
        if (std.mem.eql(u8, args[i], "--ascii-output")) {
            ascii_output = true;
            i += 1;
            continue;
        }
        if (std.mem.eql(u8, args[i], "--ascii-only")) {
            ascii_only = true;
            i += 1;
            continue;
        }
        if (std.mem.eql(u8, args[i], "--no-ascii-only")) {
            ascii_only = false;
            i += 1;
            continue;
        }
        if (i + 1 >= args.len) return 1;
        if (std.mem.eql(u8, args[i], "--model")) dir = args[i + 1] else if (std.mem.eql(u8, args[i], "--user")) user = args[i + 1] else if (std.mem.eql(u8, args[i], "--prompt")) prompt = args[i + 1] else if (std.mem.eql(u8, args[i], "--prompt-file")) prompt = try std.Io.Dir.cwd().readFileAlloc(io, args[i + 1], arena, .limited(16 * 1024 * 1024)) else if (std.mem.eql(u8, args[i], "--max-tokens")) max_tokens = try std.fmt.parseInt(usize, args[i + 1], 10) else if (std.mem.eql(u8, args[i], "--threads")) threads = @max(1, try std.fmt.parseInt(usize, args[i + 1], 10)) else if (std.mem.eql(u8, args[i], "--gpu")) gpu_spec = gpu_opt.Spec.parse(args[i + 1]) orelse return 1 else if (std.mem.eql(u8, args[i], "--experts")) experts = args[i + 1] else return 1;
        i += 2;
    }
    const model_dir = dir orelse {
        try out.print("usage: q4z gen --model <dir with config.json + *.safetensors> (--prompt RAW | --user MESSAGE) [--max-tokens N] [--ascii-only | --no-ascii-only] [--threads N] [--ascii-output] [--gpu auto|off|N] [--experts FILE|none]\n", .{});
        try out.flush();
        return 1;
    };

    var ckpt = try qwen4.Checkpoint.openDir(io, gpa, model_dir);
    defer ckpt.deinit();
    const cfg_json = try readFirst(io, arena, model_dir, &.{"config.json"});
    var model = qwen4.Model.init(gpa, &ckpt, cfg_json) catch |err| {
        try out.print("q4z gen: cannot load model: {s} ({s})\n", .{ @errorName(err), diag.last });
        try out.flush();
        return 4;
    };
    defer model.deinit();
    if (load.expertsPath(io, arena, experts)) |path| load.experts(io, &ckpt, &model, path, out) catch return 4;
    var st = try qwen4.State.init(gpa, &model);
    defer st.deinit();
    const pool = try qwen4.Pool.create(gpa, io, threads);
    defer pool.destroy();
    st.pool = pool;
    st.prefetch = true;
    const gpu = gpu_opt.setup(gpa, &model, gpu_spec, out) catch return 4;
    defer if (gpu) |g| g.deinit();
    st.gpu = gpu;
    model.preload(gpu);

    const tok_json = try readFirst(io, arena, model_dir, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" });
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
    const output = if (ascii_output) blk: {
        const allowed = try tok.asciiOutputIds(arena, model.cfg.vocab_size, model.cfg.eos_token_id);
        break :blk try qwen4.RestrictedOutput.init(arena, allowed);
    } else null;
    const ids = if (user) |text| blk: {
        var body: std.ArrayList(u8) = .empty;
        try body.appendSlice(arena, "{\"messages\":[{\"role\":\"user\",\"content\":");
        // Filter before JSON parsing so malformed UTF-8 in CLI input is safe.
        try pyjson.string(arena, &body, if (ascii_only) try ascii.filter(arena, text) else text);
        try body.appendSlice(arena, "}]}");
        const p = try chat.encode(arena, .openai, body.items, .{});
        prompt = try p.text(arena);
        break :blk try tok.encodeSegments(arena, p.segments);
    } else if (ascii_only) try tok.encodeAscii(arena, prompt) else try tok.encode(arena, prompt);
    if (ids.len == 0) return 1;
    const im_end = tok.special_to_id.get("<|im_end|>");

    try out.print("{d} layers, {d} prompt tokens", .{ model.cfg.numLayers(), ids.len });
    if (ids.len <= 64) for (ids) |id| try out.print(" {d}", .{id});
    try out.writeAll("\n");
    if (prompt.len <= 400) try out.writeAll(prompt);
    try out.flush();

    var t = std.Io.Timestamp.now(io, .awake);
    var logits = (try model.prefill(&st, ids, true, output)).?;
    const prefill_s = seconds(io, t);
    const gpu_prefill: u64 = if (st.gpu) |g| g.busy_ns else 0;
    const exp_prefill = st.expert_ns;
    const s9 = 1e9;
    try out.print("prefill breakdown: MoE {d:.1}s (routed experts {d:.1}s), hyper-connections {d:.1}s, attention {d:.1}s, GDN {d:.1}s, PLE {d:.1}s\n", .{
        @as(f64, @floatFromInt(st.prof.moe)) / s9,   @as(f64, @floatFromInt(st.expert_ns)) / s9,
        @as(f64, @floatFromInt(st.prof.hyper)) / s9, @as(f64, @floatFromInt(st.prof.attn)) / s9,
        @as(f64, @floatFromInt(st.prof.gdn)) / s9,   @as(f64, @floatFromInt(st.prof.ple)) / s9,
    });

    t = std.Io.Timestamp.now(io, .awake);
    var produced: usize = 0;
    var text: std.ArrayList(u8) = .empty;
    while (produced < max_tokens) : (produced += 1) {
        const index = sampler.argmax(logits);
        const next = if (output) |o| o.ids[index] else index;
        if (next == model.cfg.eos_token_id or (im_end != null and next == im_end.?)) break;
        text.clearRetainingCapacity();
        try tok.appendDecodedToken(arena, &text, next);
        try out.writeAll(text.items);
        try out.flush();
        logits = (try model.stepWithOutput(&st, next, true, output)).?;
    }
    const gen_s = seconds(io, t);
    try out.print("\n\nprefill {d} tok in {d:.1}s ({d:.2} tok/s), generated {d} tok in {d:.1}s ({d:.2} tok/s)\n", .{
        ids.len,  prefill_s, @as(f64, @floatFromInt(ids.len)) / prefill_s,
        produced, gen_s,     @as(f64, @floatFromInt(produced)) / @max(gen_s, 1e-9),
    });
    if (st.gpu) |g| try out.print("time in GPU calls: prefill {d:.1}s, generation {d:.1}s ({d} launches in {d} round trips)\n", .{
        @as(f64, @floatFromInt(gpu_prefill)) / 1e9, @as(f64, @floatFromInt(g.busy_ns - gpu_prefill)) / 1e9, g.launches, g.trips,
    });
    try out.print("time in routed experts during generation: {d:.1}s\n", .{@as(f64, @floatFromInt(st.expert_ns - exp_prefill)) / 1e9});
    try out.flush();
    return 0;
}
