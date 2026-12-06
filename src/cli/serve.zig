const std = @import("std");
const qwen4 = @import("../qwen4/model.zig");
const bpe = @import("../tok/bpe.zig");
const http = @import("../server/http.zig");
const sampler = @import("../tok/sampler.zig");
const config = @import("../config.zig");

fn readFirst(io: std.Io, alloc: std.mem.Allocator, dir: []const u8, names: []const []const u8) ?[]u8 {
    for (names) |n| {
        const path = std.fmt.allocPrint(alloc, "{s}/{s}", .{ dir, n }) catch return null;
        if (std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(256 * 1024 * 1024))) |raw| return raw else |_| {}
    }
    return null;
}

/// Sampling defaults from the checkpoint's generation_config.json.
fn sampleDefaults(alloc: std.mem.Allocator, json: ?[]const u8) sampler.SampleParams {
    var p: sampler.SampleParams = .{ .temperature = 1.0, .top_p = 0.95, .top_k = 20 };
    const parsed = std.json.parseFromSlice(std.json.Value, alloc, json orelse return p, .{}) catch return p;
    if (parsed.value != .object) return p;
    const o = parsed.value.object;
    if (o.get("temperature")) |v| switch (v) {
        .float => |f| p.temperature = @floatCast(f),
        .integer => |i| p.temperature = @floatFromInt(i),
        else => {},
    };
    if (o.get("top_p")) |v| if (v == .float) {
        p.top_p = @floatCast(v.float);
    };
    if (o.get("top_k")) |v| if (v == .integer and v.integer >= 0) {
        p.top_k = @intCast(v.integer);
    };
    return p;
}

/// `q4z serve --model <hf snapshot dir> [--port N] [--threads N] [--ctx N]`
pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    const usage = @backingInt(config.ExitCode.usage);
    var dir: ?[]const u8 = null;
    var port: u16 = 8080;
    var threads: usize = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    var ctx: usize = 32768;
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        const v = args[i + 1];
        if (std.mem.eql(u8, args[i], "--model")) dir = v else if (std.mem.eql(u8, args[i], "--port")) port = std.fmt.parseInt(u16, v, 10) catch return usage else if (std.mem.eql(u8, args[i], "--threads")) threads = @max(1, std.fmt.parseInt(usize, v, 10) catch return usage) else if (std.mem.eql(u8, args[i], "--ctx")) ctx = std.fmt.parseInt(usize, v, 10) catch return usage else return usage;
    }
    const model_dir = dir orelse {
        try err.print("usage: q4z serve --model <dir with config.json, *.safetensors, tokenizer.json> [--port N] [--threads N] [--ctx N]\n", .{});
        try err.flush();
        return usage;
    };

    var ckpt = qwen4.Checkpoint.openDir(io, gpa, model_dir) catch |e| {
        try err.print("q4z serve: cannot open checkpoint in '{s}' ({s})\n", .{ model_dir, @errorName(e) });
        try err.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    };
    defer ckpt.deinit();
    const cfg_json = readFirst(io, arena, model_dir, &.{"config.json"}) orelse return @backingInt(config.ExitCode.pack_invalid);
    var model = qwen4.Model.init(gpa, &ckpt, cfg_json) catch |e| {
        try err.print("q4z serve: cannot load model: {s} ({s})\n", .{ @errorName(e), qwen4.diag.last });
        try err.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    };
    defer model.deinit();
    model.preload();

    const tok_json = readFirst(io, arena, model_dir, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse {
        try err.print("q4z serve: no tokenizer.json in '{s}'\n", .{model_dir});
        try err.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    };
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);

    const pool = try qwen4.Pool.create(gpa, io, threads);
    defer pool.destroy();
    var session = try qwen4.Session.init(gpa, &model, pool);
    defer session.deinit();
    session.max_context = ctx;

    try out.print("q4z serve: {d} layers from {s}, {d} threads, context {d}\n", .{ model.cfg.numLayers(), model_dir, threads, ctx });
    try http.serve(arena, .{
        .port = port,
        .model_path = model_dir,
        .tensors_loaded = ckpt.map.count(),
        .loaded_model = &session,
        .tokenizer = &tok,
        .default_sample = sampleDefaults(arena, readFirst(io, arena, model_dir, &.{"generation_config.json"})),
    }, out);
    return 0;
}
