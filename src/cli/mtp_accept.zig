const std = @import("std");
const engine = @import("../engine/model.zig");
const Mtp = engine.Mtp;
const load = @import("load.zig");
const bpe = @import("../tok/bpe.zig");

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    var dir: ?[]const u8 = null;
    var mtp_path: ?[]const u8 = null;
    var text_path: ?[]const u8 = null;
    var limit: ?usize = null;
    if (args.len != 8) return usage(err);
    var i: usize = 0;
    while (i < args.len) : (i += 2) {
        const flag = args[i];
        const value = args[i + 1];
        if (std.mem.eql(u8, flag, "--model")) {
            dir = value;
        } else if (std.mem.eql(u8, flag, "--mtp")) {
            mtp_path = value;
        } else if (std.mem.eql(u8, flag, "--text")) {
            text_path = value;
        } else if (std.mem.eql(u8, flag, "--tokens")) {
            limit = std.fmt.parseInt(usize, value, 10) catch return usage(err);
        } else return usage(err);
    }
    const model_dir = dir orelse return usage(err);
    const mtp_file = mtp_path orelse return usage(err);
    const text_file = text_path orelse return usage(err);
    const token_limit = limit orelse return usage(err);
    if (token_limit < 3) return usage(err);

    const tok_json = load.readFirst(io, arena, model_dir, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse {
        try err.print("zinc mtp-accept: no tokenizer.json in '{s}'\n", .{model_dir});
        try err.flush();
        return 4;
    };
    var tokenizer = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, text_file, arena, .limited(64 << 20));
    const ids = try tokenizer.encode(arena, text);
    const tokens = ids[0..@min(token_limit, ids.len)];
    if (tokens.len < 3) {
        try err.writeAll("zinc mtp-accept: the text must encode to at least 3 tokens\n");
        try err.flush();
        return 4;
    }

    var checkpoint: engine.Checkpoint = undefined;
    var model = load.model(io, gpa, arena, model_dir, &checkpoint, err) catch {
        try err.flush();
        return 4;
    };
    defer checkpoint.deinit();
    defer model.deinit();
    load.needRaw(&checkpoint, "mtp-accept", err) catch {
        try err.flush();
        return 4;
    };
    var mtp_checkpoint = engine.Checkpoint.init(gpa);
    defer mtp_checkpoint.deinit();
    try mtp_checkpoint.addFile(io, mtp_file);
    var mtp = try Mtp.init(gpa, &model, &mtp_checkpoint);
    defer mtp.deinit();
    var state = try engine.State.init(gpa, &model);
    defer state.deinit();
    const pool = try engine.Pool.create(gpa, io, @max(1, (std.Thread.getCpuCount() catch 2) / 2));
    defer pool.destroy();
    state.pool = pool;
    mtp.setPool(pool);

    var depth1_hits: usize = 0;
    var depth2_trials: usize = 0;
    var depth2_hits: usize = 0;
    for (0..tokens.len - 2) |t| {
        _ = try model.step(&state, tokens[t], false);
        const first = try mtp.draftNext(state.streams, tokens[t + 1], t);
        if (first != tokens[t + 2]) continue;
        depth1_hits += 1;
        if (t + 3 >= tokens.len) continue;
        depth2_trials += 1;
        const second = try mtp.draftNext(mtp.hidden(), first, t + 1);
        if (second == tokens[t + 3]) depth2_hits += 1;
        try mtp.truncate(t + 1);
    }

    try printRate(out, "depth 1 top-1", depth1_hits, tokens.len - 2);
    try printRate(out, "depth 2 chained top-1", depth2_hits, tokens.len - 3);
    try printRate(out, "depth 2 top-1 given a depth 1 hit", depth2_hits, depth2_trials);
    try out.flush();
    return 0;
}

fn printRate(out: *std.Io.Writer, label: []const u8, hits: usize, trials: usize) !void {
    if (trials == 0) {
        try out.print("{s}: n/a (0 trials)\n", .{label});
        return;
    }
    const percent = 100 * @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(trials));
    try out.print("{s}: {d:.2}% ({d}/{d})\n", .{ label, percent, hits, trials });
}

fn usage(err: *std.Io.Writer) !u8 {
    try err.writeAll("usage: zinc mtp-accept --model DIR --mtp FILE --text FILE --tokens N\n");
    try err.flush();
    return 1;
}
