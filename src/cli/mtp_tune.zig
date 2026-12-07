//! `zn mtp-tune`: fit the MTP head to the checkpoint it drafts for (self-distillation).
//! Collection runs the main model with its experts; training runs after it is unloaded.
const std = @import("std");
const engine = @import("../engine/model.zig");
const load = @import("load.zig");
const gpu_opt = @import("gpu_opt.zig");
const bpe = @import("../tok/bpe.zig");
const data = @import("../train/data.zig");
const head = @import("../train/head.zig");
const tune = @import("../train/tune.zig");
const write = @import("../train/write.zig");

const usage =
    \\usage: zn mtp-tune --model DIR --mtp FILE --out FILE [--text FILE] [--data FILE]
    \\                   [--steps N] [--lr X] [--lora R] [--window N] [--topk K] [--tokens N]
    \\                   [--experts FILE|none] [--threads N] [--gpu auto|off|N] [--collect-only]
    \\  --text: first run the main model (its experts, the GPU) over FILE in windows of N
    \\  positions (default 512, at most the indexer budget) and store the head's inputs and the
    \\  main model's top-K next-next-token log-probabilities (default 64) in --data (default
    \\  OUT.data, ~16.5 KB a position); then unload it. Without --text, train on --data.
    \\  Training: AdamW on the fusion projections and norms (+ rank-R LoRA on attention and the
    \\  shared expert; default 0), --steps windows (default 1000), --lr (default 5e-5).
    \\  Writes the tuned head in the --mtp file's layout (adapters merged) to --out.
    \\
;

const Opts = struct {
    model: ?[]const u8 = null,
    mtp: ?[]const u8 = null,
    out: ?[]const u8 = null,
    text: ?[]const u8 = null,
    data: ?[]const u8 = null,
    experts: ?[]const u8 = null,
    window: usize = 512,
    topk: usize = 64,
    tokens: usize = std.math.maxInt(usize),
    rank: usize = 0,
    threads: usize = 0,
    collect_only: bool = false,
    gpu: gpu_opt.Spec = .{},
    t: tune.Opts = .{},
};

fn parse(args: []const []const u8) ?Opts {
    var o: Opts = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--collect-only")) {
            o.collect_only = true;
            continue;
        }
        if (i + 1 >= args.len) return null;
        i += 1;
        const v = args[i];
        const int = struct {
            fn f(s: []const u8) ?usize {
                return std.fmt.parseInt(usize, s, 10) catch null;
            }
        }.f;
        if (std.mem.eql(u8, a, "--model")) o.model = v else if (std.mem.eql(u8, a, "--mtp")) o.mtp = v else if (std.mem.eql(u8, a, "--out")) o.out = v else if (std.mem.eql(u8, a, "--text")) o.text = v else if (std.mem.eql(u8, a, "--data")) o.data = v else if (std.mem.eql(u8, a, "--experts")) o.experts = v else if (std.mem.eql(u8, a, "--steps")) {
            o.t.steps = int(v) orelse return null;
        } else if (std.mem.eql(u8, a, "--lr")) {
            o.t.lr = std.fmt.parseFloat(f32, v) catch return null;
        } else if (std.mem.eql(u8, a, "--lora")) {
            o.rank = int(v) orelse return null;
        } else if (std.mem.eql(u8, a, "--window")) {
            o.window = int(v) orelse return null;
        } else if (std.mem.eql(u8, a, "--topk")) {
            o.topk = int(v) orelse return null;
        } else if (std.mem.eql(u8, a, "--tokens")) {
            o.tokens = int(v) orelse return null;
        } else if (std.mem.eql(u8, a, "--threads")) {
            o.threads = int(v) orelse return null;
        } else if (std.mem.eql(u8, a, "--gpu")) {
            o.gpu = gpu_opt.Spec.parse(v) orelse return null;
        } else return null;
    }
    if (o.model == null or o.out == null or (o.mtp == null and !o.collect_only)) return null;
    if (o.window < 2 or o.topk == 0 or o.topk > 256) return null;
    return o;
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var o = parse(args) orelse {
        try out.writeAll(usage);
        try out.flush();
        return 1;
    };
    const dpath = o.data orelse try std.fmt.allocPrint(arena, "{s}.data", .{o.out.?});
    if (o.threads == 0) o.threads = std.Thread.getCpuCount() catch 4;
    const pool = try engine.Pool.create(gpa, io, o.threads);
    defer pool.destroy();
    if (o.text) |t| collect(io, gpa, arena, o, t, dpath, pool, out) catch |e| {
        try out.print("zn mtp-tune: collection failed ({s})\n", .{@errorName(e)});
        try out.flush();
        return 4;
    };
    if (o.collect_only) return 0;
    train(io, gpa, arena, o, dpath, pool, out) catch |e| {
        try out.print("zn mtp-tune: training failed ({s} {s})\n", .{ @errorName(e), engine.diag.last });
        try out.flush();
        return 4;
    };
    return 0;
}

fn collect(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, o: Opts, text_path: []const u8, dpath: []const u8, pool: *engine.Pool, out: *std.Io.Writer) !void {
    var ckpt: engine.Checkpoint = undefined;
    var model = try load.model(io, gpa, arena, o.model.?, &ckpt, out);
    defer ckpt.deinit();
    defer model.deinit();
    if (o.window > model.cfg.idx_budget) {
        try out.print("zn mtp-tune: --window is at most the indexer budget ({d})\n", .{model.cfg.idx_budget});
        return error.WindowTooLong;
    }
    _ = try load.useExperts(io, arena, &ckpt, &model, o.experts, out);
    const tok_json = load.modelFile(io, arena, o.model.?, &ckpt, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse return error.NoTokenizer;
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, text_path, arena, .limited(256 << 20));
    const ids = try tok.encode(arena, text);
    const use = ids[0..@min(ids.len, o.tokens)];
    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    st.pool = pool;
    st.prefetch = true;
    const gpu = try gpu_opt.setup(gpa, &model, o.gpu, out);
    defer if (gpu) |g| g.deinit();
    st.gpu = gpu; // no device step: collection reads every position's streams
    const f = try std.Io.Dir.cwd().createFile(io, dpath, .{ .truncate = true });
    defer f.close(io);
    var buf: [1 << 16]u8 = undefined;
    var fw = f.writer(io, &buf);
    try out.print("zn mtp-tune: {d} tokens -> {d} windows of {d} into '{s}'\n", .{ use.len, use.len / (o.window + 1), o.window, dpath });
    try out.flush();
    _ = try data.collect(gpa, &model, &st, use, o.window, o.topk, &fw.interface, out);
    try out.writeAll("\n");
}

fn train(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, o: Opts, dpath: []const u8, pool: *engine.Pool, out: *std.Io.Writer) !void {
    // only lm_head and the embedding are read from the main model: no experts, no GPU
    var ckpt: engine.Checkpoint = undefined;
    var model = try load.model(io, gpa, arena, o.model.?, &ckpt, out);
    defer ckpt.deinit();
    defer model.deinit();
    var mck = engine.Checkpoint.init(gpa);
    defer mck.deinit();
    try mck.addFile(io, o.mtp.?);
    var mtp = try engine.Mtp.init(gpa, &model, &mck);
    defer mtp.deinit();
    var rd = try data.Reader.open(io, arena, dpath);
    defer rd.close();
    var net = try head.Net.init(gpa, &mtp, o.rank, o.t.seed);
    defer net.deinit();
    const r = try tune.train(gpa, pool, &net, &rd, o.t, out);
    try write.write(io, gpa, &net, o.mtp.?, o.out.?);
    try out.print("zn mtp-tune: held-out KL {d:.4} -> {d:.4}, top-1 agreement {d:.2}% -> {d:.2}%; wrote '{s}'\n", .{ r.before.loss, r.after.loss, 100 * r.before.agree, 100 * r.after.agree, o.out.? });
    try out.flush();
}
