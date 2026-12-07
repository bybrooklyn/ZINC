const std = @import("std");
const engine = @import("model.zig");
const probe = @import("sensitivity.zig");
const bpe = @import("../tok/bpe.zig");
const kld = @import("../cli/kld.zig");
const load = @import("../cli/load.zig");

const usage =
    \\usage: zinc sensitivity --model DIR --text FILE --out JSON
    \\  [--tokens 128] [--batch 32] [--threads 4] [--kl-budget 0.02]
    \\  [--shortlist 4] [--screen-error 0.20]
    \\  Runs on CPU. Repeat the same command to resume from JSON.
    \\  Shortlist is the maximum number of candidates per precision.
    \\
;

const Options = struct {
    tokens: usize = 128,
    batch: usize = 32,
    threads: usize = 4,
    kl_budget: f64 = 0.02,
    shortlist: usize = 4,
    screen_error: f64 = 0.20,

    fn valid(o: Options) bool {
        return o.tokens >= 2 and o.tokens <= 512 and o.batch >= 1 and o.batch <= 256 and
            o.threads >= 1 and o.threads <= 64 and o.shortlist > 0 and
            o.kl_budget >= 0 and o.kl_budget <= 0.05 and
            std.math.isFinite(o.screen_error) and o.screen_error > 0;
    }
};

const Candidate = struct {
    group: usize,
    precision: probe.Precision,
    relative_rms: f64,
    bytes_saved: usize,
    metrics: ?kld.Summary = null,
};

const Selection = struct {
    choices: []usize,
    bytes_saved: usize,
    predicted_kl: f64,
    predicted_ppl_ratio: f64,
    measured: kld.Summary,
    passed: bool,
};

const Progress = struct {
    version: u32 = 2,
    model_signature: u64,
    token_signature: u64,
    options: Options,
    names: []const []const u8,
    screens: []probe.Screen,
    screened_positions: usize = 0,
    shortlist: ?[]Candidate = null,
    selection: ?Selection = null,
};

const Journal = struct {
    io: std.Io,
    dir: std.Io.Dir,
    name: []const u8,
    progress: Progress,
    st: *engine.State,
    weights: *probe.Probe,
    out: *std.Io.Writer,
    started: std.Io.Timestamp,

    fn write(j: *Journal) !void {
        var file = try j.dir.createFileAtomic(j.io, j.name, .{ .replace = true });
        defer file.deinit(j.io);
        var buffer: [32768]u8 = undefined;
        var writer = file.file.writer(j.io, &buffer);
        try std.json.Stringify.value(j.progress, .{ .whitespace = .indent_2 }, &writer.interface);
        try writer.interface.writeByte('\n');
        try writer.interface.flush();
        try file.replace(j.io);
    }

    fn screenChunk(ctx: *anyopaque) anyerror!void {
        const j: *Journal = @ptrCast(@alignCast(ctx));
        if (j.weights.screening) {
            for (j.progress.screens) |s| {
                if (!std.math.isFinite(s.signal)) return error.NonFiniteProjection;
                for (s.errors) |e| if (!std.math.isFinite(e)) return error.NonFiniteProjection;
            }
            j.progress.screened_positions = j.st.pos;
            try j.write();
            try j.out.print("  {d}/{d} positions screened in {d:.1} s\n", .{ j.st.pos, j.progress.options.tokens - 1, seconds(j.io, j.started) });
            try j.out.flush();
        }
        j.weights.screening = j.st.pos >= j.progress.screened_positions;
    }
};

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var options: Options = .{};
    var model_dir: ?[]const u8 = null;
    var text_file: ?[]const u8 = null;
    var output: ?[]const u8 = null;
    if (args.len % 2 != 0) return help(out);
    var i: usize = 0;
    while (i < args.len) : (i += 2) {
        const flag = args[i];
        const value = args[i + 1];
        if (std.mem.eql(u8, flag, "--model")) {
            model_dir = value;
        } else if (std.mem.eql(u8, flag, "--text")) {
            text_file = value;
        } else if (std.mem.eql(u8, flag, "--out")) {
            output = value;
        } else {
            var known = false;
            inline for (.{
                .{ "--tokens", "tokens" },       .{ "--batch", "batch" },         .{ "--threads", "threads" },
                .{ "--kl-budget", "kl_budget" }, .{ "--shortlist", "shortlist" }, .{ "--screen-error", "screen_error" },
            }) |opt| {
                if (std.mem.eql(u8, flag, opt[0])) {
                    const T = @TypeOf(@field(options, opt[1]));
                    @field(options, opt[1]) = (if (T == f64) std.fmt.parseFloat(T, value) else std.fmt.parseInt(T, value, 10)) catch return help(out);
                    known = true;
                }
            }
            if (!known) return help(out);
        }
    }
    if (!options.valid() or model_dir == null or text_file == null or output == null) return help(out);

    const path = model_dir.?;
    var ckpt = try engine.Checkpoint.openDir(io, gpa, path);
    defer ckpt.deinit();
    const config = load.readFirst(io, arena, path, &.{"config.json"}) orelse return error.MissingConfig;
    var model = try engine.Model.init(gpa, &ckpt, config);
    defer model.deinit();

    const tokenizer = load.readFirst(io, arena, path, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse return error.MissingTokenizer;
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tokenizer);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, text_file.?, arena, .limited(64 << 20));
    const all = try tok.encode(arena, text);
    if (all.len < options.tokens) {
        try out.print("Calibration text has {d} tokens. Need {d}.\n", .{ all.len, options.tokens });
        try out.flush();
        return 1;
    }

    var groups: std.ArrayList(probe.Group) = .empty;
    var tensors = ckpt.map.iterator();
    while (tensors.next()) |entry| {
        const t = entry.value_ptr.*;
        if (t.dtype != .bf16 or t.shape.len < 2 or t.data.len == 0) continue;
        try groups.append(arena, .{ .name = entry.key_ptr.*, .tensor = t });
    }
    std.mem.sort(probe.Group, groups.items, {}, probe.Group.byName);
    return search(io, gpa, arena, &model, groups.items, all[0..options.tokens], config, options, output.?, out);
}

fn help(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return 1;
}

fn search(
    io: std.Io,
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    model: *const engine.Model,
    groups: []const probe.Group,
    ids: []const u32,
    config: []const u8,
    options: Options,
    path: []const u8,
    out: *std.Io.Writer,
) !u8 {
    const names = try arena.alloc([]const u8, groups.len);
    const scores = try arena.alloc(probe.Screen, groups.len);
    @memset(scores, .{});
    var hash = std.hash.Wyhash.init(0);
    hash.update(config);
    for (groups, names) |g, *name| {
        name.* = g.name;
        hash.update(g.name);
        hash.update(std.mem.sliceAsBytes(g.tensor.shape));
        const bytes = g.tensor.data;
        const sample = @min(64, bytes.len);
        for (0..8) |i| {
            const at = (bytes.len - sample) / 7 * i;
            hash.update(bytes[at..][0..sample]);
        }
    }
    const fp = hash.final();
    const token_fp = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(ids));
    var progress: Progress = .{
        .model_signature = fp,
        .token_signature = token_fp,
        .options = options,
        .names = names,
        .screens = scores,
    };
    const dir = try std.Io.Dir.cwd().openDir(io, std.fs.path.dirname(path) orelse ".", .{});
    defer dir.close(io);
    const name = std.fs.path.basename(path);
    const lock_name = try std.fmt.allocPrint(arena, "{s}.lock", .{name});
    const lock = dir.createFile(io, lock_name, .{ .truncate = false, .lock = .exclusive, .lock_nonblocking = true }) catch |err| {
        if (err == error.WouldBlock) {
            try out.print("Another sensitivity run is using {s}.\n", .{path});
            try out.flush();
            return 1;
        }
        return err;
    };
    defer lock.close(io);
    const saved = dir.readFileAlloc(io, name, arena, .limited(32 << 20)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    if (saved) |bytes| {
        progress = try std.json.parseFromSliceLeaky(Progress, arena, bytes, .{});
        try validate(progress, groups, fp, token_fp, options);
        if (progress.selection) |selection| return show(out, selection);
    }

    var st = try engine.State.init(gpa, model);
    defer st.deinit();
    st.kv_codec = .bf16;
    st.prefetch = true;
    const pool = try engine.Pool.create(gpa, io, options.threads);
    defer pool.destroy();
    st.pool = pool;
    var weights = try probe.Probe.init(arena, groups, progress.screens, options.threads);
    st.weight_probe = weights.hook();
    const start: std.Io.Timestamp = .now(io, .awake);
    var journal: Journal = .{
        .io = io,
        .dir = dir,
        .name = name,
        .progress = progress,
        .st = &st,
        .weights = &weights,
        .out = out,
        .started = start,
    };

    const positions = ids.len - 1;
    try out.print("Stage 1: BF16 reference and projection error ({d}/{d} positions saved)\n", .{ progress.screened_positions, positions });
    try out.flush();
    if (progress.screened_positions < positions) {
        weights.screening = progress.screened_positions == 0;
        st.chunk_hook = .{ .ctx = &journal, .f = Journal.screenChunk };
    }
    var ref: std.Io.Writer.Allocating = .init(gpa);
    defer ref.deinit();
    const ppl = try kld.saveBatched(model, &st, ids, fp, &ref.writer, null, options.batch);
    if (!std.math.isFinite(ppl)) return error.NonFiniteReference;
    st.chunk_hook = null;
    weights.screening = false;
    if (journal.progress.shortlist == null) {
        journal.progress.shortlist = try shortlist(arena, groups, progress.screens, options);
        try journal.write();
    }
    const candidates = journal.progress.shortlist.?;
    try out.print("Stage 2: {d} full comparisons after {d:.1} s in stage 1\n", .{ candidates.len, seconds(io, start) });
    try out.flush();
    for (candidates, 0..) |*c, i| {
        if (c.metrics != null) continue;
        const before: std.Io.Timestamp = .now(io, .awake);
        weights.selected[c.group] = c.precision;
        c.metrics = try measure(gpa, model, &st, ref.written(), fp, options.batch);
        weights.selected[c.group] = null;
        try journal.write();
        try out.print("  {d}/{d} {s} {s}: KL {d:.6}, perplexity ratio {d:.6}, {d:.1} s\n", .{
            i + 1,                                     candidates.len,      groups[c.group].name, @tagName(c.precision), c.metrics.?.kl_mean,
            c.metrics.?.ppl_got / c.metrics.?.ppl_ref, seconds(io, before),
        });
        try out.flush();
    }

    const order = try arena.alloc(usize, candidates.len);
    for (order, 0..) |*idx, i| idx.* = i;
    std.mem.sort(usize, order, candidates, cheaperKl);
    var choices: std.ArrayList(usize) = .empty;
    var kl: f64 = 0;
    var ratio: f64 = 1;
    var saved_bytes: usize = 0;
    for (order) |idx| {
        const c = candidates[idx];
        const m = c.metrics.?;
        const next_kl = kl + @max(0, m.kl_mean);
        // Multiply perplexity ratios, retaining only estimated increases.
        const next_ratio = ratio * @max(1, m.ppl_got / m.ppl_ref);
        if (weights.selected[c.group] != null or m.nonfinite != 0 or next_kl > options.kl_budget or next_ratio > 1.05) continue;
        weights.selected[c.group] = c.precision;
        try choices.append(arena, idx);
        kl = next_kl;
        ratio = next_ratio;
        saved_bytes += c.bytes_saved;
    }
    try out.print("Stage 3: verifying {d} groups together\n", .{choices.items.len});
    try out.flush();
    const measured = try measure(gpa, model, &st, ref.written(), fp, options.batch);
    const selection: Selection = .{
        .choices = choices.items,
        .bytes_saved = saved_bytes,
        .predicted_kl = kl,
        .predicted_ppl_ratio = ratio,
        .measured = measured,
        .passed = measured.nonfinite == 0 and measured.kl_mean <= options.kl_budget and measured.ppl_got <= 1.05 * measured.ppl_ref,
    };
    journal.progress.selection = selection;
    try journal.write();
    return show(out, selection);
}

fn validate(saved: Progress, groups: []const probe.Group, fp: u64, token_fp: u64, options: Options) !void {
    if (saved.version != 2 or saved.model_signature != fp or saved.token_signature != token_fp or
        !std.meta.eql(saved.options, options) or saved.names.len != groups.len or saved.screens.len != groups.len)
        return error.SensitivityResumeMismatch;
    for (saved.names, groups) |name, g| if (!std.mem.eql(u8, name, g.name)) return error.SensitivityResumeMismatch;
    const pos = saved.screened_positions;
    if (pos > options.tokens - 1 or (pos != options.tokens - 1 and pos % options.batch != 0))
        return error.InvalidSensitivityProgress;
    if (saved.shortlist) |candidates| {
        if (pos != options.tokens - 1) return error.InvalidSensitivityProgress;
        for (candidates) |c| {
            if (c.group >= groups.len or c.bytes_saved == 0 or c.bytes_saved != groups[c.group].bytesSaved(c.precision))
                return error.InvalidSensitivityProgress;
        }
    } else if (saved.selection != null) return error.InvalidSensitivityProgress;
}

fn shortlist(arena: std.mem.Allocator, groups: []const probe.Group, scores: []const probe.Screen, options: Options) ![]Candidate {
    var result: std.ArrayList(Candidate) = .empty;
    var eligible: std.ArrayList(Candidate) = .empty;
    defer eligible.deinit(arena);
    for (probe.precisions) |precision| {
        eligible.clearRetainingCapacity();
        for (groups, scores, 0..) |g, s, i| {
            if (!precision.supports(g.tensor.shape[g.tensor.shape.len - 1])) continue;
            const err = s.relative(precision) orelse continue;
            const bytes = g.bytesSaved(precision);
            if (bytes == 0 or err > options.screen_error) continue;
            try eligible.append(arena, .{ .group = i, .precision = precision, .relative_rms = err, .bytes_saved = bytes });
        }
        std.mem.sort(Candidate, eligible.items, {}, cheaperError);
        try result.appendSlice(arena, eligible.items[0..@min(options.shortlist, eligible.items.len)]);
    }
    return result.items;
}

fn cost(value: f64, bytes: usize) f64 {
    return @max(0, value) / @as(f64, @floatFromInt(bytes));
}

fn cheaperError(_: void, a: Candidate, b: Candidate) bool {
    return cheaper(cost(a.relative_rms, a.bytes_saved), cost(b.relative_rms, b.bytes_saved), a.bytes_saved, b.bytes_saved);
}

fn cheaperKl(candidates: []const Candidate, a: usize, b: usize) bool {
    const x = candidates[a];
    const y = candidates[b];
    return cheaper(cost(x.metrics.?.kl_mean, x.bytes_saved), cost(y.metrics.?.kl_mean, y.bytes_saved), x.bytes_saved, y.bytes_saved);
}

fn cheaper(a: f64, b: f64, a_bytes: usize, b_bytes: usize) bool {
    return if (a == b) a_bytes > b_bytes else a < b;
}

fn measure(gpa: std.mem.Allocator, model: *const engine.Model, st: *engine.State, ref: []const u8, fp: u64, batch: usize) !kld.Summary {
    st.reset(model);
    var result = try kld.compareBatched(gpa, model, st, ref, fp, null, batch);
    defer result.deinit(gpa);
    const summary = result.summary();
    if (!std.math.isFinite(summary.ppl_got) or !std.math.isFinite(summary.kl_mean)) return error.NonFiniteComparison;
    return summary;
}

fn seconds(io: std.Io, start: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(start.durationTo(.now(io, .awake)).nanoseconds)) / 1e9;
}

fn show(out: *std.Io.Writer, selection: Selection) !u8 {
    try out.print("Combined check {s}: {d} groups, {d} estimated bytes saved, KL {d:.6}, perplexity {d:.4} vs {d:.4} BF16\n", .{
        if (selection.passed) "passed" else "failed", selection.choices.len,      selection.bytes_saved,
        selection.measured.kl_mean,                   selection.measured.ppl_got, selection.measured.ppl_ref,
    });
    try out.flush();
    return if (selection.passed) 0 else 4;
}

test "tiny sensitivity screens all precisions and resumes a saved stage" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = engine.testdata.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = engine.testdata.model });
    try tmp.dir.writeFile(io, .{
        .sub_path = "tokenizer.json",
        .data =
        \\{"model":{"type":"BPE","vocab":{"a":231,"b":101,"c":88,"d":175,"e":303,"f":257,"g":283,"h":173},"merges":[]}}
        ,
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "text.txt", .data = "abcdefghabcdefgh" });
    const dir = try std.fs.path.join(a, &.{ t.TmpDir.parent_dir_path, &tmp.sub_path });
    const input = try std.fs.path.join(a, &.{ dir, "text.txt" });
    const result = try std.fs.path.join(a, &.{ dir, "result.json" });
    const prefix = try std.fs.path.join(a, &.{ dir, "prefix.json" });
    const args = [_][]const u8{
        "--model",        dir, "--text",    input, "--batch", "4",    "--shortlist", "1",
        "--screen-error", "2", "--threads", "2",   "--out",   result, "--tokens",    "10",
    };
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    try t.expectEqual(0, try run(io, t.allocator, a, &args, &out.writer));
    const full = try tmp.dir.readFileAlloc(io, "result.json", a, .limited(1 << 20));
    const progress = try std.json.parseFromSliceLeaky(Progress, a, full, .{});
    try t.expectEqual(9, progress.screened_positions);
    const candidates = progress.shortlist.?;
    // sq4 needs 32-aligned rows; the tiny model's 48-wide groups have none, so it may be absent.
    for (probe.precisions) |precision| {
        if (precision == .sq4) continue;
        var found = false;
        for (candidates) |c| found = found or c.precision == precision;
        try t.expect(found);
    }
    for (candidates) |c| try t.expect(c.metrics.?.kl_mean > 0);
    try t.expect(progress.selection.?.passed);
    try t.expect(progress.selection.?.choices.len > 0);
    try t.expectEqual(9, progress.selection.?.measured.positions);

    var prefix_args = args;
    prefix_args[13] = prefix;
    prefix_args[15] = "5";
    try t.expectEqual(0, try run(io, t.allocator, a, &prefix_args, &out.writer));
    const prefix_bytes = try tmp.dir.readFileAlloc(io, "prefix.json", a, .limited(1 << 20));
    const done = try std.json.parseFromSliceLeaky(Progress, a, prefix_bytes, .{});
    var partial = progress;
    partial.screens = done.screens;
    partial.screened_positions = done.screened_positions;
    partial.shortlist = null;
    partial.selection = null;
    out.writer.end = 0;
    try std.json.Stringify.value(partial, .{}, &out.writer);
    try tmp.dir.writeFile(io, .{ .sub_path = "result.json", .data = out.written() });
    out.writer.end = 0;
    try t.expectEqual(0, try run(io, t.allocator, a, &args, &out.writer));
    const resumed = try tmp.dir.readFileAlloc(io, "result.json", a, .limited(1 << 20));
    try t.expectEqualStrings(full, resumed);

    var stage2 = try std.json.parseFromSliceLeaky(Progress, a, full, .{});
    stage2.selection = null;
    for (stage2.shortlist.?[1..]) |*c| c.metrics = null;
    out.writer.end = 0;
    try std.json.Stringify.value(stage2, .{}, &out.writer);
    try tmp.dir.writeFile(io, .{ .sub_path = "result.json", .data = out.written() });
    out.writer.end = 0;
    try t.expectEqual(0, try run(io, t.allocator, a, &args, &out.writer));
    const first = try std.fmt.allocPrint(a, "  1/{d} ", .{candidates.len});
    const second = try std.fmt.allocPrint(a, "  2/{d} ", .{candidates.len});
    try t.expect(std.mem.indexOf(u8, out.written(), first) == null);
    try t.expect(std.mem.indexOf(u8, out.written(), second) != null);
    const resumed_stage2 = try tmp.dir.readFileAlloc(io, "result.json", a, .limited(1 << 20));
    try t.expectEqualStrings(full, resumed_stage2);

    out.writer.end = 0;
    try t.expectEqual(0, try run(io, t.allocator, a, &args, &out.writer));
    try t.expect(std.mem.startsWith(u8, out.written(), "Combined check passed"));
}
