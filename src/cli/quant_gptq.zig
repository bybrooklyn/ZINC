const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const engine = @import("../engine/model.zig");
const load = @import("load.zig");
const gpu_opt = @import("gpu_opt.zig");
const bpe = @import("../tok/bpe.zig");
const gl = engine.gptq_layer;

pub const usage =
    \\usage: zn quant --gptq [--bitplane [--rotate] [--alloc PLAN] | --gate-up F --down F] --model DIR --out FILE --text FILE... [options]
    \\       zn quant --gptq --bitplane [--rotate] --errors JSON --model DIR --text FILE... [options]
    \\       zn quant --probe LAYER [--rotate] [--formats] --model DIR --text FILE... [--samples N] [--down-bits 4,6,8] [options]
    \\  options: [--tokens N] [--threads N] [--gpu auto|off|N] [--damp X] [--prior X] [--min-tokens N]
    \\           [--refine] [--refine-passes N] [--scale-tune] [--gptaq] [--balance M]
    \\           [--errors JSON] [--err-samples N (32)]
    \\           [--awq] [--autoround matrix|expert|gptq] [--iters N (200)] [--batch N (256)]
    \\  GPTQ with per-expert Hessians from a teacher-forced layer-major walk over the text
    \\  (each layer's inputs come from the original weights). Never calibrate on the KL text.
    \\  --text FILE:W gives that file W shares of --tokens (default 1 each).
    \\  --probe compares imatrix rounding with GPTQ on one layer (held-out output error);
    \\  --formats adds GPTQ on Lloyd-Max LUT levels and the 3-bit trellis (docs/30; down 4-bit).
    \\  --refine: after GPTQ, move codes by a level and refit scales where that lowers the
    \\  output error on the calibration tokens (2 passes, or --refine-passes N).
    \\  --scale-tune: then refit each row's scales jointly, codes fixed (kept where lower).
    \\  --gptaq: down from the quantized gate_up's outputs, original targets (judged on a
    \\  held-back quarter of each expert's tokens; kept where lower).
    \\  --balance M: walk M x --tokens, each expert capped at twice its mean share of
    \\  --tokens (at least hidden_size), so rare experts see more tokens (walk time x M).
    \\  --alloc: each layer's formats, a `zn alloc` plan or "GU,DN" (bp2|bp3|q4|q8|tcq3) for all
    \\  (tcq3: the 3-bit trellis of docs/30, GPTQ only; --refine and --scale-tune skip it).
    \\  --layers A-B: only layers A..B (0-based, both included) of --out. The file is kept
    \\  between runs (a failed chunk does not delete it) and --out.progress records the
    \\  layers done, so rerunning a chunk or starting the next one resumes. Run them in
    \\  order with the same options; a rerun redoes at most the chunk.
    \\  --errors: every format's held-out error per layer, for `zn alloc` (alone: no file).
    \\  --awq: AWQ input scaling of each expert's down_proj, folded into its up rows.
    \\  --autoround: sign-gradient rounding instead of GPTQ: on each matrix's Hessian
    \\  (matrix), on the expert's output (expert), or that from GPTQ's codes (gptq).
    \\  --probe LAYER --methods LIST|all: held-out error of whole experts, comma list of
    \\  gptq,refine,gptaq,awq,ar-matrix,ar,ar-gptq,awq-ar-gptq.
    \\
;

pub fn wants(args: []const []const u8) bool {
    for (args) |a| if (std.mem.eql(u8, a, "--gptq") or std.mem.eql(u8, a, "--probe")) return true;
    return false;
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var dir: ?[]const u8 = null;
    var path: ?[]const u8 = null;
    var probe: ?usize = null;
    var bitplane = false;
    var gu: ?engine.qmat.Format = null;
    var dn: ?engine.qmat.Format = null;
    var texts: std.ArrayList([]const u8) = .empty;
    var tokens: usize = 4096;
    var samples: usize = 16;
    var down_bits: std.ArrayList(u8) = .empty;
    var threads: usize = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    var gpu_spec: gpu_opt.Spec = .{};
    var o: gl.Options = .{ .release = true };
    var alloc: ?[]const u8 = null;
    var errors: ?[]const u8 = null;
    var balance: usize = 1;
    var rest: std.ArrayList([]const u8) = .empty;
    var alt = false;
    const Method = engine.xtune_probe.Method;
    var methods: std.ArrayList(Method) = .empty;
    for (args) |a| {
        if (std.mem.eql(u8, a, "--bitplane")) bitplane = true else if (std.mem.eql(u8, a, "--formats")) alt = true else if (std.mem.eql(u8, a, "--rotate")) {
            o.rot_seed = engine.rot.default_seed;
        } else if (std.mem.eql(u8, a, "--scale-tune")) {
            o.scale_tune = true;
        } else if (std.mem.eql(u8, a, "--gptaq")) {
            o.gptaq = true;
        } else if (std.mem.eql(u8, a, "--awq")) {
            o.awq = true;
        } else if (std.mem.eql(u8, a, "--refine")) {
            if (o.refine == 0) o.refine = 2;
        } else if (!std.mem.eql(u8, a, "--gptq")) try rest.append(arena, a);
    }
    const argv = rest.items;
    var i: usize = 0;
    while (i + 1 < argv.len) : (i += 2) {
        const a = argv[i];
        const v = argv[i + 1];
        const eq = struct {
            fn f(x: []const u8, y: []const u8) bool {
                return std.mem.eql(u8, x, y);
            }
        }.f;
        if (eq(a, "--model")) dir = v else if (eq(a, "--out")) path = v else if (eq(a, "--text")) {
            try texts.append(arena, v);
        } else if (eq(a, "--probe")) {
            probe = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (eq(a, "--gate-up")) {
            gu = load.parseFormat(v) orelse return bad(out);
        } else if (eq(a, "--down")) {
            dn = load.parseFormat(v) orelse return bad(out);
        } else if (eq(a, "--tokens")) {
            tokens = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (eq(a, "--samples")) {
            samples = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (eq(a, "--down-bits")) {
            var it = std.mem.splitScalar(u8, v, ',');
            while (it.next()) |b| {
                const bits = std.fmt.parseInt(u8, b, 10) catch return bad(out);
                if (bits < 2 or bits > 8 or down_bits.items.len == 4) return bad(out);
                try down_bits.append(arena, bits);
            }
        } else if (eq(a, "--threads")) {
            threads = @max(1, std.fmt.parseInt(usize, v, 10) catch return bad(out));
        } else if (eq(a, "--gpu")) {
            gpu_spec = gpu_opt.Spec.parse(v) orelse return bad(out);
        } else if (eq(a, "--damp")) {
            o.damp = std.fmt.parseFloat(f32, v) catch return bad(out);
        } else if (eq(a, "--prior")) {
            o.prior = std.fmt.parseFloat(f32, v) catch return bad(out);
        } else if (eq(a, "--refine-passes")) {
            o.refine = std.fmt.parseInt(u8, v, 10) catch return bad(out);
        } else if (eq(a, "--min-tokens")) {
            o.min_tokens = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (eq(a, "--autoround")) {
            o.round = if (eq(v, "matrix")) .ar_matrix else if (eq(v, "expert")) .ar else if (eq(v, "gptq")) .ar_gptq else return bad(out);
        } else if (eq(a, "--iters")) {
            o.iters = std.fmt.parseInt(u16, v, 10) catch return bad(out);
            if (o.iters == 0) return bad(out);
        } else if (eq(a, "--batch")) {
            o.batch = std.fmt.parseInt(u16, v, 10) catch return bad(out);
            if (o.batch == 0) return bad(out);
        } else if (eq(a, "--methods")) {
            if (eq(v, "all")) {
                try methods.appendSlice(arena, std.enums.values(Method));
            } else {
                var it = std.mem.splitScalar(u8, v, ',');
                while (it.next()) |name| try methods.append(arena, std.meta.stringToEnum(Method, name) orelse return bad(out));
                if (methods.items.len > std.enums.values(Method).len) return bad(out);
            }
        } else if (eq(a, "--balance")) {
            balance = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (eq(a, "--alloc")) {
            alloc = v;
        } else if (eq(a, "--layers")) {
            o.layers = parseLayers(v) orelse return bad(out);
        } else if (eq(a, "--errors")) {
            errors = v;
        } else if (eq(a, "--err-samples")) {
            o.err_samples = @max(1, std.fmt.parseInt(usize, v, 10) catch return bad(out));
        } else return bad(out);
    }
    const errs_only = errors != null and path == null and probe == null;
    if (i != argv.len or dir == null or texts.items.len == 0 or (!errs_only and (path == null) == (probe == null))) return bad(out);
    if (o.layers != null and (path == null or probe != null or errors != null)) return bad(out);
    if ((alloc != null or errors != null) and (!bitplane or probe != null)) return bad(out);
    if (path != null and !bitplane and (gu == null or dn == null)) return bad(out);
    if (o.rot_seed != null and !bitplane and probe == null) return bad(out);
    if (alt and (probe == null or (down_bits.items.len > 0 and !std.mem.allEqual(u8, down_bits.items, 4)))) return bad(out);
    // the method probe is 3/4-bit only; the error tables measure plain GPTQ
    if (methods.items.len > 0 and (probe == null or alt or down_bits.items.len > 0)) return bad(out);
    if (gl.whole(o) and (errors != null or (probe != null and methods.items.len == 0))) return bad(out);
    if (down_bits.items.len == 0) try down_bits.append(arena, 4);

    var ckpt: engine.Checkpoint = undefined;
    load.ple_exact = true; // calibration sees the exact PLE rows
    var model = load.model(io, gpa, arena, dir.?, &ckpt, out) catch return fail(out);
    defer ckpt.deinit();
    defer model.deinit();
    load.needRaw(&ckpt, "quant", out) catch return fail(out);
    if (probe) |li| if (li >= model.layers.len) return bad(out);
    if (o.layers) |r| if (r[1] > model.layers.len) return bad(out);
    const tok_json = load.readFirst(io, arena, dir.?, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse return fail(out);
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
    if (balance == 0 or balance > 16) return bad(out);
    // --balance M: M times the tokens, each expert capped at twice its mean share of --tokens
    const ids = try @import("texts.zig").load(io, arena, &tok, texts.items, tokens * balance, "quant", out) orelse return fail(out);
    // (at least hidden_size rows: gate_up's H keeps full rank for the busy experts)
    if (balance > 1) o.cap = @max(2 * tokens * model.cfg.top_k / model.cfg.num_experts, model.cfg.hidden_size);
    const n = ids.len;

    var st = try engine.State.init(gpa, &model);
    defer st.deinit();
    const pool = try engine.Pool.create(gpa, io, threads);
    defer pool.destroy();
    st.pool = pool;
    st.prefetch = true;
    st.bf16_experts = true;
    const gpu = gpu_opt.setup(gpa, &model, gpu_spec, out) catch return fail(out);
    defer if (gpu) |g| g.deinit();
    st.gpu = gpu;
    // the walk's trunk on the GPU when all of it is resident (ZINC_NO_DEVWALK=1: the CPU)
    const dev = if (std.c.getenv("ZINC_NO_DEVWALK") == null) gpu_opt.devstep(gpa, gpu, &model, out) else null;
    defer if (dev) |d| d.deinit();
    o.dev = dev;
    const t0 = std.Io.Timestamp.now(io, .awake);
    if (probe) |li| {
        try out.print("zn quant: probe layer {d} over {d} tokens\n", .{ li, n });
        try out.flush();
        if (methods.items.len > 0)
            try engine.xtune_probe.run(gpa, pool, &model, &st, ids, li, o, methods.items, samples, out)
        else
            try engine.gptq_probe.run(gpa, pool, &model, &st, ids, li, o, alt, samples, down_bits.items, out);
        try out.print("{d:.0}s\n", .{secs(io, t0)});
        try out.flush();
        return 0;
    }
    const c = &model.cfg;
    var lay = engine.bpx.Layout.forModel(&model);
    if (alloc) |spec| lay.plan = load.plan(io, arena, spec, lay.layers, out) catch return fail(out);
    const target: gl.Target = if (bitplane) .{ .bpx = lay } else .{ .xfile = engine.xfile.Layout.forModel(&model, gu.?, dn.?) };
    const bytes = switch (target) {
        .bpx => |l| blk: {
            if (!l.ok()) {
                try out.writeAll("zn quant: --bitplane needs hidden and expert sizes that are multiples of 128\n");
                return fail(out);
            }
            if (o.rot_seed != null and !(engine.rot.ok(l.hidden) and engine.rot.ok(l.inter))) {
                try out.writeAll("zn quant: --rotate needs hidden and expert sizes that are powers of two\n");
                return fail(out);
            }
            break :blk l.fileBytes();
        },
        .xfile => |l| l.fileBytes(),
    };
    // RAM: streams, the layer's routed inputs and activations, its output, 8 expert workers
    const ram = n * c.hidden_size * c.hc_count * 4 + n * (c.top_k * (c.hidden_size + c.moe_inter) + c.hidden_size) * 4;
    var table: engine.xerr.Table = .{ .layers = lay.layers, .experts = lay.experts, .hidden = lay.hidden, .inter = lay.inter, .rotated = o.rot_seed != null, .samples = o.err_samples, .rows = try arena.alloc(engine.xerr.Row, lay.layers) };
    if (errors != null) o.errors = &table;
    if (errs_only) {
        try out.print("zn quant: held-out error of every expert format over {d} tokens, {d} experts a layer -> {s}\n", .{ n, o.err_samples, errors.? });
        try out.flush();
        o.write = false;
        var none: struct {
            pub fn put(_: *@This(), _: usize, _: []const u8) !void {}
        } = .{};
        _ = try gl.fill(gpa, pool, &model, &st, ids, o, target, &none, out);
        try engine.xerr.write(io, errors.?, &table);
        try out.print("done in {d:.0}s\n", .{secs(io, t0)});
        try out.flush();
        return 0;
    }
    try out.print("zn quant: GPTQ experts{s}{s}{s} over {d} tokens: {d:.2} GiB -> {s} (~{d:.1} GiB of activations)\n", .{ if (bitplane) " (bitplane)" else "", if (o.rot_seed != null) " (rotated)" else "", if (o.awq) " (AWQ)" else if (o.round != .gptq) " (AutoRound)" else if (o.refine > 0) " (refined)" else "", n, @as(f64, @floatFromInt(bytes)) / (1 << 30), path.?, @as(f64, @floatFromInt(ram)) / (1 << 30) });
    try out.flush();
    const cwd = std.Io.Dir.cwd();
    const chunked = o.layers != null;
    var first = if (o.layers) |r| r[0] else 0;
    const last = if (o.layers) |r| r[1] else model.layers.len;
    var progress: ?Progress = null;
    var tmp: ?[]const u8 = null;
    var f: std.Io.File = undefined;
    if (chunked) {
        // a chunk writes into the file itself (the checkpoint), not a temp renamed at the end
        var made = false;
        f = cwd.openFile(io, path.?, .{ .mode = .read_write }) catch |err| switch (err) {
            error.FileNotFound => blk: {
                made = true;
                const nf = try cwd.createFile(io, path.?, .{ .truncate = true, .read = true });
                try nf.setLength(io, bytes);
                break :blk nf;
            },
            else => return err,
        };
        if (!made) {
            if ((try f.stat(io)).size != bytes) {
                f.close(io);
                try out.writeAll("zn quant: --layers resumes a file of the same layout (its size differs)\n");
                return fail(out);
            }
            // a file a chunk finished has the header: the plan and the rotation are this run's
            var hbuf: [gl.header_max]u8 = undefined;
            const want = gl.header(o, target, engine.xfile.fingerprint(&model), &hbuf);
            var have: [gl.header_max]u8 = @splat(0);
            _ = try f.readPositionalAll(io, have[0..want.len], 0);
            if (std.mem.indexOfNone(u8, have[0..want.len], &.{0}) != null and !std.mem.eql(u8, have[0..want.len], want)) {
                f.close(io);
                try out.writeAll("zn quant: --out was built with another --alloc plan or rotation (its header differs); remove it and its .progress file\n");
                return fail(out);
            }
        }
        const ppath = try std.fmt.allocPrint(arena, "{s}.progress", .{path.?});
        progress = .{ .path = ppath, .gpa = gpa, .done = try progressDone(io, arena, ppath, model.layers.len) };
        const done = progress.?.done;
        if (made) if (progress) |*p| try p.save(io);
        // the first layer of this chunk not done yet (a rerun never skips an undone layer)
        const lo0 = first;
        while (first < last and done[first]) first += 1;
        o.layers = .{ first, last };
        if (first == last) {
            try out.print("zn quant: layers {d}-{d} already done\n", .{ lo0, last -| 1 });
        } else {
            try out.print("zn quant: layers {d}-{d} of {d}{s}\n", .{ first, last - 1, model.layers.len, if (made) "" else " (resuming)" });
        }
        try out.flush();
    } else {
        tmp = try std.fmt.allocPrint(arena, "{s}.new", .{path.?});
        f = try cwd.createFile(io, tmp.?, .{ .truncate = true });
        try shutdown.install();
        shutdown.temp(tmp.?);
    }
    defer if (!chunked) {
        shutdown.temp(null);
        shutdown.uninstall();
    };
    var ok = false;
    defer if (!ok) {
        if (tmp) |t| cwd.deleteFile(io, t) catch {};
    };
    defer f.close(io);
    const Sink = struct {
        f: std.Io.File,
        io: std.Io,
        out: *std.Io.Writer,
        t0: std.Io.Timestamp,
        layers: usize,
        first: usize,
        progress: ?*Progress,
        done: usize = 0,
        pub fn put(s: *@This(), at: usize, data: []const u8) !void {
            try s.f.writePositionalAll(s.io, data, at);
            if (s.done == s.layers) return; // the header, written last
            try s.f.sync(s.io); // a done layer is on disk before it is recorded
            s.done += 1; // one put a layer: progress and time left
            if (s.progress) |p| {
                p.done[s.first + s.done - 1] = true;
                try p.save(s.io);
            }
            const t = secs(s.io, s.t0);
            const left = t / @as(f64, @floatFromInt(s.done)) * @as(f64, @floatFromInt(s.layers - s.done));
            try s.out.print("[{d}/{d}] {d:.0}s, about {d:.0} min left\n", .{ s.done, s.layers, t, @ceil(left / 60) });
        }
    };
    var sink: Sink = .{ .f = f, .io = io, .out = out, .t0 = std.Io.Timestamp.now(io, .awake), .layers = last - first, .first = first, .progress = if (progress) |*p| p else null };
    // a full-size file even if a layer's tail bytes stay zero
    try f.setLength(io, bytes);
    const tot = try gl.fill(gpa, pool, &model, &st, ids, o, target, &sink, out);
    if (errors) |e| try engine.xerr.write(io, e, &table);
    try f.sync(io);
    if (tmp) |t| try cwd.rename(t, cwd, path.?, io);
    ok = true;
    try out.print("done in {d:.0}s (walk {d:.0}s, quantizing {d:.0}s): relative output error gate_up {e:.3}, down {e:.3} (calibration tokens)\n", .{ secs(io, t0), @as(f64, @floatFromInt(tot.walk_ns)) / 1e9, @as(f64, @floatFromInt(tot.quant_ns)) / 1e9, tot.gate_up.rel(), tot.down.rel() });
    try out.flush();
    return 0;
}

fn secs(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
}

/// `A-B` (0-based, both ends included) as the half-open [A, B + 1).
pub fn parseLayers(v: []const u8) ?[2]usize {
    var it = std.mem.splitScalar(u8, v, '-');
    const a = std.fmt.parseInt(usize, it.first(), 10) catch return null;
    const b = std.fmt.parseInt(usize, it.next() orelse return null, 10) catch return null;
    if (it.next() != null or b < a or b == std.math.maxInt(usize)) return null;
    return .{ a, b + 1 };
}

/// Which layers of --out are done: one layer index a line, rewritten after each layer.
const Progress = struct {
    path: []const u8,
    gpa: std.mem.Allocator,
    done: []bool,

    /// A new file replaces the old one (a torn write would turn "12" into a done layer 1).
    fn save(p: *const Progress, io: std.Io) !void {
        var buf: [4096]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        for (p.done, 0..) |d, li| if (d) try w.print("{d}\n", .{li});
        const tmp = try std.fmt.allocPrint(p.gpa, "{s}.tmp", .{p.path});
        defer p.gpa.free(tmp);
        const cwd = std.Io.Dir.cwd();
        try cwd.writeFile(io, .{ .sub_path = tmp, .data = w.buffered() });
        try cwd.rename(tmp, cwd, p.path, io);
    }
};

fn progressDone(io: std.Io, arena: std.mem.Allocator, path: []const u8, layers: usize) ![]bool {
    const done = try arena.alloc(bool, layers);
    @memset(done, false);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(1 << 20)) catch return done;
    var it = std.mem.tokenizeAny(u8, text, " \t\r\n");
    while (it.next()) |tok| {
        const li = std.fmt.parseInt(usize, tok, 10) catch continue;
        if (li < layers) done[li] = true;
    }
    return done;
}

test "--layers parses A-B as a half-open range" {
    try std.testing.expectEqual(@as(?[2]usize, .{ 0, 1 }), parseLayers("0-0"));
    try std.testing.expectEqual(@as(?[2]usize, .{ 5, 10 }), parseLayers("5-9"));
    try std.testing.expectEqual(@as(?[2]usize, null), parseLayers("9-5"));
    try std.testing.expectEqual(@as(?[2]usize, null), parseLayers("1"));
    try std.testing.expectEqual(@as(?[2]usize, null), parseLayers("1-2-3"));
    try std.testing.expectEqual(@as(?[2]usize, null), parseLayers("x-2"));
    try std.testing.expectEqual(@as(?[2]usize, null), parseLayers("0-18446744073709551615"));
}

test "progress file: saved after each layer, read back, and missing means nothing done" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var b: [128]u8 = undefined;
    const path = try std.fmt.bufPrint(&b, ".zig-cache/tmp/{s}/experts.q4x.progress", .{tmp.sub_path});
    var p: Progress = .{ .path = path, .gpa = std.testing.allocator, .done = try arena.alloc(bool, 40) };
    @memset(p.done, false);
    try std.testing.expectError(error.FileNotFound, readProgressText(io, arena, path));
    try std.testing.expect(std.mem.allEqual(bool, try progressDone(io, arena, path, 40), false));

    p.done[0] = true;
    try p.save(io);
    try std.testing.expectEqualSlices(u8, "0\n", try readProgressText(io, arena, path));
    p.done[1] = true;
    try p.save(io); // overwrites, no temporary left behind
    try std.testing.expectEqualSlices(u8, "0\n1\n", try readProgressText(io, arena, path));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().openFile(io, try std.fmt.allocPrint(arena, "{s}.tmp", .{path}), .{}));
    p.done[39] = true;
    try p.save(io);
    const done = try progressDone(io, arena, path, 40);
    for (done, 0..) |d, li| try std.testing.expectEqual(d, li == 0 or li == 1 or li == 39);
    // indices out of range and junk are ignored
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = "0\nx\n999\n" });
    const part = try progressDone(io, arena, path, 40);
    try std.testing.expect(part[0] and !part[1]);
}

fn readProgressText(io: std.Io, arena: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(1 << 20));
}

fn bad(out: *std.Io.Writer) !u8 {
    try out.writeAll(usage);
    try out.flush();
    return 1;
}

fn fail(out: *std.Io.Writer) !u8 {
    try out.flush();
    return 4;
}
