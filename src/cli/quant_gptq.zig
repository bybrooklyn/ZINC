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
    \\  --errors: every format's held-out error per layer, for `zn alloc` (alone: no file).
    \\  --awq: AWQ input scaling of each expert's down_proj, folded into its up rows.
    \\  --autoround: sign-gradient rounding instead of GPTQ: on each matrix's Hessian
    \\  (matrix), on the expert's output (expert), or that from GPTQ's codes (gptq).
    \\  --probe LAYER --methods LIST|all: held-out error of whole experts, comma list of
    \\  gptq,refine,gptaq,awq,ar-matrix,ar,ar-gptq,awq-ar-gptq.
    \\  --stream DIR (default): streamed Hessians, peak RAM independent of --tokens,
    \\  resumable per-layer checkpoint under DIR; --no-stream: the in-memory walk.
    \\  --gptaq/--awq/--autoround/--errors/--probe always use the in-memory walk.
    \\
;

pub fn wants(args: []const []const u8) bool {
    for (args) |a| if (std.mem.eql(u8, a, "--gptq") or std.mem.eql(u8, a, "--probe")) return true;
    return false;
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    const sc = engine.placement.current;
    const sm = engine.placement.mtp_pending;
    const sa = @import("../engine/attn_dev.zig").max_cap;
    defer {
        engine.placement.current = sc;
        engine.placement.mtp_pending = sm;
        @import("../engine/attn_dev.zig").max_cap = sa;
    }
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
    var stream_on = true;
    var stream_dir_arg: ?[]const u8 = null;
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
        } else if (std.mem.eql(u8, a, "--no-stream")) {
            stream_on = false;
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
        } else if (eq(a, "--errors")) {
            errors = v;
        } else if (eq(a, "--stream")) {
            stream_dir_arg = v;
        } else if (eq(a, "--err-samples")) {
            o.err_samples = @max(1, std.fmt.parseInt(usize, v, 10) catch return bad(out));
        } else return bad(out);
    }
    const errs_only = errors != null and path == null and probe == null;
    if (i != argv.len or dir == null or texts.items.len == 0 or (!errs_only and (path == null) == (probe == null))) return bad(out);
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
    const use_stream = stream_on and probe == null and errors == null and !o.gptaq and !gl.whole(o);
    if (use_stream) {
        const sdir = stream_dir_arg orelse blk: {
            const d = try std.fmt.allocPrint(arena, "{s}.gptq-stream", .{path.?});
            break :blk d;
        };
        o.stream_dir = sdir;
    }
    const ram_stream = streamRam(c, threads);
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
    try out.print("zn quant: GPTQ experts{s}{s}{s} over {d} tokens: {d:.2} GiB -> {s} ({s})\n", .{ if (bitplane) " (bitplane)" else "", if (o.rot_seed != null) " (rotated)" else "", if (o.awq) " (AWQ)" else if (o.round != .gptq) " (AutoRound)" else if (o.refine > 0) " (refined)" else "", n, @as(f64, @floatFromInt(bytes)) / (1 << 30), path.?, if (use_stream) try std.fmt.allocPrint(arena, "~{d:.1} GiB streamed, checkpoint {s}", .{ @as(f64, @floatFromInt(ram_stream)) / (1 << 30), o.stream_dir.? }) else try std.fmt.allocPrint(arena, "~{d:.1} GiB of activations", .{@as(f64, @floatFromInt(ram)) / (1 << 30)}) });
    try out.flush();
    const tmp = try std.fmt.allocPrint(arena, "{s}.new", .{path.?});
    const cwd = std.Io.Dir.cwd();
    const f = try cwd.createFile(io, tmp, .{ .truncate = true });
    var ok = false;
    defer if (!ok) cwd.deleteFile(io, tmp) catch {};
    try shutdown.install();
    defer shutdown.uninstall();
    shutdown.temp(tmp);
    defer shutdown.temp(null);
    defer f.close(io);
    const Sink = struct {
        f: std.Io.File,
        io: std.Io,
        out: *std.Io.Writer,
        t0: std.Io.Timestamp,
        layers: usize,
        done: usize = 0,
        pub fn put(s: *@This(), at: usize, data: []const u8) !void {
            try s.f.writePositionalAll(s.io, data, at);
            s.done += 1; // one put a layer: progress and time left
            const t = secs(s.io, s.t0);
            const left = t / @as(f64, @floatFromInt(s.done)) * @as(f64, @floatFromInt(s.layers -| s.done));
            try s.out.print("[{d}/{d}] {d:.0}s, about {d:.0} min left\n", .{ s.done, s.layers, t, @ceil(left / 60) });
        }
    };
    var sink: Sink = .{ .f = f, .io = io, .out = out, .t0 = std.Io.Timestamp.now(io, .awake), .layers = model.layers.len };
    // a full-size file even if a layer's tail bytes stay zero
    try f.setLength(io, bytes);
    const tot = try gl.fill(gpa, pool, &model, &st, ids, o, target, &sink, out);
    if (errors) |e| try engine.xerr.write(io, e, &table);
    try f.sync(io);
    try cwd.rename(tmp, cwd, path.?, io);
    ok = true;
    try out.print("done in {d:.0}s (walk {d:.0}s, quantizing {d:.0}s): relative output error gate_up {e:.3}, down {e:.3} (calibration tokens)\n", .{ secs(io, t0), @as(f64, @floatFromInt(tot.walk_ns)) / 1e9, @as(f64, @floatFromInt(tot.quant_ns)) / 1e9, tot.gate_up.rel(), tot.down.rel() });
    try out.flush();
    return 0;
}

fn streamRam(c: *const engine.Config, threads: usize) u64 {
    // 65536 spilled-walk head (in RAM; past it the streams spill under --stream DIR)
    // + per-expert Grams [E][H^2 + I^2] + layer average + a bounded 256-row flush
    // scratch, workers' weight/codes/quant buffers, and chunk/state scratch. The
    // streamed peak does not grow with --tokens; the spill file on disk does
    // (~32 KiB/token on the real model: H*hc*4 B, docs/04). Modelled, not measured.
    const head: u64 = 65536 * c.hidden_size * c.hc_count * 4;
    const grams: u64 = @intCast(c.num_experts * (c.hidden_size * c.hidden_size + c.moe_inter * c.moe_inter) * 4);
    const worker: u64 = @intCast(@min(threads, 8) * (8 * c.moe_inter * c.hidden_size * 4 + 4 * c.hidden_size * c.moe_inter));
    return head + grams + c.hidden_size * c.hidden_size * 4 + worker + c.hidden_size * c.hc_count * 1024 + 256 * (c.hidden_size + c.moe_inter) * 4;
}

fn secs(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;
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
