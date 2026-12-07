const std = @import("std");
const engine = @import("../engine/model.zig");
const load = @import("load.zig");
const gpu_opt = @import("gpu_opt.zig");
const bpe = @import("../tok/bpe.zig");
const gl = engine.gptq_layer;

pub const usage =
    \\usage: zn quant --gptq [--bitplane [--rotate] | --gate-up F --down F] --model DIR --out FILE --text FILE... [options]
    \\       zn quant --probe LAYER --model DIR --text FILE... [--samples N] [--down-bits 4,6,8] [options]
    \\  options: [--tokens N] [--threads N] [--gpu auto|off|N] [--damp X] [--prior X] [--min-tokens N]
    \\  GPTQ with per-expert Hessians from a teacher-forced layer-major walk over the text
    \\  (each layer's inputs come from the original weights). Never calibrate on the KL text.
    \\           [--refine] [--refine-passes N]
    \\  --probe compares imatrix rounding with GPTQ on one layer (held-out output error).
    \\  --refine: after GPTQ, move codes by a level and refit scales where that lowers the
    \\  output error on the calibration tokens (2 passes, or --refine-passes N).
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
    var rest: std.ArrayList([]const u8) = .empty;
    for (args) |a| {
        if (std.mem.eql(u8, a, "--bitplane")) bitplane = true else if (std.mem.eql(u8, a, "--rotate")) {
            o.rot_seed = engine.rot.default_seed;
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
        } else return bad(out);
    }
    if (i != argv.len or dir == null or texts.items.len == 0 or (path == null) == (probe == null)) return bad(out);
    if (path != null and !bitplane and (gu == null or dn == null)) return bad(out);
    if (o.rot_seed != null and (!bitplane or probe != null)) return bad(out);
    if (down_bits.items.len == 0) try down_bits.append(arena, 4);

    var ckpt: engine.Checkpoint = undefined;
    var model = load.model(io, gpa, arena, dir.?, &ckpt, out) catch return fail(out);
    defer ckpt.deinit();
    defer model.deinit();
    load.needRaw(&ckpt, "quant", out) catch return fail(out);
    if (probe) |li| if (li >= model.layers.len) return bad(out);
    const tok_json = load.readFirst(io, arena, dir.?, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse return fail(out);
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
    var ids: std.ArrayList(u32) = .empty;
    for (texts.items) |t| {
        const text = std.Io.Dir.cwd().readFileAlloc(io, t, arena, .limited(64 << 20)) catch {
            try out.print("zn quant: cannot read '{s}'\n", .{t});
            return fail(out);
        };
        try ids.appendSlice(arena, try tok.encode(arena, text));
        if (ids.items.len >= tokens) break;
    }
    const n = @min(tokens, ids.items.len);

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
    const t0 = std.Io.Timestamp.now(io, .awake);
    if (probe) |li| {
        try out.print("zn quant: probe layer {d} over {d} tokens\n", .{ li, n });
        try out.flush();
        try engine.gptq_probe.run(gpa, pool, &model, &st, ids.items[0..n], li, o, samples, down_bits.items, out);
        try out.print("{d:.0}s\n", .{secs(io, t0)});
        try out.flush();
        return 0;
    }
    const c = &model.cfg;
    const target: gl.Target = if (bitplane) .{ .bpx = engine.bpx.Layout.forModel(&model) } else .{ .xfile = engine.xfile.Layout.forModel(&model, gu.?, dn.?) };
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
    try out.print("zn quant: GPTQ experts{s}{s} over {d} tokens: {d:.2} GiB -> {s} (~{d:.1} GiB of activations)\n", .{ if (bitplane) " (bitplane)" else "", if (o.rot_seed != null) " (rotated)" else "", n, @as(f64, @floatFromInt(bytes)) / (1 << 30), path.?, @as(f64, @floatFromInt(ram)) / (1 << 30) });
    try out.flush();
    const tmp = try std.fmt.allocPrint(arena, "{s}.new", .{path.?});
    const cwd = std.Io.Dir.cwd();
    const f = try cwd.createFile(io, tmp, .{ .truncate = true });
    var ok = false;
    defer if (!ok) cwd.deleteFile(io, tmp) catch {};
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
    const tot = try gl.fill(gpa, pool, &model, &st, ids.items[0..n], o, target, &sink, out);
    try f.sync(io);
    try cwd.rename(tmp, cwd, path.?, io);
    ok = true;
    try out.print("done in {d:.0}s: relative output error gate_up {e:.3}, down {e:.3} (calibration tokens)\n", .{ secs(io, t0), tot.gate_up.rel(), tot.down.rel() });
    try out.flush();
    return 0;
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
