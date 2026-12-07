const std = @import("std");
const qwen4 = @import("../qwen4/model.zig");
const load = @import("load.zig");
const gpu_opt = @import("gpu_opt.zig");
const bpe = @import("../tok/bpe.zig");

const usage =
    \\usage: q4z kld --model DIR --text FILE --save REF [--tokens N] [--threads N] [--gpu auto|off|N]
    \\       q4z kld --model DIR --experts FILE --ref REF [--threads N] [--gpu auto|off|N]
    \\       q4z kld --model PACKAGE --ref REF [--threads N] [--gpu auto|off|N]
    \\  The first runs the original weights over the text and saves their logits (1 MB a token);
    \\  the others run with the experts file (or the ZIR package) and report KL, top-token
    \\  agreement and perplexity.
    \\
;

const Header = extern struct {
    magic: [4]u8 = "Q4ZL".*,
    version: u32 = 1,
    tokens: u32,
    vocab: u32,
    fingerprint: u64,
};

pub fn run(io: std.Io, gpa: std.mem.Allocator, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var o: struct { model: ?[]const u8 = null, text: ?[]const u8 = null, save: ?[]const u8 = null, experts: ?[]const u8 = null, ref: ?[]const u8 = null } = .{};
    var tokens: usize = 256;
    var threads: usize = @max(1, (std.Thread.getCpuCount() catch 2) / 2);
    var gpu_spec: gpu_opt.Spec = .{};
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        const a = args[i];
        const v = args[i + 1];
        if (std.mem.eql(u8, a, "--model")) o.model = v else if (std.mem.eql(u8, a, "--text")) o.text = v else if (std.mem.eql(u8, a, "--save")) o.save = v else if (std.mem.eql(u8, a, "--experts")) o.experts = v else if (std.mem.eql(u8, a, "--ref")) o.ref = v else if (std.mem.eql(u8, a, "--tokens")) {
            tokens = std.fmt.parseInt(usize, v, 10) catch return bad(out);
        } else if (std.mem.eql(u8, a, "--threads")) {
            threads = @max(1, std.fmt.parseInt(usize, v, 10) catch return bad(out));
        } else if (std.mem.eql(u8, a, "--gpu")) {
            gpu_spec = gpu_opt.Spec.parse(v) orelse return bad(out);
        } else return bad(out);
    }
    const saving = o.text != null and o.save != null and o.experts == null and o.ref == null;
    const comparing = o.ref != null and o.text == null and o.save == null;
    if (i != args.len or o.model == null or saving == comparing or tokens < 2) return bad(out);

    var ckpt: qwen4.Checkpoint = undefined;
    var model = load.model(io, gpa, arena, o.model.?, &ckpt, out) catch return fail(out);
    defer ckpt.deinit();
    defer model.deinit();
    const fp = qwen4.xfile.fingerprint(&model);
    // a package brings its experts; reference logits need the original weights
    if (comparing and o.experts == null and !load.isPackage(&ckpt)) return bad(out);
    if (saving) load.needRaw(&ckpt, "kld --save", out) catch return fail(out);

    var ref: []const u8 = &.{};
    var hdr: Header = undefined;
    if (comparing) {
        _ = load.useExperts(io, arena, &ckpt, &model, o.experts, out) catch return fail(out);
        ref = ckpt.mapFile(io, o.ref.?) catch {
            try out.print("q4z kld: cannot open '{s}'\n", .{o.ref.?});
            return fail(out);
        };
        if (ref.len < @sizeOf(Header)) {
            try out.print("q4z kld: '{s}' is too short\n", .{o.ref.?});
            return fail(out);
        }
        hdr = std.mem.bytesToValue(Header, ref[0..@sizeOf(Header)]);
        const want = @sizeOf(Header) + hdr.tokens * 4 + (hdr.tokens - 1) * @as(usize, hdr.vocab) * 4;
        if (!std.mem.eql(u8, &hdr.magic, "Q4ZL") or hdr.vocab != model.cfg.vocab_size or hdr.fingerprint != fp or ref.len != want) {
            try out.print("q4z kld: '{s}' is not reference logits for this model\n", .{o.ref.?});
            return fail(out);
        }
    }

    var st = try qwen4.State.init(gpa, &model);
    defer st.deinit();
    const pool = try qwen4.Pool.create(gpa, io, threads);
    defer pool.destroy();
    st.pool = pool;
    st.prefetch = true;
    const gpu = gpu_opt.setup(gpa, &model, gpu_spec, out) catch return fail(out);
    defer if (gpu) |g| g.deinit();
    st.gpu = gpu;
    // measure what decode runs: the GPU-resident trunk when it is available
    const dev = gpu_opt.devstep(gpa, gpu, &model, out);
    defer if (dev) |d| d.deinit();
    st.dev = dev;
    if (std.c.getenv("Q4Z_MIN_EXPERT_W")) |v| st.min_expert_w = std.fmt.parseFloat(f32, std.mem.span(v)) catch 0;
    if (std.c.getenv("Q4Z_ROUTE_HIST") != null) {
        const h = try arena.alloc(u32, model.cfg.numLayers() * model.cfg.num_experts);
        @memset(h, 0);
        st.route_hist = h;
    }

    const V = model.cfg.vocab_size;
    if (saving) {
        const tok_json = load.modelFile(io, arena, o.model.?, &ckpt, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse return fail(out);
        var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, o.text.?, arena, .limited(64 << 20));
        const all = try tok.encode(arena, text);
        if (all.len < tokens) {
            try out.print("q4z kld: the text is only {d} tokens\n", .{all.len});
            return fail(out);
        }
        const ids = all[0..tokens];
        const f = try std.Io.Dir.cwd().createFile(io, o.save.?, .{ .truncate = true });
        defer f.close(io);
        const h: Header = .{ .tokens = @intCast(tokens), .vocab = @intCast(V), .fingerprint = fp };
        try f.writePositionalAll(io, std.mem.asBytes(&h), 0);
        try f.writePositionalAll(io, std.mem.sliceAsBytes(ids), @sizeOf(Header));
        const base = @sizeOf(Header) + tokens * 4;
        var nll: f64 = 0;
        for (ids[0 .. tokens - 1], 0..) |id, t| {
            const logits = (try model.step(&st, id, true)).?;
            try f.writePositionalAll(io, std.mem.sliceAsBytes(logits), base + t * V * 4);
            nll += qwen4.kld.nll(logits, ids[t + 1]);
            try out.print("\r{d}/{d}", .{ t + 1, tokens - 1 });
            try out.flush();
        }
        try out.print("\nsaved {s}; perplexity {d:.3}\n", .{ o.save.?, @exp(nll / @as(f64, @floatFromInt(tokens - 1))) });
        try out.flush();
        return 0;
    }

    const ids = std.mem.bytesAsSlice(u32, ref[@sizeOf(Header)..][0 .. hdr.tokens * 4]);
    const base = @sizeOf(Header) + hdr.tokens * 4;
    var rep: qwen4.kld.Report = .{};
    defer rep.deinit(gpa);
    const want_logits = try gpa.alloc(f32, V);
    defer gpa.free(want_logits);
    for (0..hdr.tokens - 1) |t| {
        const logits = (try model.step(&st, ids[t], true)).?;
        @memcpy(std.mem.sliceAsBytes(want_logits), ref[base + t * V * 4 ..][0 .. V * 4]);
        try rep.add(gpa, want_logits, logits, ids[t + 1]);
        try out.print("\r{d}/{d}", .{ t + 1, hdr.tokens - 1 });
        try out.flush();
    }
    try out.writeAll("\n");
    try rep.print(out);
    if (st.route_hist) |h| try printHist(out, h, model.cfg.numLayers(), model.cfg.num_experts);
    if (st.min_expert_w > 0) try out.print("experts skipped below weight {d}: {d} of {d} ({d:.1}%)\n", .{ st.min_expert_w, st.experts_skipped, (hdr.tokens - 1) * model.cfg.numLayers() * model.cfg.top_k, 100.0 * @as(f64, @floatFromInt(st.experts_skipped)) / @as(f64, @floatFromInt((hdr.tokens - 1) * model.cfg.numLayers() * model.cfg.top_k)) });
    try out.flush();
    return 0;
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

/// How concentrated routing is: per layer, the share of choices the busiest 10% / 25% of
/// experts take, and how many experts were never chosen (decides caching and precision).
fn printHist(out: *std.Io.Writer, h: []u32, layers: usize, experts: usize) !void {
    var tot10: f64 = 0;
    var tot25: f64 = 0;
    var unused: usize = 0;
    var buf: [1024]u32 = undefined;
    try out.writeAll("routing: layer: busiest 10% / 25% of experts take ...% of choices, unused experts\n");
    for (0..layers) |li| {
        const row = buf[0..experts];
        @memcpy(row, h[li * experts ..][0..experts]);
        std.mem.sort(u32, row, {}, std.sort.desc(u32));
        var all: f64 = 0;
        for (row) |v| all += @floatFromInt(v);
        var s10: f64 = 0;
        var s25: f64 = 0;
        var u: usize = 0;
        for (row, 0..) |v, i| {
            if (i < experts / 10) s10 += @floatFromInt(v);
            if (i < experts / 4) s25 += @floatFromInt(v);
            if (v == 0) u += 1;
        }
        tot10 += s10 / all;
        tot25 += s25 / all;
        unused += u;
        if (li % 8 == 0 or li == layers - 1) try out.print("  {d:>2}: {d:.0}% / {d:.0}%, {d} unused\n", .{ li, 100 * s10 / all, 100 * s25 / all, u });
    }
    const L: f64 = @floatFromInt(layers);
    try out.print("  mean: {d:.0}% / {d:.0}%, {d:.1} unused a layer (uniform would be 10% / 25%)\n", .{ 100 * tot10 / L, 100 * tot25 / L, @as(f64, @floatFromInt(unused)) / L });
}
