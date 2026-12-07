//! `zn bench prefill`: the parts of a prefill layer at the real shapes on random weights, no
//! model: the trunk's GEMMs on the GPU, the routed experts' copies to and from it, the CPU's
//! batched experts and its chunk attention at a context. `zn bench experts --prefill-gpu`
//! times the streamed experts. ZINC_BENCH_TOKENS: chunk sizes (default 512,1024,2048).
const std = @import("std");
const Gpu = @import("../engine/gpu.zig").Gpu;
const Mat = @import("../engine/mat.zig").Mat;
const Pool = @import("../engine/pool.zig").Pool;
const Config = @import("../engine/config.zig").Config;
const attn = @import("../engine/attn.zig");
const indexer = @import("../engine/indexer.zig");
const bpx = @import("../engine/bpx.zig");
const Rows = @import("../kv/pages.zig").Rows;
const xb = @import("xpf_bench.zig");
const f32ToBf16 = @import("../pack/safetensors.zig").f32ToBf16;

const H = 2048;
const H4 = 4 * H;
const E = 256;
// [rows, cols] of each matmul a layer, its hyper-connections, router and shared expert
const hc = [_][2]usize{ .{ 256, H4 }, .{ H4, 256 }, .{ 4, H4 } };
const tail = [_][2]usize{ .{ 256, H }, .{ 512, H }, .{ 512, H }, .{ 1, H }, .{ H, 512 } };
const gdn = [_][2]usize{ .{ 8192, H }, .{ 4096, H }, .{ 32, H }, .{ 32, H }, .{ H, 4096 } };
const att = [_][2]usize{ .{ 8192, H }, .{ 512, H }, .{ 512, H }, .{ 640, H }, .{ H, 4096 } };

pub fn run(io: std.Io, gpa: std.mem.Allocator, out: *std.Io.Writer) !u8 {
    var ns_buf: [8]usize = undefined;
    const ns = sizes(&ns_buf);
    const pool = try Pool.create(gpa, io, 8);
    defer pool.destroy();
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    try out.print("prefill parts at the real shapes, ms (best of 3; load {s})\n", .{loadAvg()});
    if (Gpu.init(gpa, 0)) |gpu| {
        defer gpu.deinit();
        try gpuParts(gpa, gpu, rnd, ns, out);
    } else |_| try out.writeAll("  no GPU: trunk skipped\n");
    try cpuExperts(gpa, pool, rnd, ns, out);
    try cpuAttn(gpa, pool, rnd, ns, out);
    return 0;
}

fn sizes(buf: []usize) []usize {
    const v = std.mem.span(std.c.getenv("ZINC_BENCH_TOKENS") orelse return dflt(buf));
    var n: usize = 0;
    var it = std.mem.tokenizeScalar(u8, v, ',');
    while (it.next()) |s| if (n < buf.len) {
        buf[n] = std.fmt.parseInt(usize, s, 10) catch continue;
        n += 1;
    };
    return if (n == 0) dflt(buf) else buf[0..n];
}

fn dflt(buf: []usize) []usize {
    @memcpy(buf[0..3], &[_]usize{ 512, 1024, 2048 });
    return buf[0..3];
}

fn loadAvg() []const u8 {
    var b: [64]u8 = undefined;
    const f = std.c.fopen("/proc/loadavg", "r") orelse return "?";
    defer _ = std.c.fclose(f);
    const n = std.c.fread(&b, 1, b.len, f);
    const s = std.mem.sliceTo(b[0..n], ' ');
    return std.heap.page_allocator.dupe(u8, s) catch "?";
}

fn ms(t0: u64) f64 {
    return @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e6;
}

/// Trunk GEMMs a GDN and an attention layer, and the routed experts' round trip.
fn gpuParts(gpa: std.mem.Allocator, gpu: *Gpu, rnd: std.Random, ns: []const usize, out: *std.Io.Writer) !void {
    gpu.act8 = true;
    const all = hc ++ hc ++ tail ++ gdn ++ att;
    var mats: [all.len]Mat = undefined;
    for (&mats, all) |*m, rc| {
        const raw = try gpa.alloc(u16, rc[0] * rc[1]);
        for (raw) |*v| v.* = f32ToBf16(rnd.floatNorm(f32) * 0.02);
        m.* = .{ .enc = .bf16, .rows = rc[0], .cols = rc[1], .data = std.mem.sliceAsBytes(raw) };
        try gpu.uploadQ8G(m.*, 6, false);
    }
    const nmax = std.mem.max(usize, ns);
    const xd = try gpu.allocF32(nmax * H4);
    defer gpu.freeDev(xd);
    const yd = try gpu.allocF32(nmax * H4);
    defer gpu.freeDev(yd);
    const host = try gpa.alloc(f32, nmax * H);
    @memset(host, 0.5);
    try out.writeAll("  GPU, a layer: trunk GEMMs (GDN layer, attention layer; GDN core and elementwise not included), routed round trip (x, logits down, y up)\n");
    for (ns) |n| {
        const base = hc.len * 2 + tail.len;
        const g = try chain(gpu, mats[0..base], mats[base..][0..gdn.len], n, xd, yd);
        const a = try chain(gpu, mats[0..base], mats[base + gdn.len ..][0..att.len], n, xd, yd);
        var trip: f64 = 1e9;
        for (0..3) |_| {
            const t0 = Gpu.now();
            try gpu.get(host[0 .. n * H], xd);
            try gpu.get(host[0 .. n * E], yd);
            try gpu.put(yd, host[0 .. n * H]);
            try gpu.get(host[0..1], yd);
            trip = @min(trip, ms(t0));
        }
        try out.print("    {d:>5} tokens: GDN layer {d:.2}, attention layer {d:.2}, round trip {d:.2}\n", .{ n, g, a, trip });
        try out.flush();
    }
}

fn chain(gpu: *Gpu, common: []const Mat, own: []const Mat, n: usize, xd: u64, yd: u64) !f64 {
    var best: f64 = 1e9;
    var one: [1]f32 = undefined;
    for (0..4) |r| {
        const t0 = Gpu.now();
        for (common) |m| try gpu.mmDev(m, n, xd, yd);
        for (own) |m| try gpu.mmDev(m, n, xd, yd);
        try gpu.get(&one, yd);
        if (r > 0) best = @min(best, ms(t0));
    }
    return best;
}

/// A layer's routed experts on the CPU's batched kernels (8 threads, ~1.4 GB of RAM).
fn cpuExperts(gpa: std.mem.Allocator, pool: *Pool, rnd: std.Random, ns: []const usize, out: *std.Io.Writer) !void {
    const lay: bpx.Layout = .{ .layers = 1, .experts = E, .hidden = H, .inter = 512 };
    const bytes = try gpa.alignedAlloc(u8, .fromByteUnits(4096), lay.fileBytes());
    defer gpa.free(bytes);
    rnd.bytes(bytes);
    const l = try bpx.layerAt(gpa, bytes, lay, 0, null);
    for (l.gu) |g| @memset(g.scales[0 .. g.rows * g.n_groups], @bitCast(@as(f16, 0.01)));
    for (l.dn) |d| @memset(d.scales[0 .. d.rows * d.n_groups], @bitCast(@as(f16, 0.01)));
    try out.writeAll("  CPU, a layer's routed experts (8 of 256 a token, 8 threads):");
    for (ns) |n| {
        const cpu = try xb.Cpu.init(gpa, rnd, n);
        const b = try xb.chunk(gpa, rnd, n);
        var best: f64 = 1e9;
        for (0..3) |_| {
            const t0 = Gpu.now();
            cpu.run(pool, l, &b, 0, E);
            best = @min(best, ms(t0));
        }
        try out.print(" {d} tokens {d:.1}", .{ n, best });
        try out.flush();
    }
    try out.writeAll("\n");
}

/// Prefill attention core of one layer (indexer selection, then blocks of tokens attending
/// in parallel, as attn.chunk) for a chunk at contexts of 4K and 32K tokens.
fn cpuAttn(gpa: std.mem.Allocator, pool: *Pool, rnd: std.Random, ns: []const usize, out: *std.Io.Writer) !void {
    var c: Config = undefined;
    c.num_heads = 16;
    c.num_kv_heads = 2;
    c.head_dim = 256;
    c.idx_group = 4;
    const ih = 4;
    const D = 128;
    const kb = 512;
    const kvd = c.num_kv_heads * c.head_dim;
    const qd = c.num_heads * c.head_dim;
    try out.writeAll("  CPU, a layer's chunk attention (select + attend, 8 threads):\n");
    for ([_]usize{ 4096, 32768 }) |p0| {
        try out.print("    context {d:>5}:", .{p0});
        const nmax = std.mem.max(usize, ns);
        const tot = p0 + nmax;
        var kr: Rows = .init(kvd * 2);
        defer kr.deinit(gpa);
        var vr: Rows = .init(kvd * 2);
        defer vr.deinit(gpa);
        var gr: Rows = .init(D * 4);
        defer gr.deinit(gpa);
        const row = try gpa.alloc(u16, kvd);
        defer gpa.free(row);
        for (0..tot) |t| for ([_]*Rows{ &kr, &vr }) |r| {
            for (row) |*b| b.* = f32ToBf16(rnd.floatNorm(f32));
            @memcpy(try r.put(gpa, t), std.mem.sliceAsBytes(row));
        };
        var key: [D]f32 = undefined;
        for (0..tot / 4) |g| {
            for (&key) |*v| v.* = rnd.floatNorm(f32);
            @memcpy(try gr.put(gpa, g), std.mem.sliceAsBytes(&key));
        }
        for (ns) |n| {
            const iq = try gpa.alloc(f32, n * (ih + 1) * D);
            defer gpa.free(iq);
            for (iq) |*v| v.* = rnd.floatNorm(f32);
            const q = try gpa.alloc(f32, n * qd);
            defer gpa.free(q);
            for (q) |*v| v.* = rnd.floatNorm(f32) * 0.1;
            const o = try gpa.alloc(f32, n * qd);
            defer gpa.free(o);
            const sel = try gpa.alloc(u32, n * kb);
            defer gpa.free(sel);
            var t_sel: f64 = 1e9;
            var t_att: f64 = 1e9;
            for (0..2) |_| {
                const t0 = Gpu.now();
                try indexer.selectChunk(pool, gpa, iq, (ih + 1) * D, .of(&gr, D), ih, D, p0, n, 4, kb, sel);
                const t1 = Gpu.now();
                try attendAll(gpa, pool, &c, &kr, &vr, sel, p0, n, kb, q, o);
                t_att = @min(t_att, ms(t1));
                t_sel = @min(t_sel, @as(f64, @floatFromInt(t1 - t0)) / 1e6);
            }
            try out.print(" {d} tokens {d:.1} (select {d:.1})", .{ n, t_sel + t_att, t_sel });
            try out.flush();
        }
        try out.writeAll("\n");
    }
}

fn attendAll(gpa: std.mem.Allocator, pool: *Pool, c: *const Config, kr: *const Rows, vr: *const Rows, sel: []const u32, p0: usize, n: usize, kb: usize, q: []const f32, o: []f32) !void {
    const wn = c.num_heads * (kb * 4 + 4);
    const blocks = @min(n, 4 * (pool.threads.len + 1));
    const w = try gpa.alloc(f32, blocks * wn);
    defer gpa.free(w);
    const Job = struct {
        c: *const Config,
        kr: *const Rows,
        vr: *const Rows,
        sel: []const u32,
        p0: usize,
        n: usize,
        kb: usize,
        blocks: usize,
        q: []const f32,
        o: []f32,
        w: []f32,
        wn: usize,
        fn work(p: *anyopaque, b: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            const d = j.c.num_heads * j.c.head_dim;
            for (b * j.n / j.blocks..(b + 1) * j.n / j.blocks) |t| {
                const pos = j.p0 + t;
                const ns = @min((pos + 1) / 4, j.kb);
                const n_tok = pos + 1;
                const ts = n_tok / 4 * 4;
                const n_vis = ns * 4 + (n_tok - ts);
                attn.attend(attn.Paged(u16), .of(j.kr, j.vr, j.c.num_kv_heads, j.c.head_dim), j.c, null, j.sel[t * j.kb ..][0..ns], n_tok, ts, j.q[t * d ..][0..d], j.w[b * j.wn ..][0 .. j.c.num_heads * n_vis], n_vis, j.o[t * d ..][0..d]);
            }
        }
    };
    var job: Job = .{ .c = c, .kr = kr, .vr = vr, .sel = sel, .p0 = p0, .n = n, .kb = kb, .blocks = blocks, .q = q, .o = o, .w = w, .wn = wn };
    pool.run(blocks, &job, Job.work);
}
