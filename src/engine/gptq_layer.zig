//! GPTQ experts: a teacher-forced layer-major walk collects each expert's inputs, then
//! every expert of the layer is quantized with its own Hessians (gate_up from the MoE
//! input, down from silu(gate) * up of the original weights), one expert per pool task.
//! H = (X^T X + prior * layer average) / (n + prior), damped by damp * mean(diag).
const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const Pool = @import("pool.zig").Pool;
const Mat = @import("mat.zig").Mat;
const qmat = @import("qmat.zig");
const Format = qmat.Format;
const gptq = @import("gptq.zig");
const bpx = @import("bpx.zig");
const rot = @import("rot.zig");
const refine = @import("refine.zig");
const xfile = @import("xfile.zig");
const Walk = @import("walk.zig").Walk;
const Stats = @import("xwrite.zig").Stats;

pub const Options = struct {
    damp: f32 = 0.01,
    /// Pseudo-tokens of the layer-average Hessian mixed into each expert's.
    prior: f32 = 64,
    /// Experts with fewer tokens get imatrix RTN (diag(H) importance).
    min_tokens: usize = 8,
    window: usize = 2048,
    chunk: usize = 1024,
    /// Drop each layer's source pages when done (mmapped checkpoints only).
    release: bool = false,
    /// Bitplane only: rotate every expert's inputs (rot.zig). Weights become W R^T and the
    /// collected inputs R x, so the Hessians are R H R^T.
    rot_seed: ?u64 = null,
    /// Passes of rounding refinement after GPTQ (refine.zig); 0: off.
    refine: u8 = 0,
    /// Then refit each row's scales jointly with the codes fixed (stune.zig).
    scale_tune: bool = false,
    /// down from the quantized gate_up's activations with original targets (gptaq.zig).
    gptaq: bool = false,
    /// AWQ input scaling of down, folded into the up rows (awq.zig).
    awq: bool = false,
    /// Rounding: GPTQ or AutoRound (xtune.zig), its iterations and tokens a step.
    round: @import("xtune.zig").Round = .gptq,
    iters: u16 = 200,
    batch: u16 = 256,
    /// Keep at most this many tokens an expert (evenly spaced; 0: all). With a calibration
    /// text several times longer, rare experts get more samples while common ones stay
    /// capped: expert-balanced calibration at the cost of a longer walk.
    cap: usize = 0,
    /// Also measure every format's held-out error per layer (xerr.zig) into this table,
    /// over this many experts a layer.
    errors: ?*@import("xerr.zig").Table = null,
    err_samples: usize = 32,
    /// Write the experts (off: only the error table).
    write: bool = true,
    /// Quantize only layers [first, last): one chunk of a longer build, resumed into the
    /// same file. The walk still runs the layers before them (they feed the later ones).
    /// The header is not written: the caller writes it once its record lists every layer.
    layers: ?[2]usize = null,
    /// The GPU-resident trunk for the walk (walk_dev.zig), or null: the CPU.
    dev: ?*@import("devstep.zig").Dev = null,
};

/// Every routed expert's inputs of one layer, with token indices.
pub const Collector = struct {
    gpa: std.mem.Allocator,
    k: usize,
    H: usize,
    I: usize,
    base: *const usize,
    xs: []std.ArrayList(f32),
    act: []std.ArrayList(f32),
    tok: []std.ArrayList(u32),
    all: std.ArrayList(f32) = .empty,
    failed: bool = false,

    pub fn init(gpa: std.mem.Allocator, m: *const Model, base: *const usize) !Collector {
        const E = m.cfg.num_experts;
        const c: Collector = .{ .gpa = gpa, .k = m.cfg.top_k, .H = m.cfg.hidden_size, .I = m.cfg.moe_inter, .base = base, .xs = try gpa.alloc(std.ArrayList(f32), E), .act = try gpa.alloc(std.ArrayList(f32), E), .tok = try gpa.alloc(std.ArrayList(u32), E) };
        for (c.xs, c.act, c.tok) |*a, *b, *t| {
            a.* = .empty;
            b.* = .empty;
            t.* = .empty;
        }
        return c;
    }

    pub fn clear(c: *Collector) void {
        for (c.xs, c.act, c.tok) |*a, *b, *t| {
            a.clearAndFree(c.gpa);
            b.clearAndFree(c.gpa);
            t.clearAndFree(c.gpa);
        }
        c.all.clearAndFree(c.gpa);
    }

    pub fn deinit(c: *Collector) void {
        c.clear();
        c.gpa.free(c.xs);
        c.gpa.free(c.act);
        c.gpa.free(c.tok);
    }

    /// Every expert down to at most `cap` evenly spaced tokens.
    pub fn capTo(c: *Collector, cap: usize) void {
        for (c.xs, c.act, c.tok) |*a, *b, *t| {
            const n = t.items.len;
            if (n <= cap) continue;
            for (0..cap) |i| {
                const s = i * n / cap;
                @memmove(a.items[i * c.H ..][0..c.H], a.items[s * c.H ..][0..c.H]);
                @memmove(b.items[i * c.I ..][0..c.I], b.items[s * c.I ..][0..c.I]);
                t.items[i] = t.items[s];
            }
            a.shrinkAndFree(c.gpa, cap * c.H);
            b.shrinkAndFree(c.gpa, cap * c.I);
            t.shrinkAndFree(c.gpa, cap);
        }
    }

    pub fn count(c: *const Collector, e: usize) usize {
        return c.tok[e].items.len;
    }

    pub fn hook(c: *Collector) @import("state.zig").Collect {
        return .{ .ctx = c, .tokens = tokens, .expert = expert };
    }

    fn tokens(ctx: *anyopaque, x: []const f32) void {
        const c: *Collector = @ptrCast(@alignCast(ctx));
        c.all.appendSlice(c.gpa, x) catch {
            c.failed = true;
        };
    }

    fn expert(ctx: *anyopaque, e: usize, slots: []const u32, xs: []const f32, act: []const f32) void {
        const c: *Collector = @ptrCast(@alignCast(ctx));
        c.xs[e].appendSlice(c.gpa, xs) catch {
            c.failed = true;
        };
        c.act[e].appendSlice(c.gpa, act) catch {
            c.failed = true;
        };
        for (slots) |s| c.tok[e].append(c.gpa, @intCast(c.base.* + s / c.k)) catch {
            c.failed = true;
        };
    }
};

/// Mean of x x^T over the rows of all parts (lower triangle), across the pool.
pub fn avgGram(gpa: std.mem.Allocator, pool: ?*Pool, parts: []const []const f32, d: usize) ![]f32 {
    const T = 8;
    const Job = struct {
        parts: []const []const f32,
        d: usize,
        part: [T][]f32,
        xt: [T][]f32,
        fn work(p: *anyopaque, g: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            var i = g;
            while (i < j.parts.len) : (i += T) {
                const x = j.parts[i];
                const n = x.len / j.d;
                if (n == 0) continue;
                for (0..n) |t| for (0..j.d) |c| {
                    j.xt[g][c * n + t] = x[t * j.d + c];
                };
                @import("linalg.zig").gemmLower(j.d, n, 1, j.xt[g].ptr, n, x.ptr, j.d, j.part[g].ptr, j.d);
            }
        }
    };
    var job: Job = .{ .parts = parts, .d = d, .part = undefined, .xt = undefined };
    var most: usize = 0;
    var rows: usize = 0;
    for (parts) |x| {
        most = @max(most, x.len);
        rows += x.len / d;
    }
    const buf = try gpa.alloc(f32, T * (d * d + most));
    defer gpa.free(buf);
    @memset(buf, 0);
    for (0..T) |g| {
        job.part[g] = buf[g * d * d ..][0 .. d * d];
        job.xt[g] = buf[T * d * d + g * most ..][0..most];
    }
    if (pool) |p| p.run(T, &job, Job.work) else for (0..T) |g| Job.work(&job, g);
    const out = try gpa.alloc(f32, d * d);
    @memset(out, 0);
    for (0..T) |g| for (out, job.part[g]) |*o, v| {
        o.* += v;
    };
    const inv: f32 = 1 / @as(f32, @floatFromInt(@max(1, rows)));
    for (out) |*o| o.* *= inv;
    return out;
}

/// avgGram of the rows of x [n x d], cut in 64 slices.
pub fn avgRows(gpa: std.mem.Allocator, pool: ?*Pool, x: []const f32, d: usize) ![]f32 {
    var parts: [64][]const f32 = undefined;
    const n = x.len / d;
    for (&parts, 0..) |*p, i| p.* = x[i * n / 64 * d .. (i + 1) * n / 64 * d];
    return avgGram(gpa, pool, &parts, d);
}

/// H for inputs x [n x d] (lower), blended with the layer average; xt gets X^T.
pub fn buildH(x: []const f32, n: usize, d: usize, avg: ?[]const f32, prior: f32, xt: []f32, h: []f32) void {
    gptq.gram(x, n, d, xt, h);
    const nf: f32 = @floatFromInt(n);
    const p: f32 = if (avg != null) prior else 0;
    const inv = 1 / @max(nf + p, 1);
    if (avg) |a| {
        for (h, a) |*o, v| o.* = (o.* + p * v) * inv;
    } else for (h) |*o| {
        o.* *= inv;
    }
}

pub const Mode = enum { gptq, rtn };

/// Quantize w [rows x d] for inputs x [n x d]; e gets w - q. Returns in-sample
/// [||W X^T||^2, ||E X^T||^2]. Falls back to diag-weighted RTN below min_tokens or when
/// H stays indefinite after raising the damping.
pub fn quantW(gpa: std.mem.Allocator, mode: Mode, fmt: Format, rows: usize, d: usize, w: []const f32, x: []const f32, n: usize, avg: ?[]const f32, o: Options, e: []f32, codes: []u8, scales: []f16) ![2]f64 {
    const h = try gpa.alloc(f32, d * d);
    defer gpa.free(h);
    const xt = try gpa.alloc(f32, d * @max(n, 1));
    defer gpa.free(xt);
    buildH(x, n, d, avg, o.prior, xt, h);
    var done = false;
    if (mode == .gptq and n >= o.min_tokens) {
        const sc = try gpa.alloc(f32, 128 * d + d + rows * fmt.group);
        defer gpa.free(sc);
        const v = sc[128 * d ..][0..d];
        const t = sc[128 * d + d ..];
        // prepare consumes H: refinement keeps a copy
        const keep_h = o.refine > 0 or o.scale_tune;
        const hc = try gpa.alloc(f32, if (keep_h) d * d else 0);
        defer gpa.free(hc);
        var damp = o.damp;
        for (0..4) |_| {
            if (keep_h) @memcpy(hc, h);
            if (gptq.prepare(h, d, damp, sc[0 .. 128 * d], v)) {
                _ = gptq.solve(fmt, rows, d, w, h, v, e, t, codes, scales);
                if (keep_h) refine.regularize(hc, d, damp);
                if (o.refine > 0) _ = try refine.refine(gpa, fmt, rows, d, w, hc, o.refine, e, codes, scales);
                if (o.scale_tune) _ = try @import("stune.zig").tune(gpa, fmt, rows, d, hc, codes, scales, e);
                done = true;
                break;
            } else |_| {
                damp *= 10;
                buildH(x, n, d, avg, o.prior, xt, h);
            }
        }
    }
    if (!done) {
        const imp = try gpa.alloc(f32, d);
        defer gpa.free(imp);
        var mean: f64 = 0;
        for (0..d) |i| mean += h[i * d + i];
        mean /= @floatFromInt(d);
        const inv: f32 = if (mean > 0) @floatCast(1 / mean) else 1;
        for (imp, 0..) |*m, i| m.* = @max(h[i * d + i] * inv, 1e-3);
        gptq.rtn(fmt, rows, d, w, imp, e, codes, scales);
    }
    const ybuf = try gpa.alloc(f32, 64 * @max(n, 1));
    defer gpa.free(ybuf);
    return gptq.outErr(rows, d, w, e, xt, n, ybuf);
}

/// Codes [rows][cols] and scales [rows][cols/128] into kernel tiles of format k.
pub fn packBpx(k: bpx.Kind, rows: usize, cols: usize, codes: []const u8, scales: []const f16, data: []u8, sc: []u16) void {
    const G = 128;
    const ng = cols / G;
    const tb = k.tileBytes();
    for (0..rows / 8) |rt| for (0..ng) |g| {
        var tc: [8][G]u8 = undefined;
        for (0..8) |rr| @memcpy(&tc[rr], codes[(rt * 8 + rr) * cols + g * G ..][0..G]);
        const tile = data[(rt * ng + g) * tb ..][0..tb];
        bpx.xmat.pack(k, &tc, tile);
        // kernel: w = s (c - zp); ours: w = d (2c - (L-1)), so s = 2d
        for (0..8) |rr| sc[(rt * ng + g) * 8 + rr] = @bitCast(@as(f16, @floatCast(2.0 * @as(f32, scales[(rt * 8 + rr) * ng + g]))));
    };
}

/// Expert e's gate_up (or down) codes and scales into layer li's bytes (buf starts at the layer).
pub fn putBpx(l: bpx.Layout, li: usize, e: usize, down: bool, codes: []const u8, scales: []const f16, buf: []u8) void {
    const at = bpxAt(l, li, e, down, buf);
    packBpx(if (down) l.plan.dn[li] else l.plan.gu[li], if (down) l.hidden else 2 * l.inter, if (down) l.inter else l.hidden, codes, scales, at.data, at.scales);
}

/// Expert e's gate_up (or down) tiles and scales in layer li's bytes (buf starts at the layer).
pub fn bpxAt(l: bpx.Layout, li: usize, e: usize, down: bool, buf: []u8) struct { data: []u8, scales: []u16 } {
    const at = l.layerOffset(li);
    if (!down) return .{ .data = buf[l.guPlanesAt(li, e) - at ..][0..l.guPlanes(li)], .scales = @alignCast(std.mem.bytesAsSlice(u16, buf[l.guScalesAt(li, e) - at ..][0 .. 2 * l.guScales()])) };
    return .{ .data = buf[l.dnDataAt(li, e) - at ..][0..l.dnData(li)], .scales = @alignCast(std.mem.bytesAsSlice(u16, buf[l.dnScalesAt(li, e) - at ..][0 .. 2 * l.dnScales()])) };
}

/// Codes [rows][padded cols] and scales into qmat rows (xfile).
pub fn packRows(fmt: Format, rows: usize, cols: usize, codes: []const u8, scales: []const f16, out: []u8) void {
    const pc = fmt.paddedCols(cols);
    const ng = pc / fmt.group;
    var p: usize = 0;
    for (0..rows) |r| for (0..ng) |g| {
        std.mem.writeInt(u16, out[p..][0..2], @bitCast(scales[r * ng + g]), .little);
        p += 2;
        for (0..fmt.group / qmat.block) |b| {
            qmat.packBlock(fmt.bits, codes[r * pc + g * fmt.group + b * qmat.block ..][0..qmat.block], out[p..]);
            p += fmt.blockBytes();
        }
    };
}

/// Where the experts go: the bitplane file or a qmat experts file.
pub const Target = union(enum) {
    bpx: bpx.Layout,
    xfile: xfile.Layout,

    fn formats(t: Target, li: usize) [2]Format {
        return switch (t) {
            .bpx => |l| .{ l.plan.gu[li].format(), l.plan.dn[li].format() },
            .xfile => |l| .{ l.gate_up, l.down },
        };
    }
    fn layerBytes(t: Target, li: usize) usize {
        return switch (t) {
            .bpx => |l| l.layerBytes(li),
            .xfile => |l| l.gateUpBytes() + l.downBytes(),
        };
    }
    fn maxLayerBytes(t: Target) usize {
        return switch (t) {
            .bpx => |l| l.maxLayerBytes(),
            .xfile => |l| l.gateUpBytes() + l.downBytes(),
        };
    }
    fn layerOffset(t: Target, li: usize) usize {
        return switch (t) {
            inline else => |l| l.layerOffset(li),
        };
    }
};

pub const Totals = struct {
    gate_up: Stats = .{},
    down: Stats = .{},
    rtn: usize = 0,
    /// Nanoseconds in the walk and in quantizing (fill only).
    walk_ns: u64 = 0,
    quant_ns: u64 = 0,
};
const now = @import("gpu.zig").Gpu.now;

/// Whether experts go through xtune.expert, which takes down's inputs unrotated.
pub fn whole(o: Options) bool {
    return o.awq or o.round != .gptq;
}

/// Quantize layer li's experts into buf (the layer's bytes in the target's layout).
pub fn quantLayer(gpa: std.mem.Allocator, pool: ?*Pool, m: *const Model, li: usize, col: *const Collector, o: Options, target: Target, buf: []u8) !Totals {
    // tcq3 is quantized by its own trellis GPTQ (quantTcq3), not AWQ or AutoRound
    if (whole(o) and target == .bpx and (target.bpx.plan.gu[li] == .tcq3 or target.bpx.plan.dn[li] == .tcq3)) return error.TcqNeedsGptq;
    const c = &m.cfg;
    const E = c.num_experts;
    const avg_gu = try avgRows(gpa, pool, col.all.items, c.hidden_size);
    defer gpa.free(avg_gu);
    const parts = try gpa.alloc([]const f32, E);
    defer gpa.free(parts);
    for (parts, col.act) |*p, a| p.* = a.items;
    const avg_dn = try avgGram(gpa, pool, parts[0..E], c.moe_inter);
    defer gpa.free(avg_dn);
    if (whole(o)) @import("linalg.zig").symmetrize(avg_dn, c.moe_inter);
    const Job = struct {
        gpa: std.mem.Allocator,
        m: *const Model,
        li: usize,
        col: *const Collector,
        o: Options,
        target: Target,
        buf: []u8,
        avg: [2][]const f32,
        rot: ?rot.Rot,
        res: []Totals,
        failed: ?anyerror = null,
        fn work(p: *anyopaque, e: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            j.one(e) catch |err| {
                j.failed = err;
            };
        }
        fn one(j: *@This(), e: usize) !void {
            try shutdown.check(); // Ctrl+C: the caller drops the partial file
            const cf = &j.m.cfg;
            const hid = cf.hidden_size;
            const I = cf.moe_inter;
            const moe = &j.m.layers[j.li].moe;
            const fmts = j.target.formats(j.li);
            const n = j.col.count(e);
            if (whole(j.o)) return j.wholeExpert(e);
            var xq: ?[]f32 = null; // down's inputs through the quantized gate_up (gptaq)
            defer if (xq) |v| j.gpa.free(v);
            for (0..2) |k| {
                const rows = if (k == 0) 2 * I else hid;
                const d = if (k == 0) hid else I;
                const mat: Mat = if (k == 0) moe.gate_up.rowsView(e * rows, rows) else moe.down.rowsView(e * rows, rows);
                const fmt = fmts[k];
                const pc = fmt.paddedCols(d);
                const w = try j.gpa.alloc(f32, 2 * rows * d);
                defer j.gpa.free(w);
                const codes = try j.gpa.alloc(u8, rows * pc);
                defer j.gpa.free(codes);
                const scales = try j.gpa.alloc(f16, rows * pc / fmt.group);
                defer j.gpa.free(scales);
                for (0..rows) |r| mat.row(r, w[r * d ..][0..d]);
                if (j.rot) |ro| rot.rotateRows(if (k == 0) ro.gu else ro.dn, w[0 .. rows * d]);
                const x = if (k == 0) j.col.xs[e].items else j.col.act[e].items;
                const kind: ?bpx.Kind = switch (j.target) {
                    .bpx => |l| if (k == 0) l.plan.gu[j.li] else l.plan.dn[j.li],
                    .xfile => null,
                };
                const s = if (kind == .tcq3) blk: {
                    const at = bpxAt(j.target.bpx, j.li, e, k == 1, j.buf);
                    break :blk try @import("gptq_grid.zig").quantTcq3(j.gpa, rows, d, w[0 .. rows * d], x, n, j.avg[k], j.o, w[rows * d ..], at.data, at.scales);
                } else if (k == 1 and xq != null)
                    try @import("gptaq.zig").quantDown(j.gpa, fmt, rows, d, w[0 .. rows * d], x, xq.?, n, j.avg[k], j.o, w[rows * d ..], codes, scales)
                else
                    try quantW(j.gpa, .gptq, fmt, rows, d, w[0 .. rows * d], x, n, j.avg[k], j.o, w[rows * d ..], codes, scales);
                if (k == 0 and j.o.gptaq and n >= j.o.min_tokens) {
                    xq = try @import("gptaq.zig").actQ(j.gpa, x, n, hid, I, w[0 .. rows * d], w[rows * d ..]);
                    if (j.rot) |ro| rot.rotateRows(ro.dn, xq.?);
                }
                const st: Stats = .{ .energy = s[0], .err = s[1] };
                if (k == 0) j.res[e].gate_up = st else j.res[e].down = st;
                if (k == 0 and n < j.o.min_tokens and kind != .tcq3) j.res[e].rtn = 1;
                if (kind == .tcq3) continue; // quantTcq3 wrote the tiles
                j.put(e, k, rows, d, codes, scales);
            }
        }
        fn put(j: *@This(), e: usize, k: usize, rows: usize, d: usize, codes: []const u8, scales: []const f16) void {
            switch (j.target) {
                .bpx => |l| putBpx(l, j.li, e, k == 1, codes, scales, j.buf),
                .xfile => |l| {
                    const fmt = j.target.formats(j.li)[k];
                    const rb = fmt.rowBytes(d);
                    const off = if (k == 0) e * rows * rb else l.gateUpBytes() + e * rows * rb;
                    packRows(fmt, rows, d, codes, scales, j.buf[off..][0 .. rows * rb]);
                },
            }
        }
        fn wholeExpert(j: *@This(), e: usize) !void {
            const hid = j.m.cfg.hidden_size;
            const I = j.m.cfg.moe_inter;
            const moe = &j.m.layers[j.li].moe;
            const n = j.col.count(e);
            const w = try j.gpa.alloc(f32, 3 * I * hid);
            defer j.gpa.free(w);
            const gu = moe.gate_up.rowsView(e * 2 * I, 2 * I);
            for (0..2 * I) |r| gu.row(r, w[r * hid ..][0..hid]);
            const dn = moe.down.rowsView(e * hid, hid);
            for (0..hid) |r| dn.row(r, w[2 * I * hid + r * I ..][0..I]);
            var out = try @import("xtune.zig").expert(j.gpa, j.o, .{ .fmts = j.target.formats(j.li), .hid = hid, .inter = I, .n = n, .gu = w[0 .. 2 * I * hid], .dn = w[2 * I * hid ..], .x = j.col.xs[e].items, .act = j.col.act[e].items, .avg_gu = j.avg[0], .avg_dn = j.avg[1], .ro = j.rot, .seed = j.li * j.m.cfg.num_experts + e });
            defer out.deinit(j.gpa);
            for (0..2) |k| {
                const rows = if (k == 0) 2 * I else hid;
                const d = if (k == 0) hid else I;
                const x = if (k == 0) j.col.xs[e].items else out.xdn;
                const xt = try j.gpa.alloc(f32, d * @max(n, 1));
                defer j.gpa.free(xt);
                for (0..n) |t| for (0..d) |cc| {
                    xt[cc * n + t] = x[t * d + cc];
                };
                const ybuf = try j.gpa.alloc(f32, 64 * @max(n, 1));
                defer j.gpa.free(ybuf);
                const s = gptq.outErr(rows, d, out.w[k], out.e[k], xt, n, ybuf);
                const st: Stats = .{ .energy = s[0], .err = s[1] };
                if (k == 0) j.res[e].gate_up = st else j.res[e].down = st;
                j.put(e, k, rows, d, out.codes[k], out.scales[k]);
            }
            if (n < j.o.min_tokens) j.res[e].rtn = 1;
        }
    };
    const res = try gpa.alloc(Totals, E);
    defer gpa.free(res);
    @memset(res, .{});
    const ro: ?rot.Rot = if (o.rot_seed) |s| try rot.Rot.init(gpa, s, li, c.hidden_size, c.moe_inter) else null;
    defer if (ro) |r| r.deinit(gpa);
    var job: Job = .{ .gpa = gpa, .m = m, .li = li, .col = col, .o = o, .target = target, .buf = buf, .avg = .{ avg_gu, avg_dn }, .rot = ro, .res = res };
    if (pool) |p| p.run(E, &job, Job.work) else for (0..E) |e| Job.work(&job, e);
    if (job.failed) |err| return err;
    var tot: Totals = .{};
    for (res) |r| {
        tot.gate_up.add(r.gate_up);
        tot.down.add(r.down);
        tot.rtn += r.rtn;
    }
    return tot;
}

/// The collected inputs of layer li, rotated in place (x by R1, h by R2), one expert a task.
/// With act false, down's inputs stay as they are (xtune.expert scales them first).
pub fn rotateInputs(gpa: std.mem.Allocator, pool: ?*Pool, col: *Collector, seed: u64, li: usize, act: bool) !void {
    const r = try rot.Rot.init(gpa, seed, li, col.H, col.I);
    defer r.deinit(gpa);
    const Job = struct {
        col: *Collector,
        r: rot.Rot,
        act: bool,
        fn work(p: *anyopaque, e: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            if (e == j.col.xs.len) return rot.rotateRows(j.r.gu, j.col.all.items);
            rot.rotateRows(j.r.gu, j.col.xs[e].items);
            if (j.act) rot.rotateRows(j.r.dn, j.col.act[e].items);
        }
    };
    var job: Job = .{ .col = col, .r = r, .act = act };
    const n = col.xs.len + 1;
    if (pool) |p| p.run(n, &job, Job.work) else for (0..n) |e| Job.work(&job, e);
}

/// Walk ids through the model (teacher-forced) and write every layer's GPTQ experts to
/// sink (`put(offset, bytes)`), then the header: only a run without `layers`, which writes
/// the whole file. st must run bf16 experts.
pub fn fill(gpa: std.mem.Allocator, pool: ?*Pool, m: *const Model, st: *State, ids: []const u32, o: Options, target: Target, sink: anytype, log: ?*std.Io.Writer) !Totals {
    var walk = try Walk.init(gpa, m, st, ids, o.window, o.chunk);
    defer walk.deinit();
    walk.dev = o.dev;
    var col = try Collector.init(gpa, m, &walk.base);
    defer col.deinit();
    const buf = try gpa.alloc(u8, target.maxLayerBytes());
    defer gpa.free(buf);
    var tot: Totals = .{};
    const saved = st.collect;
    defer st.collect = saved;
    const lo = if (o.layers) |r| r[0] else 0;
    const hi = if (o.layers) |r| r[1] else m.layers.len;
    if (lo > hi or hi > m.layers.len) return error.BadLayerRange;
    // nothing of this chunk is left: only the header is written again, no walk
    for (0..if (lo == hi) 0 else hi) |li| {
        try shutdown.check();
        const mine = li >= lo;
        if (mine) st.collect = col.hook();
        const t0 = now();
        try walk.layer(li);
        const t1 = now();
        if (!mine) continue;
        tot.walk_ns += t1 - t0;
        defer tot.quant_ns += now() - t1;
        st.collect = null;
        if (col.failed) return error.OutOfMemory;
        if (o.cap > 0) col.capTo(o.cap);
        if (o.rot_seed) |s| try rotateInputs(gpa, pool, &col, s, li, !whole(o));
        if (o.errors) |t| try @import("xerr.zig").layer(gpa, pool, m, li, &col, o, o.err_samples, &t.rows[li]);
        const lb = buf[0..target.layerBytes(li)];
        const lt = if (o.write) try quantLayer(gpa, pool, m, li, &col, o, target, lb) else Totals{};
        col.clear();
        if (o.write) try sink.put(target.layerOffset(li), lb);
        tot.gate_up.add(lt.gate_up);
        tot.down.add(lt.down);
        tot.rtn += lt.rtn;
        if (o.release) {
            m.layers[li].moe.gate_up.dontNeed();
            m.layers[li].moe.down.dontNeed();
        }
        if (log) |w| {
            if (o.errors) |t| try logErrs(w, li, &t.rows[li]);
            if (o.write) try w.print("layer {d}/{d}: relative output error on the calibration tokens: gate_up {e:.3}, down {e:.3}\n", .{ li + 1, m.layers.len, lt.gate_up.rel(), lt.down.rel() });
            if (lt.rtn > 0) try w.print("  {d} experts under {d} tokens: imatrix rounding\n", .{ lt.rtn, o.min_tokens });
            try w.flush();
        }
    }
    if (o.write and o.layers == null) {
        var hbuf: [header_max]u8 = undefined;
        try sink.put(0, header(o, target, xfile.fingerprint(m), &hbuf));
    }
    return tot;
}

pub const header_max = @max(@sizeOf(bpx.Header), @sizeOf(xfile.Header));

/// The file's header, the last thing written to it: a file without it is an unfinished build,
/// which the loader refuses. `fill` writes it after a whole run; the caller of a chunk writes
/// it once its record lists every layer.
pub fn header(o: Options, target: Target, fp: u64, buf: *[header_max]u8) []const u8 {
    switch (target) {
        .bpx => |l| {
            const h = bpx.Header.make(fp, l, o.rot_seed);
            @memcpy(buf[0..@sizeOf(bpx.Header)], std.mem.asBytes(&h));
            return buf[0..@sizeOf(bpx.Header)];
        },
        .xfile => |l| {
            const h = l.header(fp);
            @memcpy(buf[0..@sizeOf(xfile.Header)], std.mem.asBytes(&h));
            return buf[0..@sizeOf(xfile.Header)];
        },
    }
}

fn logErrs(w: *std.Io.Writer, li: usize, r: *const @import("xerr.zig").Row) !void {
    try w.print("layer {d} held-out GPTQ error ({d} tokens) gate_up", .{ li + 1, r.held_tokens });
    for (bpx.Kind.all, r.gate_up) |k, e| try w.print(" {s} {e:.3}", .{ @tagName(k), e });
    try w.writeAll(", down");
    for (bpx.Kind.all, r.down) |k, e| try w.print(" {s} {e:.3}", .{ @tagName(k), e });
    try w.writeAll("\n");
}
