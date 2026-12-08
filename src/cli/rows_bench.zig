//! `zn bench rows`: the trunk's matrices as a speculative round runs them (round_dev's
//! calls, gpu_prec's default classes) at n = 1..16 rows on random weights: ms a round of a
//! GDN-GDN-GDN-attention period and the head, scaled to 40 layers and the full lm_head, the
//! skinny kernels against the batched ones (ZINC_NO_SKINNY), interleaved, with graphs.
const std = @import("std");
const engine = @import("../engine/model.zig");
const Mat = @import("../engine/mat.zig").Mat;
const gpu_zig = @import("../engine/gpu.zig");
const hal = @import("../gpu/hal.zig");
const Gpu = engine.Gpu;
const D = @import("../engine/descr.zig").qwen4_35b_a3b;

const H = D.hidden;
const ns = [_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16 };
const max_n = 16;
const full_vocab = 248320;

var seed: u64 = 0x2545f4914f6cdd1d;
fn next() u64 {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return seed;
}

const Prec = enum { q8, fine, bf16 };
/// One call: matrices run as one (mmDevMany) on input `in` (an index of ins).
const Call = struct { ms: []Mat, in: usize, p: Prec };

fn mat(a: std.mem.Allocator, rows: usize, cols: usize) !Mat {
    const v = try a.alloc(u16, rows * cols);
    for (v) |*x| {
        const r = next();
        x.* = @intCast((r & 0x8000) | ((121 + (r >> 16) % 2) << 7) | ((r >> 24) & 0x7f));
    }
    return .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(v) };
}

fn up(gpu: *Gpu, ms: []const Mat, p: Prec) !void {
    switch (p) {
        .q8 => try gpu.uploadQ8Many(ms),
        .fine => try gpu.uploadQ8ManyG(ms, 5, true),
        .bf16 => try gpu.uploadMany(ms),
    }
}

// inputs: [n][2048] x, [n][8192] normed streams, [n][256] rank, [n][4096] o, [n][512] sg
const in_cols = [_]usize{ H, 4 * H, D.hc_lowrank, 4096, D.shared_inter };

pub fn run(gpa: std.mem.Allocator, out: *std.Io.Writer) !u8 {
    defer out.flush() catch {};
    const gpu = Gpu.init(gpa, 0) catch {
        try out.writeAll("zn bench rows: no CUDA GPU\n");
        return 1;
    };
    defer gpu.deinit();
    gpu.act8 = true;
    gpu.spec.model = &D;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var calls: std.ArrayList(Call) = .empty;
    const add = struct {
        fn f(al: std.mem.Allocator, g: *Gpu, cs: *std.ArrayList(Call), sh: []const [2]usize, p: Prec, in: usize) !void {
            const ms = try al.alloc(Mat, sh.len);
            for (ms, sh) |*m, s| m.* = try mat(al, s[0], s[1]);
            try up(g, ms, p);
            try cs.append(al, .{ .ms = ms, .in = in, .p = p });
        }
    }.f;
    const H4 = 4 * H;
    const lr = D.hc_lowrank;
    // a period: three GDN layers and an attention one (x10 for 40 layers); ZINC_BENCH_ROOMY=1:
    // hyper and GDN in bf16 (gpu_prec.roomy_exact, cards with room)
    const roomy = std.c.getenv("ZINC_BENCH_ROOMY") != null;
    const hp: Prec = if (roomy) .bf16 else .fine;
    const gp: Prec = if (roomy) .bf16 else .q8;
    for (0..4) |li| {
        for (0..2) |_| { // the attention block's hyper-connection, then the MoE block's
            try add(a, gpu, &calls, &.{.{ lr, H4 }}, hp, 1);
            try add(a, gpu, &calls, &.{.{ D.hc, H4 }}, .bf16, 1);
            try add(a, gpu, &calls, &.{.{ H4, lr }}, hp, 2);
        }
        if (li < 3) {
            try add(a, gpu, &calls, &.{.{ 8192, H }}, gp, 0);
            try add(a, gpu, &calls, &.{.{ 4096, H }}, gp, 0);
            try add(a, gpu, &calls, &.{ .{ 32, H }, .{ 32, H } }, .bf16, 0);
            try add(a, gpu, &calls, &.{.{ H, 4096 }}, gp, 3);
        } else {
            try add(a, gpu, &calls, &.{ .{ 8192, H }, .{ 512, H }, .{ 512, H }, .{ 640, H } }, .q8, 0);
            try add(a, gpu, &calls, &.{.{ H, 4096 }}, .q8, 3);
        }
        try add(a, gpu, &calls, &.{.{ D.experts, H }}, .bf16, 0);
        try add(a, gpu, &calls, &.{.{ D.shared_inter, H }}, .q8, 0);
        try add(a, gpu, &calls, &.{.{ D.shared_inter, H }}, .q8, 0);
        try add(a, gpu, &calls, &.{.{ 1, H }}, .bf16, 0);
        try add(a, gpu, &calls, &.{.{ H, D.shared_inter }}, .q8, 4);
    }
    try add(a, gpu, &calls, &.{.{ lr, H4 }}, .q8, 1); // the mixer
    try add(a, gpu, &calls, &.{.{ H4, lr }}, .q8, 2);
    const vocab = full_vocab / 8;
    try add(a, gpu, &calls, &.{.{ vocab, H }}, .q8, 0);

    var ins: [in_cols.len]hal.DevPtr = undefined;
    for (&ins, in_cols) |*d, c| {
        d.* = try gpu.allocF32(max_n * c);
        const h = try a.alloc(f32, max_n * c);
        for (h) |*v| v.* = @as(f32, @floatFromInt(next() % 2001)) / 1000 - 1;
        try gpu.put(d.*, h);
        try gpu.quantX(d.*, c); // the step's x come with their int8 copy
    }
    defer for (ins) |d| gpu.freeDev(d);
    const y = try gpu.allocF32(max_n * vocab);
    defer gpu.freeDev(y);
    try out.print("trunk matrices of a round (period of 4 layers, vocab/8), {d} calls a round\n", .{calls.items.len});
    try out.flush();

    try gpu.segEnd();
    // ZINC_BENCH_SHAPES=1: each matrix alone first (=only: nothing else)
    if (std.c.getenv("ZINC_BENCH_SHAPES")) |v| {
        try shapes(gpu, calls.items, &ins, y, out);
        if (std.mem.eql(u8, std.mem.span(v), "only")) return 0;
    }
    gpu.graphs_on = hal.Backend.graphsAvailable(); // after the setup: copies sync
    // timed apart, each with its graphs: the period's layers (x10), the mixer, the lm_head's
    // eighth (x8)
    const nl = calls.items.len - 3;
    const groups = [3][]const Call{ calls.items[0..nl], calls.items[nl .. nl + 2], calls.items[nl + 2 ..] };
    const weight = [3]f64{ 10, 1, full_vocab / vocab };
    const reps = 15;
    var t: [2][ns.len][3][reps]f64 = undefined; // [skinny][n][group][rep]
    var one: [1]f32 = undefined;
    for (0..reps + 2) |r| for (0..2) |mode| for (ns, 0..) |n, ni| for (groups, 0..) |g, gi| {
        gpu_zig.skinny_off = mode == 0;
        gpu.stepBeginAt(1 + (mode * ns.len + ni) * 3 + gi);
        const w0 = Gpu.now();
        for (g) |c| try gpu.mmDevMany(c.ms, n, ins[c.in], y);
        try gpu.get(&one, y);
        if (r >= 2) t[mode][ni][gi][r - 2] = @as(f64, @floatFromInt(Gpu.now() - w0)) / 1e6;
    };
    gpu_zig.skinny_off = false;
    var full: [2][ns.len]f64 = @splat(@splat(0));
    for (0..2) |mode| for (0..ns.len) |ni| for (0..3) |gi| {
        const x = &t[mode][ni][gi];
        std.mem.sort(f64, x, {}, std.sort.asc(f64));
        full[mode][ni] += weight[gi] * x[reps / 2];
    };
    try out.writeAll("rows | batched: 40L ms  /n=1 | skinny: 40L ms  /n=1   (medians of 15, graphs)\n");
    for (ns, 0..) |n, ni| {
        try out.print("{d:>4} |", .{n});
        for (0..2) |mode| try out.print("  {d:>8.2} {d:>6.2}  |", .{ full[mode][ni], full[mode][ni] / full[mode][0] });
        try out.writeAll("\n");
    }
    if (std.c.getenv("ZINC_BENCH_PROF") != null) try kernels(gpa, gpu, calls.items, &ins, y, out);
    return 0;
}

/// Each kernel's time (events, graphs off) in a round of 1, 2 and 8 rows, skinny.
fn kernels(gpa: std.mem.Allocator, gpu: *Gpu, calls: []const Call, ins: []const hal.DevPtr, y: hal.DevPtr, out: *std.Io.Writer) !void {
    const prof = @import("../engine/gpu_prof.zig");
    gpu.graphs_on = false;
    var one: [1]f32 = undefined;
    for ([_]usize{ 1, 2, 8 }) |n| {
        prof.on = true;
        prof.reset();
        for (0..4) |_| {
            for (calls) |c| try gpu.mmDevMany(c.ms, n, ins[c.in], y);
            try gpu.get(&one, y);
        }
        prof.on = false;
        prof.collect();
        const rows = try prof.entries(gpa);
        defer gpa.free(rows);
        try out.print("rows {d}: kernel, calls, us a period\n", .{n});
        for (rows) |r| if (r.t.n > 0) try out.print("  {s:<36} {d:>4} {d:>8.1}\n", .{ r.k, r.t.n / 4, r.t.ms / 4 * 1e3 });
    }
}

/// Each distinct call alone: us a call (20 queued, best of 9: the GPU may be shared) at 1, 2, 4, 8, 16 rows.
fn shapes(gpu: *Gpu, calls: []const Call, ins: []const hal.DevPtr, y: hal.DevPtr, out: *std.Io.Writer) !void {
    gpu.graphs_on = false;
    var one: [1]f32 = undefined;
    const sn = [_]usize{ 1, 2, 4, 8, 16 };
    try out.writeAll("shape            prec   us at rows 1  2  4  8  16 (x the 1-row time)\n");
    for (calls, 0..) |c, ci| {
        var rows: usize = 0;
        for (c.ms) |m| rows += m.rows;
        const seen = for (calls[0..ci]) |e| {
            var r2: usize = 0;
            for (e.ms) |m| r2 += m.rows;
            if (r2 == rows and e.ms[0].cols == c.ms[0].cols and e.p == c.p) break true;
        } else false;
        if (seen) continue;
        var t: [sn.len][9]f64 = undefined;
        for (0..10) |r| for (sn, 0..) |n, ni| {
            try gpu.get(&one, y);
            const w0 = Gpu.now();
            for (0..20) |_| try gpu.mmDevMany(c.ms, n, ins[c.in], y);
            try gpu.get(&one, y);
            if (r > 0) t[ni][r - 1] = @as(f64, @floatFromInt(Gpu.now() - w0)) / 20e3;
        };
        try out.print("{d:>6}x{d:<6} {s:<5}", .{ rows, c.ms[0].cols, @tagName(c.p) });
        var base: f64 = 0;
        for (&t, 0..) |*x, ni| {
            std.mem.sort(f64, x, {}, std.sort.asc(f64));
            if (ni == 0) base = x[0];
            try out.print(" {d:>6.1}", .{x[0]});
            if (ni > 0) try out.print(" ({d:.2})", .{x[0] / base});
        }
        try out.writeAll("\n");
    }
}
