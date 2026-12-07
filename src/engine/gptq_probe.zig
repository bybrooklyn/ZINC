//! One layer's quality before a full run: walk to layer li, collect its expert inputs, and
//! for a sample of experts compare imatrix RTN with GPTQ by relative output error
//! ||(W - Q) X^T||^2 / ||W X^T||^2, on tokens not used to fit (every 4th block of 64).
//! With o.refine, GPTQ + refinement is a third column.
const std = @import("std");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const Pool = @import("pool.zig").Pool;
const Format = @import("qmat.zig").Format;
const gptq = @import("gptq.zig");
const gl = @import("gptq_layer.zig");
const Walk = @import("walk.zig").Walk;
const Stats = @import("xwrite.zig").Stats;

const max_dn = 4;
fn heldOut(t: u32) bool {
    return (t / 64) % 4 == 3;
}

/// Per sampled expert: [gate, up, down formats...][rtn, gptq, refined] held-out, and in-sample.
const Res = struct {
    e: usize = 0,
    n: usize = 0,
    ne: usize = 0,
    held: [2 + max_dn][3]Stats = @splat(@splat(.{})),
    fit: [2 + max_dn][3]Stats = @splat(@splat(.{})),
};

const pad: [64]u8 = @splat(' ');
fn modes(o: gl.Options) usize {
    return if (o.refine > 0) 3 else 2;
}

fn arrows(out: *std.Io.Writer, s: [3]Stats, nm: usize) !void {
    for (0..nm) |mi| try out.print("{s}{e:.3}", .{ if (mi == 0) "  " else " -> ", s[mi].rel() });
}

pub fn run(gpa: std.mem.Allocator, pool: ?*Pool, m: *const Model, st: *State, ids: []const u32, li: usize, o: gl.Options, samples: usize, down_bits: []const u8, out: *std.Io.Writer) !void {
    const c = &m.cfg;
    const H = c.hidden_size;
    const I = c.moe_inter;
    const E = c.num_experts;
    std.debug.assert(down_bits.len <= max_dn);
    var walk = try Walk.init(gpa, m, st, ids, o.window, o.chunk);
    defer walk.deinit();
    var col = try gl.Collector.init(gpa, m, &walk.base);
    defer col.deinit();
    for (0..li) |l| {
        try walk.layer(l);
        try out.print("\rwalked layer {d}/{d}", .{ l + 1, li });
        try out.flush();
    }
    const saved = st.collect;
    st.collect = col.hook();
    try walk.layer(li);
    st.collect = saved;
    if (col.failed) return error.OutOfMemory;

    // layer averages from the fitting tokens only
    var train: std.ArrayList(f32) = .empty;
    defer train.deinit(gpa);
    for (0..col.all.items.len / H) |t| if (!heldOut(@intCast(t))) try train.appendSlice(gpa, col.all.items[t * H ..][0..H]);
    var acts: std.ArrayList(f32) = .empty;
    defer acts.deinit(gpa);
    for (0..E) |e| for (col.tok[e].items, 0..) |t, r| if (!heldOut(t)) try acts.appendSlice(gpa, col.act[e].items[r * I ..][0..I]);
    const avg = [2][]f32{ try gl.avgRows(gpa, pool, train.items, H), try gl.avgRows(gpa, pool, acts.items, I) };
    defer for (avg) |a| gpa.free(a);

    // experts by token count, sampled evenly from busiest to idlest
    var order: [1024]u32 = undefined;
    for (0..E) |e| order[e] = @intCast(e);
    std.mem.sort(u32, order[0..E], &col, struct {
        fn f(cl: *gl.Collector, a: u32, b: u32) bool {
            return cl.count(a) > cl.count(b);
        }
    }.f);
    const ns = @min(samples, E);
    const res = try gpa.alloc(Res, ns);
    defer gpa.free(res);
    for (res, 0..) |*r, i| r.* = .{ .e = order[i * E / ns] };

    const Job = struct {
        gpa: std.mem.Allocator,
        m: *const Model,
        li: usize,
        col: *const gl.Collector,
        o: gl.Options,
        avg: [2][]const f32,
        down_bits: []const u8,
        res: []Res,
        failed: ?anyerror = null,
        fn work(p: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            j.one(&j.res[i]) catch |err| {
                j.failed = err;
            };
        }
        fn one(j: *@This(), r: *Res) !void {
            const cf = &j.m.cfg;
            const hid = cf.hidden_size;
            const in = cf.moe_inter;
            const moe = &j.m.layers[j.li].moe;
            const e = r.e;
            for (0..1 + j.down_bits.len) |k| {
                const rows = if (k == 0) 2 * in else hid;
                const d = if (k == 0) hid else in;
                const fmt: Format = if (k == 0) .{ .bits = 3, .levels = 8, .group = 128 } else blk: {
                    const b = j.down_bits[k - 1];
                    break :blk .{ .bits = b, .levels = if (b == 8) 255 else @as(u8, 1) << @intCast(b), .group = 128 };
                };
                const src = if (k == 0) j.col.xs[e].items else j.col.act[e].items;
                var xtr: std.ArrayList(f32) = .empty;
                defer xtr.deinit(j.gpa);
                var xev: std.ArrayList(f32) = .empty;
                defer xev.deinit(j.gpa);
                for (j.col.tok[e].items, 0..) |t, row| try (if (heldOut(t)) &xev else &xtr).appendSlice(j.gpa, src[row * d ..][0..d]);
                const n = xtr.items.len / d;
                const ne = xev.items.len / d;
                r.n = n;
                r.ne = ne;
                const xt = try j.gpa.alloc(f32, d * @max(ne, 1));
                defer j.gpa.free(xt);
                for (0..ne) |t| for (0..d) |cc| {
                    xt[cc * ne + t] = xev.items[t * d + cc];
                };
                const w = try j.gpa.alloc(f32, 2 * rows * d);
                defer j.gpa.free(w);
                const mat = if (k == 0) moe.gate_up.rowsView(e * rows, rows) else moe.down.rowsView(e * rows, rows);
                for (0..rows) |row| mat.row(row, w[row * d ..][0..d]);
                const ew = w[rows * d ..];
                const pc = fmt.paddedCols(d);
                const codes = try j.gpa.alloc(u8, rows * pc);
                defer j.gpa.free(codes);
                const scales = try j.gpa.alloc(f16, rows * pc / 128);
                defer j.gpa.free(scales);
                const ybuf = try j.gpa.alloc(f32, 64 * @max(ne, 1));
                defer j.gpa.free(ybuf);
                for (0..modes(j.o)) |mi| {
                    var jo = j.o;
                    if (mi < 2) jo.refine = 0;
                    const s = try gl.quantW(j.gpa, if (mi == 0) .rtn else .gptq, fmt, rows, d, w[0 .. rows * d], xtr.items, n, j.avg[@min(k, 1)], jo, ew, codes, scales);
                    if (k == 0) {
                        // gate rows then up rows
                        for (0..2) |h| {
                            const q = gptq.outErr(in, d, w[h * in * d ..], ew[h * in * d ..], xt, ne, ybuf);
                            r.held[h][mi] = .{ .energy = q[0], .err = q[1] };
                        }
                        r.fit[0][mi] = .{ .energy = s[0], .err = s[1] };
                    } else {
                        const q = gptq.outErr(rows, d, w, ew, xt, ne, ybuf);
                        r.held[1 + k][mi] = .{ .energy = q[0], .err = q[1] };
                        r.fit[1 + k][mi] = .{ .energy = s[0], .err = s[1] };
                    }
                }
            }
        }
    };
    var job: Job = .{ .gpa = gpa, .m = m, .li = li, .col = &col, .o = o, .avg = .{ avg[0], avg[1] }, .down_bits = down_bits, .res = res };
    if (pool) |p| p.run(ns, &job, Job.work) else for (0..ns) |i| Job.work(&job, i);
    if (job.failed) |err| return err;

    try out.print("\nlayer {d}, {d} tokens ({d} fit, rest held out), damp {d}, prior {d}, min tokens {d}\n", .{ li, ids.len, train.items.len / H, o.damp, o.prior, o.min_tokens });
    const nm = modes(o);
    try out.print("relative output error on held-out tokens, imatrix RTN -> GPTQ{s} (gate_up 3-bit/128)\n", .{if (nm == 3) " -> GPTQ + refinement" else ""});
    try out.print("expert  fit/held   gate{s}  up{s}", .{ pad[0 .. 20 + 13 * (nm - 2)], pad[0 .. 22 + 13 * (nm - 2)] });
    for (down_bits) |b| try out.print("down {d}-bit{s}", .{ b, pad[0 .. 17 + 13 * (nm - 2)] });
    try out.writeAll("\n");
    var tot: Res = .{};
    for (res) |r| {
        try out.print("{d:>6} {d:>5}/{d:<5}", .{ r.e, r.n, r.ne });
        for (0..2 + down_bits.len) |k| {
            try arrows(out, r.held[k], nm);
            for (0..nm) |mi| {
                tot.held[k][mi].add(r.held[k][mi]);
                tot.fit[k][mi].add(r.fit[k][mi]);
            }
        }
        try out.writeAll("\n");
    }
    try out.print("all held out    ", .{});
    for (0..2 + down_bits.len) |k| try arrows(out, tot.held[k], nm);
    try out.writeAll("\nall fit tokens  gate_up");
    try arrows(out, tot.fit[0], nm);
    for (down_bits, 0..) |b, i| {
        try out.print(", down {d}-bit", .{b});
        try arrows(out, tot.fit[2 + i], nm);
    }
    try out.writeAll("\n");
    try out.flush();
}
