const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const Mat = @import("mat.zig").Mat;
const Model = @import("model.zig").Model;
const Pool = @import("pool.zig").Pool;
const qmat = @import("qmat.zig");
const quantize = @import("quantize.zig");
const xfile = @import("xfile.zig");
const Calib = @import("calib.zig").Calib;

/// Squared error and energy of what was quantized; err / energy is the relative weight error.
pub const Stats = struct {
    err: f64 = 0,
    energy: f64 = 0,

    pub fn add(a: *Stats, b: Stats) void {
        a.err += b.err;
        a.energy += b.energy;
    }
    pub fn rel(s: Stats) f64 {
        return if (s.energy > 0) s.err / s.energy else 0;
    }
};

const max_tasks = 64;

/// Quantize rows [r0, r0 + n) of the BF16 matrix `m` into `out`.
pub fn rows(pool: ?*Pool, fmt: qmat.Format, opts: quantize.Options, m: Mat, r0: usize, n: usize, out: []u8) Stats {
    const Job = struct {
        fmt: qmat.Format,
        opts: quantize.Options,
        m: Mat,
        r0: usize,
        n: usize,
        out: []u8,
        chunk: usize,
        stats: [max_tasks]Stats = @splat(.{}),
        fn work(p: *anyopaque, t: usize) void {
            const j: *@This() = @ptrCast(@alignCast(p));
            var w: [qmat.max_cols]f32 = undefined;
            const rb = j.fmt.rowBytes(j.m.cols);
            const end = @min(j.n, (t + 1) * j.chunk);
            for (t * j.chunk..end) |i| {
                const row = w[0..j.m.cols];
                j.m.row(j.r0 + i, row);
                for (row, 0..) |v, c| j.stats[t].energy += (if (j.opts.imp) |imp| imp[c] else 1) * v * v;
                j.stats[t].err += quantize.row(j.fmt, j.opts, row, j.out[i * rb ..][0..rb]);
            }
        }
    };
    var job: Job = .{ .fmt = fmt, .opts = opts, .m = m, .r0 = r0, .n = n, .out = out, .chunk = (n + max_tasks - 1) / max_tasks };
    const tasks = (n + job.chunk - 1) / job.chunk;
    if (pool) |p| p.run(tasks, &job, Job.work) else for (0..tasks) |t| Job.work(&job, t);
    var s: Stats = .{};
    for (job.stats[0..tasks]) |t| s.add(t);
    return s;
}

pub const Totals = struct { gate_up: Stats = .{}, down: Stats = .{} };

/// Quantize every expert into `sink`, which takes `put(offset, bytes)`. Reports per layer to `log`.
/// `release` drops each source expert's pages when done (mmap'd checkpoints only).
/// With `calib`, errors are weighted by each expert's input importance.
pub fn fill(gpa: std.mem.Allocator, pool: ?*Pool, model: *const Model, l: xfile.Layout, opts: quantize.Options, calib: ?*const Calib, release: bool, sink: anytype, log: ?*std.Io.Writer) !Totals {
    const I2 = 2 * l.inter;
    const gu_bytes = I2 * l.gate_up.rowBytes(l.hidden);
    const dn_bytes = l.hidden * l.down.rowBytes(l.inter);
    const buf = try gpa.alloc(u8, @max(gu_bytes, dn_bytes));
    defer gpa.free(buf);
    const imp_gu = try gpa.alloc(f32, l.hidden);
    defer gpa.free(imp_gu);
    const imp_dn = try gpa.alloc(f32, l.inter);
    defer gpa.free(imp_dn);
    var o_gu = opts;
    var o_dn = opts;
    var tot: Totals = .{};
    for (model.layers, 0..) |*layer, li| {
        const at = l.layerOffset(li);
        var layer_tot: Totals = .{};
        for (0..l.experts) |e| {
            try shutdown.check(); // Ctrl+C: the caller drops the partial file
            const gu = layer.moe.gate_up.rowsView(e * I2, I2);
            const dn = layer.moe.down.rowsView(e * l.hidden, l.hidden);
            if (release and e + 1 < l.experts) {
                layer.moe.gate_up.rowsView((e + 1) * I2, I2).willNeed();
                layer.moe.down.rowsView((e + 1) * l.hidden, l.hidden).willNeed();
            }
            if (calib) |cb| {
                cb.importance(li, e, false, imp_gu);
                cb.importance(li, e, true, imp_dn);
                o_gu.imp = imp_gu;
                o_dn.imp = imp_dn;
            }
            layer_tot.gate_up.add(rows(pool, l.gate_up, o_gu, layer.moe.gate_up, e * I2, I2, buf[0..gu_bytes]));
            try sink.put(at + e * gu_bytes, buf[0..gu_bytes]);
            layer_tot.down.add(rows(pool, l.down, o_dn, layer.moe.down, e * l.hidden, l.hidden, buf[0..dn_bytes]));
            try sink.put(at + l.gateUpBytes() + e * dn_bytes, buf[0..dn_bytes]);
            if (release) {
                gu.dontNeed();
                dn.dontNeed();
            }
        }
        tot.gate_up.add(layer_tot.gate_up);
        tot.down.add(layer_tot.down);
        if (log) |w| {
            try w.print("layer {d}/{d}: relative weight error gate_up {e:.3}, down {e:.3}\n", .{ li + 1, l.layers, layer_tot.gate_up.rel(), layer_tot.down.rel() });
            try w.flush();
        }
    }
    const h = l.header(xfile.fingerprint(model));
    try sink.put(0, std.mem.asBytes(&h));
    return tot;
}

/// A sink over a byte buffer (for tests and small models).
pub const MemSink = struct {
    bytes: []u8,
    pub fn put(self: *MemSink, at: usize, data: []const u8) !void {
        @memcpy(self.bytes[at..][0..data.len], data);
    }
};
