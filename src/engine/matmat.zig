//! Y[t] = W · X[t] for a batch of activations. Each weight row is decoded once and used for
//! every t, so a prefill chunk reads each routed expert once instead of once per token.
const std = @import("std");
const mat = @import("mat.zig");
const qmat = @import("qmat.zig");
const Pool = @import("pool.zig").Pool;

const V = @Vector(16, f32);
const rb = 4; // rows decoded together

pub const W = union(enum) {
    m: mat.Mat,
    q: qmat.QMat,

    pub fn rows(w: W) usize {
        return switch (w) {
            inline else => |v| v.rows,
        };
    }
    pub fn cols(w: W) usize {
        return switch (w) {
            inline else => |v| v.cols,
        };
    }
    pub fn rowsView(w: W, start: usize, n: usize) W {
        return switch (w) {
            .m => |v| .{ .m = v.rowsView(start, n) },
            .q => |v| .{ .q = v.rowsView(start, n) },
        };
    }
    pub fn willNeed(w: W) void {
        switch (w) {
            inline else => |v| v.willNeed(),
        }
    }
    pub fn matvecRange(w: W, x: []const f32, y: []f32, r0: usize, r1: usize) void {
        switch (w) {
            .m => |v| mat.matvecRange(v, x, y, r0, r1),
            .q => |v| qmat.matvecRange(v, x, y, r0, r1),
        }
    }
    /// Row r into buf[0..cols]; buf[cols..] is left undefined (callers re-zero padding).
    fn row(w: W, r: usize, buf: []f32) void {
        switch (w) {
            .m => |v| v.row(r, buf[0..v.cols]),
            .q => |v| qmat.dequantRowPadded(v, r, buf),
        }
    }
};

/// Rows [r0, r1) of y for all n tokens. x is [n][cols], y is [n][rows].
pub fn range(w: W, n: usize, x: []const f32, y: []f32, r0: usize, r1: usize) void {
    const C = w.cols();
    const R = w.rows();
    const Cp = std.mem.alignForward(usize, C, 16);
    std.debug.assert(Cp <= qmat.max_cols and x.len == n * C and y.len == n * R);
    var buf: [rb][qmat.max_cols + 256]f32 align(64) = undefined;
    var xp: [qmat.max_cols]f32 align(64) = undefined;
    @memset(xp[C..Cp], 0);
    var r = r0;
    while (r < r1) : (r += rb) {
        const k = @min(rb, r1 - r);
        for (0..k) |i| {
            w.row(r + i, &buf[i]);
            @memset(buf[i][C..Cp], 0);
        }
        for (0..n) |t| {
            const xs: []const f32 = if (C == Cp) x[t * C ..][0..C] else blk: {
                @memcpy(xp[0..C], x[t * C ..][0..C]);
                break :blk xp[0..Cp];
            };
            var acc: [rb]V = @splat(@splat(0));
            var c: usize = 0;
            while (c < Cp) : (c += 16) {
                const xv: V = xs[c..][0..16].*;
                inline for (0..rb) |i| acc[i] += @as(V, buf[i][c..][0..16].*) * xv;
            }
            for (0..k) |i| y[t * R + r + i] = @reduce(.Add, acc[i]);
        }
    }
}

pub fn run(pool: ?*Pool, w: W, n: usize, x: []const f32, y: []f32) void {
    const R = w.rows();
    const p = pool orelse return range(w, n, x, y, 0, R);
    const Job = struct {
        w: W,
        n: usize,
        x: []const f32,
        y: []f32,
        chunk: usize,
        fn work(ctx: *anyopaque, i: usize) void {
            const j: *@This() = @ptrCast(@alignCast(ctx));
            const r0 = i * j.chunk;
            range(j.w, j.n, j.x, j.y, r0, @min(j.w.rows(), r0 + j.chunk));
        }
    };
    const want = @max(1, @min(R / rb, (p.threads.len + 1) * 4));
    const chunk = std.mem.alignForward(usize, (R + want - 1) / want, rb);
    var job: Job = .{ .w = w, .n = n, .x = x, .y = y, .chunk = chunk };
    p.run((R + chunk - 1) / chunk, &job, Job.work);
}

/// ys[i] = ws[i] xs[i] for several matrices in one pool dispatch (a token's experts).
pub fn several(pool: *Pool, ws: []const W, xs: []const []const f32, ys: []const []f32) void {
    const Job = struct {
        ws: []const W,
        xs: []const []const f32,
        ys: []const []f32,
        per: usize,
        fn work(ctx: *anyopaque, t: usize) void {
            const j: *@This() = @ptrCast(@alignCast(ctx));
            const w = j.ws[t / j.per];
            const rows = w.rows();
            const chunk = (rows + j.per - 1) / j.per;
            const r0 = (t % j.per) * chunk;
            if (r0 < rows) w.matvecRange(j.xs[t / j.per], j.ys[t / j.per], r0, @min(rows, r0 + chunk));
        }
    };
    const per = @max(1, (pool.threads.len + 1) * 4 / @max(1, ws.len));
    var job: Job = .{ .ws = ws, .xs = xs, .ys = ys, .per = per };
    pool.run(ws.len * per, &job, Job.work);
}

test "batched multiply matches matvec for every encoding" {
    const gpa = std.testing.allocator;
    const pool = try Pool.create(gpa, std.testing.io, 3);
    defer pool.destroy();
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    for ([_]usize{ 1, 17, 64, 131 }) |C| {
        const R = 13;
        const n = 5;
        const wf = try gpa.alloc(f32, R * C);
        defer gpa.free(wf);
        for (wf) |*v| v.* = rnd.floatNorm(f32);
        const x = try gpa.alloc(f32, n * C);
        defer gpa.free(x);
        for (x) |*v| v.* = rnd.floatNorm(f32);
        const fmt: qmat.Format = .{ .bits = 3, .levels = 8 };
        const qd = try gpa.alloc(u8, R * fmt.rowBytes(C));
        defer gpa.free(qd);
        for (0..R) |r| _ = @import("quantize.zig").row(fmt, .{}, wf[r * C ..][0..C], qd[r * fmt.rowBytes(C) ..][0..fmt.rowBytes(C)]);
        const m: mat.Mat = .{ .enc = .f32, .rows = R, .cols = C, .data = std.mem.sliceAsBytes(wf) };
        const q: qmat.QMat = .{ .fmt = fmt, .rows = R, .cols = C, .data = qd };
        for ([_]W{ .{ .m = m }, .{ .q = q } }) |w| {
            var got: [n * R]f32 = undefined;
            var want: [R]f32 = undefined;
            run(pool, w, n, x, &got);
            for (0..n) |t| {
                switch (w) {
                    .m => |v| mat.matvec(v, x[t * C ..][0..C], &want),
                    .q => |v| qmat.matvec(v, x[t * C ..][0..C], &want),
                }
                for (want, got[t * R ..][0..R]) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-3 * (1 + @abs(a)));
            }
        }
    }
}
