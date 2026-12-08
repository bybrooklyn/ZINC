//! f32 products for training: Y = X Wᵀ, dX += dY W, dW += dYᵀ X. W is any Mat (decoded
//! a tile of rows at a time, so a BF16 lm_head needs no f32 copy); X rows are positions.
const std = @import("std");
const Mat = @import("../engine/mat.zig").Mat;
const Pool = @import("../engine/pool.zig").Pool;

const V = @Vector(16, f32);

/// An f32 slice as a [rows][cols] Mat.
pub fn fm(rows: usize, cols: usize, w: []const f32) Mat {
    std.debug.assert(w.len == rows * cols);
    return .{ .enc = .f32, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(w) };
}

fn tileRows(c: usize) usize {
    return std.math.clamp(32768 / @max(c, 1), 4, 64) / 4 * 4;
}

fn tasks(pool: ?*Pool, rows: usize, tile: usize) usize {
    const t = if (pool) |p| p.threads.len + 1 else 1;
    return @max(1, @min(4 * t, (rows + tile - 1) / tile));
}

/// Rows [r0, r1) of w as f32 into buf ([n][cols]); an f32 Mat is used in place.
fn rowsOf(w: Mat, r0: usize, r1: usize, buf: []f32) []const f32 {
    const c = w.cols;
    if (direct(w)) return @alignCast(std.mem.bytesAsSlice(f32, w.data[r0 * c * 4 .. r1 * c * 4]));
    for (r0..r1) |r| w.row(r, buf[(r - r0) * c ..][0..c]);
    return buf[0 .. (r1 - r0) * c];
}

fn direct(w: Mat) bool {
    return w.enc == .f32 and @intFromPtr(w.data.ptr) % 4 == 0;
}

fn dot(a: []const f32, b: []const f32) f32 {
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + 16 <= a.len) : (i += 16) acc += @as(V, a[i..][0..16].*) * @as(V, b[i..][0..16].*);
    var s = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) s += a[i] * b[i];
    return s;
}

pub fn axpy(g: f32, x: []const f32, y: []f32) void {
    const gv: V = @splat(g);
    var i: usize = 0;
    while (i + 16 <= y.len) : (i += 16) y[i..][0..16].* = @as(V, y[i..][0..16].*) + gv * @as(V, x[i..][0..16].*);
    while (i < y.len) : (i += 1) y[i] += g * x[i];
}

const Job = struct {
    w: Mat,
    n: usize,
    a: []const f32, // x (fwd) or dy (bwdX)
    out: []f32,
    per: usize,
    bufs: []f32,
    tile: usize,
    acc: []f32, // bwdX: one [n][cols] per task, or empty to add into out

    fn fwd(p: *anyopaque, t: usize) void {
        const j: *Job = @ptrCast(@alignCast(p));
        const C = j.w.cols;
        const R = j.w.rows;
        const buf = if (j.bufs.len == 0) j.bufs else j.bufs[t * j.tile * C ..][0 .. j.tile * C];
        var r0 = t * j.per;
        const end = @min(R, r0 + j.per);
        while (r0 < end) : (r0 += j.tile) {
            const r1 = @min(end, r0 + j.tile);
            const w = rowsOf(j.w, r0, r1, buf);
            var i: usize = 0;
            if (C % 16 == 0) while (i + 4 <= j.n) : (i += 4) {
                var r = r0;
                while (r + 4 <= r1) : (r += 4) block4(j.a[i * C ..][0 .. 4 * C], w[(r - r0) * C ..][0 .. 4 * C], j.out[i * R + r ..], R);
                for (r..r1) |q| for (0..4) |ii| {
                    j.out[(i + ii) * R + q] = dot(j.a[(i + ii) * C ..][0..C], w[(q - r0) * C ..][0..C]);
                };
            };
            for (i..j.n) |ii| {
                const x = j.a[ii * C ..][0..C];
                for (r0..r1) |r| j.out[ii * R + r] = dot(x, w[(r - r0) * C ..][0..C]);
            }
        }
    }

    /// Four positions by four rows, sixteen accumulators.
    fn block4(x: []const f32, w: []const f32, out: []f32, R: usize) void {
        const C = x.len / 4;
        var acc: [4][4]V = @splat(@splat(@splat(0)));
        var c: usize = 0;
        while (c < C) : (c += 16) {
            var wv: [4]V = undefined;
            inline for (0..4) |q| wv[q] = w[q * C + c ..][0..16].*;
            inline for (0..4) |i| {
                const xv: V = x[i * C + c ..][0..16].*;
                inline for (0..4) |q| acc[i][q] += xv * wv[q];
            }
        }
        inline for (0..4) |i| inline for (0..4) |q| {
            out[i * R + q] = @reduce(.Add, acc[i][q]);
        };
    }

    fn bwd(p: *anyopaque, t: usize) void {
        const j: *Job = @ptrCast(@alignCast(p));
        const C = j.w.cols;
        const R = j.w.rows;
        const buf = if (j.bufs.len == 0) j.bufs else j.bufs[t * j.tile * C ..][0 .. j.tile * C];
        const acc = if (j.acc.len == 0) j.out else j.acc[t * j.n * C ..][0 .. j.n * C];
        if (j.acc.len != 0) @memset(acc, 0);
        var r0 = t * j.per;
        const end = @min(R, r0 + j.per);
        while (r0 < end) : (r0 += j.tile) {
            const r1 = @min(end, r0 + j.tile);
            const w = rowsOf(j.w, r0, r1, buf);
            for (0..j.n) |i| {
                const g = j.a[i * R ..][r0..r1];
                const d = acc[i * C ..][0..C];
                var r: usize = 0;
                while (r + 4 <= g.len) : (r += 4) axpy4(g[r..][0..4].*, w[r * C ..][0 .. 4 * C], d);
                while (r < g.len) : (r += 1) if (g[r] != 0) axpy(g[r], w[r * C ..][0..C], d);
            }
        }
    }

    /// bwd over every row for positions [t * per, ...) straight into out (many positions).
    fn bwdPos(p: *anyopaque, t: usize) void {
        const j: *Job = @ptrCast(@alignCast(p));
        const C = j.w.cols;
        const R = j.w.rows;
        const buf = if (j.bufs.len == 0) j.bufs else j.bufs[t * j.tile * C ..][0 .. j.tile * C];
        const p0 = @min(j.n, t * j.per);
        const p1 = @min(j.n, p0 + j.per);
        var r0: usize = 0;
        while (r0 < R) : (r0 += j.tile) {
            const r1 = @min(R, r0 + j.tile);
            const w = rowsOf(j.w, r0, r1, buf);
            for (p0..p1) |i| {
                const g = j.a[i * R ..][r0..r1];
                const d = j.out[i * C ..][0..C];
                var r: usize = 0;
                while (r + 4 <= g.len) : (r += 4) axpy4(g[r..][0..4].*, w[r * C ..][0 .. 4 * C], d);
                while (r < g.len) : (r += 1) if (g[r] != 0) axpy(g[r], w[r * C ..][0..C], d);
            }
        }
    }
};

/// d += Σ g[i] w[i] over four rows of w.
fn axpy4(g: [4]f32, w: []const f32, d: []f32) void {
    if (g[0] == 0 and g[1] == 0 and g[2] == 0 and g[3] == 0) return;
    const C = d.len;
    const gv = [4]V{ @splat(g[0]), @splat(g[1]), @splat(g[2]), @splat(g[3]) };
    var c: usize = 0;
    while (c + 16 <= C) : (c += 16) {
        var a: V = d[c..][0..16].*;
        inline for (0..4) |k| a += gv[k] * @as(V, w[k * C + c ..][0..16].*);
        d[c..][0..16].* = a;
    }
    while (c < C) : (c += 1) {
        inline for (0..4) |k| d[c] += g[k] * w[k * C + c];
    }
}

/// y[n][R] = x[n][C] wᵀ.
pub fn fwd(gpa: std.mem.Allocator, pool: ?*Pool, w: Mat, n: usize, x: []const f32, y: []f32) !void {
    std.debug.assert(x.len >= n * w.cols and y.len >= n * w.rows);
    const tile = tileRows(w.cols);
    const nt = tasks(pool, w.rows, tile);
    const per = std.mem.alignForward(usize, (w.rows + nt - 1) / nt, 4);
    const bufs = try gpa.alloc(f32, if (direct(w)) 0 else nt * tile * w.cols);
    defer gpa.free(bufs);
    var j: Job = .{ .w = w, .n = n, .a = x, .out = y, .per = per, .bufs = bufs, .tile = tile, .acc = &.{} };
    const k = (w.rows + per - 1) / per;
    if (pool) |p| p.run(k, &j, Job.fwd) else for (0..k) |t| Job.fwd(&j, t);
}

/// Accumulator floats (tasks x n x C) past which bwdX splits positions instead of rows.
pub var pos_split: usize = 8 << 20;

/// dx[n][C] += dy[n][R] w.
pub fn bwdX(gpa: std.mem.Allocator, pool: ?*Pool, w: Mat, n: usize, dy: []const f32, dx: []f32) !void {
    const C = w.cols;
    std.debug.assert(dy.len >= n * w.rows and dx.len >= n * C);
    const tile = tileRows(C);
    const nt = if (n * C * w.rows < 1 << 16) 1 else tasks(pool, w.rows, tile);
    if (pool != null and nt > 1 and nt * n * C > pos_split and n >= 2 * nt) { // big accumulators: split positions
        const pp = (n + nt - 1) / nt;
        const bufs = try gpa.alloc(f32, if (direct(w)) 0 else nt * tile * C);
        defer gpa.free(bufs);
        var j: Job = .{ .w = w, .n = n, .a = dy, .out = dx, .per = pp, .bufs = bufs, .tile = tile, .acc = &.{} };
        pool.?.run(nt, &j, Job.bwdPos);
        return;
    }
    const per = std.mem.alignForward(usize, (w.rows + nt - 1) / nt, 4);
    const k = (w.rows + per - 1) / per;
    const bufs = try gpa.alloc(f32, if (direct(w)) 0 else k * tile * C);
    defer gpa.free(bufs);
    const acc = try gpa.alloc(f32, if (k == 1) 0 else k * n * C);
    defer gpa.free(acc);
    var j: Job = .{ .w = w, .n = n, .a = dy, .out = dx, .per = per, .bufs = bufs, .tile = tile, .acc = acc };
    if (pool != null and k > 1) pool.?.run(k, &j, Job.bwd) else for (0..k) |t| Job.bwd(&j, t);
    if (k == 1) return;
    const Sum = struct {
        acc: []const f32,
        dx: []f32,
        k: usize,
        len: usize,
        fn work(p: *anyopaque, t: usize) void {
            const s: *@This() = @ptrCast(@alignCast(p));
            const step = (s.len + 63) / 64;
            const lo = @min(s.len, t * step);
            const hi = @min(s.len, lo + step);
            for (0..s.k) |i| axpy(1, s.acc[i * s.len ..][lo..hi], s.dx[lo..hi]);
        }
    };
    var s: Sum = .{ .acc = acc, .dx = dx, .k = k, .len = n * C };
    if (pool) |p| p.run(64, &s, Sum.work) else for (0..64) |t| Sum.work(&s, t);
}

/// dw[R][C] += dy[n][R]ᵀ x[n][C].
pub fn dW(pool: ?*Pool, n: usize, dy: []const f32, R: usize, x: []const f32, C: usize, dw: []f32) void {
    std.debug.assert(dy.len >= n * R and x.len >= n * C and dw.len == R * C);
    const Ctx = struct {
        n: usize,
        dy: []const f32,
        R: usize,
        x: []const f32,
        C: usize,
        dw: []f32,
        per: usize,
        fn work(p: *anyopaque, t: usize) void {
            const s: *@This() = @ptrCast(@alignCast(p));
            const r0 = t * s.per;
            const r1 = @min(s.R, r0 + s.per);
            var r = r0;
            while (r < r1) : (r += 4) {
                const k = @min(4, r1 - r);
                for (0..s.n) |i| {
                    const xr = s.x[i * s.C ..][0..s.C];
                    for (0..k) |q| {
                        const g = s.dy[i * s.R + r + q];
                        if (g != 0) axpy(g, xr, s.dw[(r + q) * s.C ..][0..s.C]);
                    }
                }
            }
        }
    };
    const nt = tasks(pool, R, 4);
    const per = std.mem.alignForward(usize, (R + nt - 1) / nt, 4);
    var s: Ctx = .{ .n = n, .dy = dy, .R = R, .x = x, .C = C, .dw = dw, .per = per };
    const k = (R + per - 1) / per;
    if (pool != null and n * R * C >= 1 << 16) pool.?.run(k, &s, Ctx.work) else for (0..k) |t| Ctx.work(&s, t);
}

test "gemm: fwd, bwdX and dW against loops, BF16 and f32 weights, pooled or not" {
    const gpa = std.testing.allocator;
    const pool = try Pool.create(gpa, std.testing.io, 3);
    defer pool.destroy();
    const n = 40;
    const R = 300;
    const C = 50;
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    var w: [R * C]f32 = undefined;
    var wb: [R * C]u16 = undefined;
    const bf = @import("../pack/safetensors.zig");
    for (&w, &wb) |*v, *b| {
        b.* = bf.f32ToBf16(rnd.floatNorm(f32));
        v.* = bf.bf16ToF32(b.*);
    }
    var x: [n * C]f32 = undefined;
    var dy: [n * R]f32 = undefined;
    for (&x) |*v| v.* = rnd.floatNorm(f32);
    for (&dy) |*v| v.* = rnd.floatNorm(f32);
    const mb: Mat = .{ .enc = .bf16, .rows = R, .cols = C, .data = std.mem.sliceAsBytes(&wb) };
    for ([_]usize{ pos_split, 0 }) |ps| for ([_]?*Pool{ null, pool }) |pl| for ([_]Mat{ fm(R, C, &w), mb }) |m| {
        pos_split = ps;
        defer pos_split = 8 << 20;
        var y: [n * R]f32 = undefined;
        try fwd(gpa, pl, m, n, &x, &y);
        var dx: [n * C]f32 = @splat(1);
        try bwdX(gpa, pl, m, n, &dy, &dx);
        for (0..n) |i| for (0..R) |r| {
            var s: f32 = 0;
            for (0..C) |c| s += x[i * C + c] * w[r * C + c];
            try std.testing.expectApproxEqAbs(s, y[i * R + r], 1e-3);
        };
        for (0..n) |i| for (0..C) |c| {
            var s: f32 = 1;
            for (0..R) |r| s += dy[i * R + r] * w[r * C + c];
            try std.testing.expectApproxEqAbs(s, dx[i * C + c], 1e-3);
        };
    };
    try q8Case(gpa, pool);
    var dw: [R * C]f32 = @splat(0);
    dW(pool, n, &dy, R, &x, C, &dw);
    for (0..R) |r| for (0..C) |c| {
        var s: f32 = 0;
        for (0..n) |i| s += dy[i * R + r] * x[i * C + c];
        try std.testing.expectApproxEqAbs(s, dw[r * C + c], 1e-3);
    };
}

/// q8r64 weights (a draft vocabulary's lm_head) against loops over their decoded rows.
fn q8Case(gpa: std.mem.Allocator, pool: *Pool) !void {
    const n = 9;
    const R = 70;
    const C = 128;
    var prng = std.Random.DefaultPrng.init(4);
    const rnd = prng.random();
    const rb = @import("../engine/mat.zig").q8RowBytes(C);
    const raw = try gpa.alloc(u8, R * rb);
    defer gpa.free(raw);
    @memset(raw, 0);
    var row: [C]f32 = undefined;
    for (0..R) |r| {
        for (&row) |*v| v.* = rnd.floatNorm(f32);
        @import("../engine/gpu.zig").quantRowQ8(&row, raw[r * rb ..][0..rb]);
    }
    const m: Mat = .{ .enc = .q8r64, .rows = R, .cols = C, .data = raw };
    var w: [R * C]f32 = undefined;
    for (0..R) |r| m.row(r, w[r * C ..][0..C]);
    var x: [n * C]f32 = undefined;
    var dy: [n * R]f32 = undefined;
    for (&x) |*v| v.* = rnd.floatNorm(f32);
    for (&dy) |*v| v.* = rnd.floatNorm(f32);
    var y: [n * R]f32 = undefined;
    try fwd(gpa, pool, m, n, &x, &y);
    var dx: [n * C]f32 = @splat(0);
    try bwdX(gpa, pool, m, n, &dy, &dx);
    for (0..n) |i| for (0..R) |r| {
        var s: f32 = 0;
        for (0..C) |c| s += x[i * C + c] * w[r * C + c];
        try std.testing.expectApproxEqAbs(s, y[i * R + r], 1e-3);
    };
    for (0..n) |i| for (0..C) |c| {
        var s: f32 = 0;
        for (0..R) |r| s += dy[i * R + r] * w[r * C + c];
        try std.testing.expectApproxEqAbs(s, dx[i * C + c], 1e-3);
    };
    // ZINC_TIME_LM=1: a 512-position window through a 32K x 2048 q8r64 lm_head (mtp-tune)
    if (std.c.getenv("ZINC_TIME_LM") == null) return;
    const big: Mat = .{ .enc = .q8r64, .rows = 32768, .cols = 2048, .data = try gpa.alloc(u8, 32768 * @import("../engine/mat.zig").q8RowBytes(2048)) };
    defer gpa.free(big.data);
    @memset(@constCast(big.data), 1);
    const bx = try gpa.alloc(f32, 512 * 2048);
    defer gpa.free(bx);
    @memset(bx, 0.01);
    const by = try gpa.alloc(f32, 512 * 32768);
    defer gpa.free(by);
    const now = @import("../engine/gpu.zig").Gpu.now;
    const t0 = now();
    try fwd(gpa, pool, big, 512, bx, by);
    const t1 = now();
    try bwdX(gpa, pool, big, 512, by, bx);
    std.debug.print("lm_head 32K x 2048, 512 positions: fwd {d:.2} s, bwdX {d:.2} s\n", .{ @as(f64, @floatFromInt(t1 - t0)) / 1e9, @as(f64, @floatFromInt(now() - t1)) / 1e9 });
}
