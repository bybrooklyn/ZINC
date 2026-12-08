//! Dense f32 kernels for GPTQ: a register-blocked GEMM and a blocked Cholesky.
//! Row-major, explicit leading dimensions, single-threaded (callers run one per pool task).
const std = @import("std");

const V = @Vector(16, f32);
const kc = 256; // k per pass: the packed B panel stays in L2
const nc = 512; // columns per packed panel

/// Packed B: [nc/32][kc][32], contiguous for the micro kernel (one per thread).
threadlocal var pack: [kc * nc]f32 align(64) = undefined;

/// C[m x n] += alpha * A[m x k] B[k x n].
pub fn gemm(m: usize, n: usize, k: usize, alpha: f32, a: [*]const f32, lda: usize, b: [*]const f32, ldb: usize, c: [*]f32, ldc: usize) void {
    var p0: usize = 0;
    while (p0 < k) : (p0 += kc) {
        const kk = @min(kc, k - p0);
        var j0: usize = 0;
        while (j0 < n) : (j0 += nc) {
            const nn = @min(nc, n - j0);
            const nv = nn / 32 * 32; // packed part; the rest reads B in place
            const bp = b + p0 * ldb + j0;
            var j: usize = 0;
            while (j < nv) : (j += 32) {
                const dst = pack[j * kc ..];
                for (0..kk) |p| dst[p * 32 ..][0..32].* = bp[p * ldb + j ..][0..32].*;
            }
            var i: usize = 0;
            while (i + 6 <= m) : (i += 6) rows(6, nn, nv, kk, alpha, a + i * lda + p0, lda, bp, ldb, c + i * ldc + j0, ldc);
            while (i < m) : (i += 1) rows(1, nn, nv, kk, alpha, a + i * lda + p0, lda, bp, ldb, c + i * ldc + j0, ldc);
        }
    }
}

fn rows(comptime MR: usize, n: usize, nv: usize, k: usize, alpha: f32, a: [*]const f32, lda: usize, b: [*]const f32, ldb: usize, c: [*]f32, ldc: usize) void {
    var j: usize = 0;
    while (j < nv) : (j += 32) micro(MR, 2, k, alpha, a, lda, @as([*]const f32, &pack) + j * kc, 32, c + j, ldc);
    while (j + 16 <= n) : (j += 16) micro(MR, 1, k, alpha, a, lda, b + j, ldb, c + j, ldc);
    while (j < n) : (j += 1) {
        for (0..MR) |r| {
            var s: f32 = 0;
            for (0..k) |p| s += a[r * lda + p] * b[p * ldb + j];
            c[r * ldc + j] += alpha * s;
        }
    }
}

inline fn micro(comptime MR: usize, comptime NV: usize, k: usize, alpha: f32, a: [*]const f32, lda: usize, b: [*]const f32, ldb: usize, c: [*]f32, ldc: usize) void {
    var acc: [MR][NV]V = @splat(@splat(@splat(0)));
    for (0..k) |p| {
        var bv: [NV]V = undefined;
        inline for (0..NV) |v| bv[v] = b[p * ldb + 16 * v ..][0..16].*;
        inline for (0..MR) |r| {
            const av: V = @splat(a[r * lda + p]);
            inline for (0..NV) |v| acc[r][v] += av * bv[v];
        }
    }
    const al: V = @splat(alpha);
    inline for (0..MR) |r| inline for (0..NV) |v| {
        const dst = c[r * ldc + 16 * v ..][0..16];
        dst.* = @as(V, dst.*) + al * acc[r][v];
    };
}

/// C[i][j] += alpha * A[i,:] B[:,j] for j <= i only (by 128-column tiles; the upper part of
/// diagonal tiles gets written too). A is n x k, B is k x n.
pub fn gemmLower(n: usize, k: usize, alpha: f32, a: [*]const f32, lda: usize, b: [*]const f32, ldb: usize, c: [*]f32, ldc: usize) void {
    var j: usize = 0;
    while (j < n) : (j += 128) {
        const w = @min(128, n - j);
        gemm(n - j, w, k, alpha, a + j * lda, lda, b + j, ldb, c + j * ldc + j, ldc);
    }
}

pub fn dot(x: []const f32, y: []const f32) f32 {
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + 16 <= x.len) : (i += 16) acc += @as(V, x[i..][0..16].*) * @as(V, y[i..][0..16].*);
    var s = @reduce(.Add, acc);
    while (i < x.len) : (i += 1) s += x[i] * y[i];
    return s;
}

/// y += alpha x
pub fn axpy(alpha: f32, x: []const f32, y: []f32) void {
    const av: V = @splat(alpha);
    var i: usize = 0;
    while (i + 16 <= x.len) : (i += 16) y[i..][0..16].* = @as(V, y[i..][0..16].*) + av * @as(V, x[i..][0..16].*);
    while (i < x.len) : (i += 1) y[i] += alpha * x[i];
}

const nb = 128;

/// In place: the lower triangle of a (n x n, lower part read) becomes L with a = L L^T.
/// `scratch` holds nb * n floats. error.NotPositiveDefinite on a non-positive pivot.
pub fn cholesky(a: []f32, n: usize, scratch: []f32) !void {
    var k0: usize = 0;
    while (k0 < n) : (k0 += nb) {
        const w = @min(nb, n - k0);
        for (k0..k0 + w) |i| {
            const ri = a[i * n ..];
            for (k0..i + 1) |j| {
                const s = ri[j] - dot(ri[k0..j], a[j * n + k0 .. j * n + j]);
                if (i == j) {
                    if (!(s > 0)) return error.NotPositiveDefinite;
                    ri[j] = @sqrt(s);
                } else ri[j] = s / a[j * n + j];
            }
        }
        const rest = n - k0 - w;
        if (rest == 0) break;
        // panel L21 = A21 L11^-T, solved transposed in scratch [w][rest] (axpys over rows)
        const t = scratch[0 .. w * rest];
        transpose(a.ptr + (k0 + w) * n + k0, n, rest, w, t.ptr, rest);
        for (0..w) |j| {
            const cj = t[j * rest ..][0..rest];
            const lj = a[(k0 + j) * n + k0 ..];
            for (0..j) |p| axpy(-lj[p], t[p * rest ..][0..rest], cj);
            const inv = 1 / lj[j];
            for (cj) |*v| v.* *= inv;
        }
        transpose(t.ptr, rest, w, rest, a.ptr + (k0 + w) * n + k0, n);
        // trailing update: A22 -= L21 L21^T
        gemmLower(rest, w, -1, a.ptr + (k0 + w) * n + k0, n, t.ptr, rest, a.ptr + (k0 + w) * n + k0 + w, n);
    }
}

/// Copy the lower triangle of a (n x n) to the upper, in 16 x 16 tiles.
pub fn symmetrize(a: []f32, n: usize) void {
    var r0: usize = 0;
    while (r0 < n) : (r0 += 16) {
        var j0: usize = 0;
        while (j0 <= r0) : (j0 += 16) {
            for (r0..@min(n, r0 + 16)) |i| for (j0..@min(i, j0 + 16)) |j| {
                a[j * n + i] = a[i * n + j];
            };
        }
    }
}

/// dst[c][r] = src[r][c] for an r x c block, in 16 x 16 tiles.
pub fn transpose(src: [*]const f32, lds: usize, r: usize, c: usize, dst: [*]f32, ldd: usize) void {
    var r0: usize = 0;
    while (r0 < r) : (r0 += 16) {
        var j0: usize = 0;
        while (j0 < c) : (j0 += 16) {
            for (r0..@min(r, r0 + 16)) |i| for (j0..@min(c, j0 + 16)) |j| {
                dst[j * ldd + i] = src[i * lds + j];
            };
        }
    }
}

test "gemm matches a plain triple loop, tails included" {
    var prng = std.Random.DefaultPrng.init(1);
    const rnd = prng.random();
    const gpa = std.testing.allocator;
    // (n past 512: a second packed panel; 1100 = 2 x 512 + 76, a 16-wide and a scalar tail)
    for ([_][3]usize{ .{ 7, 37, 5 }, .{ 13, 64, 300 }, .{ 1, 16, 1 }, .{ 8, 1100, 260 } }) |s| {
        const m, const n, const k = s;
        const a = try gpa.alloc(f32, m * k);
        defer gpa.free(a);
        const b = try gpa.alloc(f32, k * n);
        defer gpa.free(b);
        const c = try gpa.alloc(f32, m * n);
        defer gpa.free(c);
        for (a) |*v| v.* = rnd.floatNorm(f32);
        for (b) |*v| v.* = rnd.floatNorm(f32);
        @memset(c, 1);
        gemm(m, n, k, -0.5, a.ptr, k, b.ptr, n, c.ptr, n);
        for (0..m) |i| for (0..n) |j| {
            var r: f64 = 0;
            for (0..k) |p| r += a[i * k + p] * b[p * n + j];
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(1 - 0.5 * r)), c[i * n + j], 1e-3);
        };
    }
}

test "cholesky reproduces a random SPD matrix" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(2);
    const rnd = prng.random();
    const n = 300;
    const x = try gpa.alloc(f32, n * n);
    defer gpa.free(x);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    const a = try gpa.alloc(f32, n * n);
    defer gpa.free(a);
    const orig = try gpa.alloc(f32, n * n);
    defer gpa.free(orig);
    for (0..n) |i| for (0..n) |j| {
        orig[i * n + j] = dot(x[i * n ..][0..n], x[j * n ..][0..n]) + @as(f32, if (i == j) 1 else 0);
    };
    @memcpy(a, orig);
    const s = try gpa.alloc(f32, nb * n);
    defer gpa.free(s);
    try cholesky(a, n, s);
    for (0..n) |i| for (0..i + 1) |j| {
        const r = dot(a[i * n ..][0 .. j + 1], a[j * n ..][0 .. j + 1]);
        try std.testing.expectApproxEqAbs(orig[i * n + j], r, 0.05);
    };
    a[0] = -1;
    @memcpy(a[1..n], orig[1..n]);
    try std.testing.expectError(error.NotPositiveDefinite, cholesky(a, n, s));
}
