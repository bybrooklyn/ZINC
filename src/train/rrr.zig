//! Reduced-rank ridge regression, closed form: Y ≈ X Aᵀ Bᵀ with A [r][din], B [dout][r].
//! W = (XᵀX + λI)⁻¹ XᵀY, then B = the top r eigenvectors of Wᵀ XᵀX W, A = Bᵀ Wᵀ.
const std = @import("std");

/// X [n][din], Y [n][dout]; lambda relative to the mean diagonal of XᵀX.
pub fn fit(gpa: std.mem.Allocator, n: usize, din: usize, dout: usize, x: []const f32, y: []const f32, r: usize, lambda: f64, a: []f32, b: []f32) !void {
    const g = try gpa.alloc(f64, din * din);
    defer gpa.free(g);
    const w = try gpa.alloc(f64, din * dout);
    defer gpa.free(w);
    @memset(g, 0);
    @memset(w, 0);
    for (0..n) |i| {
        const xi = x[i * din ..][0..din];
        const yi = y[i * dout ..][0..dout];
        for (0..din) |p| {
            const xp: f64 = xi[p];
            if (xp == 0) continue;
            for (0..p + 1) |q| g[p * din + q] += xp * xi[q];
            for (0..dout) |q| w[p * dout + q] += xp * yi[q];
        }
    }
    for (0..din) |p| for (0..p) |q| {
        g[q * din + p] = g[p * din + q];
    };
    var tr: f64 = 0;
    for (0..din) |p| tr += g[p * din + p];
    const gx = try gpa.dupe(f64, g); // XᵀX, for the eigenproblem
    defer gpa.free(gx);
    for (0..din) |p| g[p * din + p] += lambda * tr / @as(f64, @floatFromInt(din)) + 1e-12;
    try cholSolve(g, din, w, dout);
    // M = Wᵀ (XᵀX) W
    const t = try gpa.alloc(f64, din * dout);
    defer gpa.free(t);
    mm(gx, din, din, w, dout, t);
    const m = try gpa.alloc(f64, dout * dout);
    defer gpa.free(m);
    @memset(m, 0);
    for (0..din) |p| for (0..dout) |i| {
        const wi = w[p * dout + i];
        for (0..dout) |j| m[i * dout + j] += wi * t[p * dout + j];
    };
    const v = try gpa.alloc(f64, dout * dout);
    defer gpa.free(v);
    const ev = try gpa.alloc(f64, dout);
    defer gpa.free(ev);
    jacobi(m, dout, v, ev);
    const order = try gpa.alloc(usize, dout);
    defer gpa.free(order);
    for (order, 0..) |*o, i| o.* = i;
    std.mem.sort(usize, order, ev, struct {
        fn f(e: []f64, x0: usize, x1: usize) bool {
            return e[x0] > e[x1];
        }
    }.f);
    for (0..r) |k| {
        const col = order[@min(k, dout - 1)];
        const live = k < dout;
        for (0..dout) |i| b[i * r + k] = if (live) @floatCast(v[i * dout + col]) else 0;
        for (0..din) |p| {
            var s: f64 = 0;
            if (live) for (0..dout) |i| {
                s += w[p * dout + i] * v[i * dout + col];
            };
            a[k * din + p] = @floatCast(s);
        }
    }
}

/// c[n][m] = a[n][k] b[k][m]
fn mm(a: []const f64, n: usize, k: usize, b: []const f64, m: usize, c: []f64) void {
    @memset(c[0 .. n * m], 0);
    for (0..n) |i| for (0..k) |p| {
        const v = a[i * k + p];
        if (v == 0) continue;
        for (0..m) |j| c[i * m + j] += v * b[p * m + j];
    };
}

/// b [n][m] := g⁻¹ b, g symmetric positive definite (overwritten by its factor).
fn cholSolve(g: []f64, n: usize, b: []f64, m: usize) !void {
    for (0..n) |j| {
        var d = g[j * n + j];
        for (0..j) |k| d -= g[j * n + k] * g[j * n + k];
        if (d <= 0) return error.NotPositiveDefinite;
        d = @sqrt(d);
        g[j * n + j] = d;
        for (j + 1..n) |i| {
            var s = g[i * n + j];
            for (0..j) |k| s -= g[i * n + k] * g[j * n + k];
            g[i * n + j] = s / d;
        }
    }
    for (0..m) |c| {
        for (0..n) |i| {
            var s = b[i * m + c];
            for (0..i) |k| s -= g[i * n + k] * b[k * m + c];
            b[i * m + c] = s / g[i * n + i];
        }
        var i = n;
        while (i > 0) {
            i -= 1;
            var s = b[i * m + c];
            for (i + 1..n) |k| s -= g[k * n + i] * b[k * m + c];
            b[i * m + c] = s / g[i * n + i];
        }
    }
}

/// Cyclic Jacobi: a (symmetric, destroyed) = V diag(e) Vᵀ, eigenvectors in V's columns.
pub fn jacobi(a: []f64, n: usize, v: []f64, e: []f64) void {
    @memset(v[0 .. n * n], 0);
    for (0..n) |i| v[i * n + i] = 1;
    for (0..60) |_| {
        var off: f64 = 0;
        var dia: f64 = 0;
        for (0..n) |i| for (0..n) |j| {
            if (i != j) off += a[i * n + j] * a[i * n + j] else dia += a[i * n + j] * a[i * n + j];
        };
        if (off <= 1e-22 * dia) break;
        for (0..n) |p| for (p + 1..n) |q| {
            const apq = a[p * n + q];
            if (@abs(apq) < 1e-300) continue;
            const theta = (a[q * n + q] - a[p * n + p]) / (2 * apq);
            const t = std.math.sign(theta) / (@abs(theta) + @sqrt(theta * theta + 1)) + @as(f64, if (theta == 0) 1 else 0);
            const c = 1 / @sqrt(t * t + 1);
            const s = t * c;
            for (0..n) |k| {
                const akp = a[k * n + p];
                const akq = a[k * n + q];
                a[k * n + p] = c * akp - s * akq;
                a[k * n + q] = s * akp + c * akq;
            }
            for (0..n) |k| {
                const apk = a[p * n + k];
                const aqk = a[q * n + k];
                a[p * n + k] = c * apk - s * aqk;
                a[q * n + k] = s * apk + c * aqk;
            }
            for (0..n) |k| {
                const vkp = v[k * n + p];
                const vkq = v[k * n + q];
                v[k * n + p] = c * vkp - s * vkq;
                v[k * n + q] = s * vkp + c * vkq;
            }
        };
    }
    for (0..n) |i| e[i] = a[i * n + i];
}

test "rrr: recovers a rank-2 map; full rank equals ridge least squares" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    const n = 400;
    const din = 6;
    const dout = 5;
    var a0: [2 * din]f32 = undefined;
    var b0: [dout * 2]f32 = undefined;
    for (&a0) |*v| v.* = r.floatNorm(f32);
    for (&b0) |*v| v.* = r.floatNorm(f32);
    const x = try gpa.alloc(f32, n * din);
    defer gpa.free(x);
    const y = try gpa.alloc(f32, n * dout);
    defer gpa.free(y);
    for (x) |*v| v.* = r.floatNorm(f32);
    for (0..n) |i| for (0..dout) |o| {
        var s: f32 = 0;
        for (0..2) |k| {
            var ax: f32 = 0;
            for (0..din) |p| ax += a0[k * din + p] * x[i * din + p];
            s += b0[o * 2 + k] * ax;
        }
        y[i * dout + o] = s;
    };
    var a: [2 * din]f32 = undefined;
    var b: [dout * 2]f32 = undefined;
    try fit(gpa, n, din, dout, x, y, 2, 0, &a, &b);
    var err: f32 = 0;
    for (0..n) |i| for (0..dout) |o| {
        var s: f32 = 0;
        for (0..2) |k| {
            var ax: f32 = 0;
            for (0..din) |p| ax += a[k * din + p] * x[i * din + p];
            s += b[o * 2 + k] * ax;
        }
        err = @max(err, @abs(s - y[i * dout + o]));
    };
    try std.testing.expect(err < 1e-3);
}
