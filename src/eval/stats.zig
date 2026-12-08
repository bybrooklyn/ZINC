//! Confidence intervals and the paired test `zn eval --compare` uses.
const std = @import("std");

/// The 95% Wilson score interval of `pass` out of `n`.
pub fn wilson(pass: usize, n: usize) [2]f64 {
    if (n == 0) return .{ 0, 0 };
    const z = 1.959964;
    const nf: f64 = @floatFromInt(n);
    const p = @as(f64, @floatFromInt(pass)) / nf;
    const d = 1 + z * z / nf;
    const c = (p + z * z / (2 * nf)) / d;
    const h = z * @sqrt(p * (1 - p) / nf + z * z / (4 * nf * nf)) / d;
    return .{ @max(0, c - h), @min(1, c + h) };
}

/// One-sided exact sign test: the chance of losing at least `lost` of the `lost + won`
/// flipped items if each flip went either way with probability 1/2.
pub fn lossP(lost: usize, won: usize) f64 {
    const n = lost + won;
    if (n == 0) return 1;
    const k = won;
    // sum C(n, i) / 2^n for i <= k, in logs (n can be a few hundred)
    var s: f64 = 0;
    var i: usize = 0;
    while (i <= k) : (i += 1) s += @exp(lnChoose(n, i) - @as(f64, @floatFromInt(n)) * std.math.ln2);
    return @min(1, s);
}

fn lnChoose(n: usize, k: usize) f64 {
    var r: f64 = 0;
    var i: usize = 0;
    while (i < k) : (i += 1) r += @log(@as(f64, @floatFromInt(n - i))) - @log(@as(f64, @floatFromInt(i + 1)));
    return r;
}

test "wilson interval" {
    const w = wilson(45, 50);
    try std.testing.expectApproxEqAbs(@as(f64, 0.7864), w[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 0.9565), w[1], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 0), wilson(0, 10)[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1), wilson(10, 10)[1], 1e-12);
    try std.testing.expectEqual(@as(f64, 0), wilson(0, 0)[1]);
}

test "sign test" {
    try std.testing.expectEqual(@as(f64, 1), lossP(0, 0));
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 / 32.0), lossP(5, 0), 1e-12); // the smallest flagged
    try std.testing.expectApproxEqAbs(@as(f64, 9.0 / 256.0), lossP(7, 1), 1e-12); // (1 + 8) / 2^8
    try std.testing.expectApproxEqAbs(@as(f64, 0.65625), lossP(3, 3), 1e-12); // 42 / 64
    try std.testing.expect(lossP(0, 5) > 0.99);
}
