//! Modelled decode speed when only part of the experts is in RAM (xtier.zig): the rest are
//! read from the SSD when routed. A model, not a measurement: the hit-rate curve is fitted
//! to docs/09 (the busiest 25% of experts take 81% of a document's choices: share(f) =
//! f^0.152), misses are read serially at `read_gb_s` (bench-lowram experts measures it).
const std = @import("std");

pub const skew = 0.152; // ln 0.81 / ln 0.25 (docs/09, a document's choices)
/// The other anchor: 8 cache slots a layer (3%) serve ~20% of uses (placement.zig, zn bench
/// xcache): ln 0.2 / ln 0.03. The truth for a RAM tier lies between.
pub const skew_flat = 0.459;

/// Share of routed uses the hottest fraction `f` of experts serves.
pub fn hitRate(f: f64) f64 {
    return hitRateK(f, skew);
}

pub fn hitRateK(f: f64, k: f64) f64 {
    if (f <= 0) return 0;
    return @min(1, std.math.pow(f64, f, k));
}

pub const In = struct {
    resident: f64, // fraction of the experts' bytes in RAM
    skew: f64 = skew,
    base_tok_s: f64 = 42.5, // all in RAM (docs/27, real model, plain decode, prose)
    read_gb_s: f64 = 2.0, // 1.6 MB random reads on the SSD (synthetic, this box under load)
    expert_bytes: f64 = 1_622_016,
    routed: f64 = 8 * 40, // CPU expert uses a token (8 a layer; fewer with VRAM-resident layers)
};

/// Tokens a second: the all-in-RAM step plus the misses' reads.
pub fn tokS(in: In) f64 {
    const miss = in.routed * (1 - hitRateK(in.resident, in.skew));
    const read_s = miss * in.expert_bytes / (in.read_gb_s * 1e9);
    return 1 / (1 / in.base_tok_s + read_s);
}

test "all resident is the base speed; none is read-bound; more RAM is faster" {
    const t = std.testing;
    try t.expectApproxEqAbs(@as(f64, 42.5), tokS(.{ .resident = 1 }), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0.81), hitRate(0.25), 1e-3);
    const none = tokS(.{ .resident = 0 });
    try t.expect(none < 5);
    var last: f64 = 0;
    for (1..11) |i| {
        const s = tokS(.{ .resident = @as(f64, @floatFromInt(i)) / 10 });
        try t.expect(s > last and s > none);
        last = s;
    }
}
