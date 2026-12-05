const std = @import("std");

pub const Route = struct {
    ids: [8]u8 = @splat(0),
    weights: [8]f32 = @splat(0),
    k: usize = 0,
};

/// Exact FP32 router: logits = W_router[E x H] @ x[H], softmax, deterministic top-k (tie-break by lower id).
pub fn routeExact(
    w_router: []const f32,
    x: []const f32,
    num_experts: usize,
    top_k: usize,
) Route {
    std.debug.assert(num_experts <= 256 and top_k <= 8 and top_k <= num_experts);
    const hidden = x.len;

    var logits: [256]f32 = undefined;
    var max_l: f32 = -std.math.inf(f32);
    for (0..num_experts) |e| {
        const row = w_router[e * hidden .. (e + 1) * hidden];
        var acc: f32 = 0;
        for (0..hidden) |i| acc += row[i] * x[i];
        logits[e] = acc;
        if (acc > max_l) max_l = acc;
    }

    var probs: [256]f32 = undefined;
    var sum_exp: f32 = 0;
    for (0..num_experts) |e| {
        const p = @exp(logits[e] - max_l);
        probs[e] = p;
        sum_exp += p;
    }
    const inv_sum = 1.0 / sum_exp;
    for (0..num_experts) |e| probs[e] *= inv_sum;

    var out = Route{ .k = top_k };
    var used: [256]bool = @splat(false);
    var top_sum: f32 = 0;

    for (0..top_k) |slot| {
        var best_e: usize = 0;
        var best_p: f32 = -1.0;
        for (0..num_experts) |e| {
            if (used[e]) continue;
            if (probs[e] > best_p) {
                best_p = probs[e];
                best_e = e;
            }
        }
        used[best_e] = true;
        out.ids[slot] = @intCast(best_e);
        out.weights[slot] = best_p;
        top_sum += best_p;
    }

    if (top_sum > 0) {
        const inv = 1.0 / top_sum;
        for (0..top_k) |slot| out.weights[slot] *= inv;
    }
    return out;
}

test "M3: exact router top-k determinism and normalization" {
    const E = 16;
    const H = 8;
    var w: [E * H]f32 = @splat(0);
    const x = [_]f32{ 1, 0, 0, 0, 0, 0, 0, 0 };
    // Experts 3, 7, 11, 15 get highest logits; 7 and 11 tie -> 7 must win before 11.
    w[3 * H] = 5.0;
    w[7 * H] = 4.0;
    w[11 * H] = 4.0;
    w[15 * H] = 3.0;

    const r = routeExact(&w, &x, E, 4);
    try std.testing.expectEqual(@as(u8, 3), r.ids[0]);
    try std.testing.expectEqual(@as(u8, 7), r.ids[1]);
    try std.testing.expectEqual(@as(u8, 11), r.ids[2]);
    try std.testing.expectEqual(@as(u8, 15), r.ids[3]);

    var sum: f32 = 0;
    for (0..4) |i| sum += r.weights[i];
    try std.testing.expect(@abs(sum - 1.0) < 1e-6);
}
