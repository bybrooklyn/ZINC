const std = @import("std");
const testing = std.testing;
const xa = @import("xalloc.zig");
const xerr = @import("xerr.zig");
const xl = @import("xlayout.zig");
const Kind = @import("xmat.zig").Kind;

test "the knapsack finds the brute-force optimum on random toy tables" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(91);
    const rnd = prng.random();
    const L = 5;
    const K = 4;
    for (0..200) |_| {
        var cost: [K]usize = undefined;
        for (&cost) |*c| c.* = rnd.intRangeAtMost(usize, 1, 6);
        var val: [L * K]f64 = undefined;
        for (&val) |*v| v.* = rnd.float(f64);
        const cap = rnd.intRangeAtMost(usize, 0, 30);
        // brute force over K^L
        var best = std.math.inf(f64);
        var n: usize = 1;
        for (0..L) |_| n *= K;
        for (0..n) |code| {
            var x = code;
            var c: usize = 0;
            var v: f64 = 0;
            for (0..L) |li| {
                c += cost[x % K];
                v += val[li * K + x % K];
                x /= K;
            }
            if (c <= cap and v < best) best = v;
        }
        const got = xa.knapsack(a, L, &cost, &val, cap) catch |e| {
            try testing.expect(e == error.NoFit and best == std.math.inf(f64));
            continue;
        };
        defer a.free(got);
        var c: usize = 0;
        var v: f64 = 0;
        for (got, 0..) |k, li| {
            c += cost[k];
            v += val[li * K + k];
        }
        try testing.expect(c <= cap);
        try testing.expectApproxEqAbs(best, v, 1e-12);
    }
}

fn toyTable(a: std.mem.Allocator) !xerr.Table {
    const rows = try a.alloc(xerr.Row, 3);
    // error halves with each bit; layer 1 is 4x as sensitive in KL (via its larger errors)
    for (rows, 0..) |*r, li| {
        const m: f64 = if (li == 1) 4 else 1;
        r.* = .{};
        for (Kind.all, 0..) |k, f| {
            const e = m * std.math.pow(f64, 0.5, @floatFromInt(k.bits()));
            r.gate_up[f] = e;
            r.down[f] = e;
            r.gate_up_rtn[f] = 1.5 * e;
            r.down_rtn[f] = 1.5 * e;
        }
    }
    return .{ .layers = 3, .experts = 4, .hidden = 128, .inter = 128, .rotated = false, .samples = 4, .rows = rows };
}

test "allocation spends the budget on the layer with the most to lose" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const t = try toyTable(a);
    const p = try xa.predictor(a, &t, null, null);
    const l: xl.Layout = .{ .layers = 3, .experts = 4, .hidden = 128, .inter = 128 };
    const u = xa.unitBytes(l);
    // every layer at bp2/bp3 (7 units) plus 3 units: only one layer can rise to bp3/q4 (10)
    const budget = xa.fixedBytes(l) + (3 * 7 + 3) * u;
    const plan = try xa.allocate(a, &p, l, budget, .{});
    try testing.expectEqual(Kind.bp3, plan.gu[1]);
    try testing.expectEqual(Kind.q4, plan.dn[1]);
    for ([_]usize{ 0, 2 }) |li| {
        try testing.expectEqual(Kind.bp2, plan.gu[li]);
        try testing.expectEqual(Kind.bp3, plan.dn[li]);
    }
    var lay = l;
    lay.plan = plan;
    try testing.expect(lay.fileBytes() <= budget);
    // with down not above gate_up allowed and room for everything: the most bits everywhere
    const all = try xa.allocate(a, &p, l, 1 << 30, .{ .gate_up = &.{ .bp2, .q8 }, .down = &.{ .bp2, .q8 }, .down_above = false });
    for (0..3) |li| try testing.expectEqual(Kind.q8, all.dn[li]);
    try testing.expectError(error.NoFit, xa.allocate(a, &p, l, xa.fixedBytes(l) + 3 * u, .{}));
}

test "measured sensitivities scale each layer's errors and reproduce the base KL" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const t = try toyTable(a);
    const base = [_]Kind{ .bp3, .bp3, .bp3 };
    const based = [_]Kind{ .q4, .q4, .q4 };
    // layer 0 gate_up: requantizing to bp2 by rounding costs 0.03 KL
    const e = [_]xa.Sens.Entry{.{ .layer = 0, .down = false, .to = .bp2, .kl = 0.08 }};
    const s: xa.Sens = .{ .base_kl = 0.05, .base_gate_up = &base, .base_down = &based, .entries = &e };
    const p = try xa.predictor(a, &t, &s, null);
    const r = t.rows[0];
    const want = 0.03 / (r.gate_up_rtn[xerr.index(.bp2)] - r.gate_up[xerr.index(.bp3)]);
    try testing.expectApproxEqRel(want, p.s_gu[0], 1e-12);
    try testing.expectApproxEqRel(want, p.s_dn[2], 1e-12); // unmeasured: the median
    var plan: xl.Plan = .{};
    try testing.expectApproxEqAbs(0.05, p.total(&plan), 1e-12);
    // the plan file and the "GU,DN" shorthand
    const u = try xa.parsePlan(a, "bp2,q8", 3);
    try testing.expectEqual(Kind.q8, u.dn[2]);
    const f = try xa.parsePlan(a, "{\"gate_up\":[\"bp2\",\"bp3\",\"q4\"],\"down\":[\"q4\",\"q8\",\"q8\"]}", 3);
    try testing.expectEqual(Kind.q4, f.gu[2]);
    try testing.expectError(error.BadPlan, xa.parsePlan(a, "{\"gate_up\":[\"bp2\"],\"down\":[\"q4\"]}", 3));
}
