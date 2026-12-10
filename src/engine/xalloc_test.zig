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
    // error halves with each bit (tcq3: bp3's error x 0.75, the trellis edge); layer 1
    // is 4x as sensitive in KL (via its larger errors)
    for (rows, 0..) |*r, li| {
        const m: f64 = if (li == 1) 4 else 1;
        r.* = .{};
        for (Kind.measured, 0..) |k, f| {
            var e = m * std.math.pow(f64, 0.5, @floatFromInt(k.bits()));
            if (k == .tcq3) e = m * std.math.pow(f64, 0.5, 3) * 0.75;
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
    // every layer at its cheapest (bp2/bp3; tcq3 ties bp3 in cost but the down_above
    // rule keeps gate_up at 3 bits only with down q4+: layer 1 already promoted) plus
    // the budget's 3 units: only layer 1 can rise
    const budget = xa.fixedBytes(l) + (3 * 7 + 3) * u;
    const plan = try xa.allocate(a, &p, l, budget, .{});
    // the trellis (same bytes as bp3) wins the promoted layer's gate_up
    try testing.expectEqual(Kind.tcq3, plan.gu[1]);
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

test "per-expert allocation spends on the hot expert; the plan file round-trips" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var t = try toyTable(a);
    // expert 0 takes ~90% of every layer's routes; layer 1's errors are 4x (as toyTable)
    const pe = try a.alloc(xerr.PerExpert, 3 * 4);
    for (pe, 0..) |*v, i| {
        v.* = .{};
        const e = i % 4;
        const li = i / 4;
        const m: f64 = if (li == 1) 4 else 1;
        v.count = if (e == 0) 900 else 33;
        for (Kind.measured, 0..) |k, f| {
            var err = m * std.math.pow(f64, 0.5, @floatFromInt(k.bits()));
            if (k == .tcq3) err *= 0.75;
            v.gate_up[f] = err;
            v.down[f] = err;
        }
    }
    t.per_expert = pe;
    const p = try xa.predictor(a, &t, null, null);
    const l: xl.Layout = .{ .layers = 3, .experts = 4, .hidden = 128, .inter = 128 };
    // every expert at its cheapest (bp2/bp3, 7 units of E*I*H/8 a layer) plus room for
    // exactly one promotion to tcq3/q4 (+3 units of one expert's share): the winner
    // must be layer 1's hot expert 0 (4x errors x 90% of routes)
    // every expert at its cheapest (bp2/bp3) plus exactly one promotion to tcq3/q4,
    // priced in exact tile bytes, so the file lands on the budget to the byte
    const cheap_tiles = 11 * xa.expertBytes(l, .bp2, .bp3) + xa.expertBytes(l, .tcq3, .q4);
    const budget = xa.fixedBytesE(l, true) + cheap_tiles;
    const plan = try xa.allocate(a, &p, l, budget, .{ .per_expert = true });
    try testing.expect(plan.perExpert());
    try testing.expectEqual(Kind.tcq3, plan.guKindE(1, 0, 4));
    try testing.expectEqual(Kind.q4, plan.dnKindE(1, 0, 4));
    for (0..3) |li| {
        for (0..4) |e| {
            if (li == 1 and e == 0) continue;
            try testing.expectEqual(Kind.bp2, plan.guKindE(li, e, 4));
            try testing.expectEqual(Kind.bp3, plan.dnKindE(li, e, 4));
        }
    }
    var lay = l;
    lay.plan = plan;
    try testing.expectEqual(budget, lay.fileBytes());
    // the allocation beats uniform cheap and comes within a byte of uniform tcq3/q4's price
    const uni: xl.Plan = .uniform(.bp2, .bp3);
    try testing.expect(p.totalE(&plan, 3, 4) < p.totalE(&uni, 3, 4));
    // plan file: per-expert JSON round-trips through parsePlan
    const gu = try a.alloc([]const Kind, 3);
    const dn = try a.alloc([]const Kind, 3);
    for (0..3) |li| {
        gu[li] = plan.gu_e[li * 4 ..][0..4];
        dn[li] = plan.dn_e[li * 4 ..][0..4];
    }
    const pf: xa.PlanFile = .{ .gate_up = plan.gu[0..3], .down = plan.dn[0..3], .gate_up_e = gu, .down_e = dn, .experts = 4, .bytes = lay.fileBytes() };
    var w: std.Io.Writer.Allocating = .init(a);
    try std.json.Stringify.value(pf, .{}, &w.writer);
    const back = try xa.parsePlan(a, w.written(), 3);
    try testing.expect(back.perExpert());
    try testing.expectEqual(plan.guKindE(1, 0, 4), back.guKindE(1, 0, 4));
    try testing.expectEqual(plan.dnKindE(1, 0, 4), back.dnKindE(1, 0, 4));
    var t2 = try toyTable(a);
    t2.per_expert = null;
    const p2 = try xa.predictor(a, &t2, null, null);
    try testing.expectError(error.NoPerExpertData, xa.allocate(a, &p2, l, budget, .{ .per_expert = true }));
}
