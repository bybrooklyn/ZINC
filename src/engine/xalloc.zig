//! Bits per layer for the routed experts. Predicted KL is a sum over layers and projections
//! of s * e(format): e is the held-out GPTQ output error (xerr table), s the KL per unit of
//! error, measured by perturbing one layer at a time (zn kld --xsens) or, proxy-only, one
//! constant. A knapsack over layers then picks the formats under a byte budget.
const std = @import("std");
const Kind = @import("xmat.zig").Kind;
const xl = @import("xlayout.zig");
const xerr = @import("xerr.zig");

/// zn kld --xsens: KL with the attached file (formats `base_*`), and with one layer's
/// projection requantized to `to` by plain rounding.
pub const Sens = struct {
    base_kl: f64,
    base_gate_up: []const Kind,
    base_down: []const Kind,
    rotated: bool = false,
    /// What was measured: a hash of the reference's tokens and of the experts file.
    ref_hash: u64 = 0,
    experts_hash: u64 = 0,
    entries: []const Entry = &.{},

    pub const Entry = struct { layer: usize, down: bool, to: Kind, kl: f64 };
};

/// A plan as JSON (also what zn alloc writes).
pub const PlanFile = struct {
    gate_up: []const Kind,
    down: []const Kind,
    bytes: usize = 0,
    predicted_kl: ?f64 = null,
};

pub fn planOf(p: *const PlanFile, layers: usize) !xl.Plan {
    if (p.gate_up.len != layers or p.down.len != layers or layers > xl.max_layers) return error.BadPlan;
    var plan: xl.Plan = .{};
    @memcpy(plan.gu[0..layers], p.gate_up);
    @memcpy(plan.dn[0..layers], p.down);
    return plan;
}

/// A plan file's contents, or "GU,DN" (two formats) for the same in every layer.
pub fn parsePlan(a: std.mem.Allocator, text: []const u8, layers: usize) !xl.Plan {
    if (std.mem.indexOfScalar(u8, text, ',')) |c| if (std.mem.indexOfScalar(u8, text, '{') == null) {
        const g = Kind.parse(std.mem.trim(u8, text[0..c], " \n")) orelse return error.BadPlan;
        const d = Kind.parse(std.mem.trim(u8, text[c + 1 ..], " \n")) orelse return error.BadPlan;
        return .uniform(g, d);
    };
    const p = try std.json.parseFromSliceLeaky(PlanFile, a, text, .{ .ignore_unknown_fields = true });
    return planOf(&p, layers);
}

/// KL(plan) = offset + sum over layers of s_gu e_gu(gu) + s_dn e_dn(dn).
pub const Pred = struct {
    t: *const xerr.Table,
    s_gu: []f64,
    s_dn: []f64,
    offset: f64,
    calibrated: bool, // in KL; otherwise in units of relative error

    pub fn layer(p: *const Pred, li: usize, g: Kind, d: Kind) f64 {
        return p.s_gu[li] * p.t.rows[li].gate_up[xerr.index(g)] + p.s_dn[li] * p.t.rows[li].down[xerr.index(d)];
    }
    pub fn total(p: *const Pred, plan: *const xl.Plan) f64 {
        var s = p.offset;
        for (0..p.t.layers) |li| s += p.layer(li, plan.gu[li], plan.dn[li]);
        return s;
    }
};

/// With `sens`: s = (KL - base KL) / (e_rtn(to) - e_gptq(base)) per measured layer and
/// projection (the median of the others where unmeasured or not positive). Without: one s,
/// base_kl / (errors of the default plan) if base_kl is given, else 1.
pub fn predictor(a: std.mem.Allocator, t: *const xerr.Table, sens: ?*const Sens, base_kl: ?f64) !Pred {
    const L = t.layers;
    var p: Pred = .{ .t = t, .s_gu = try a.alloc(f64, L), .s_dn = try a.alloc(f64, L), .offset = 0, .calibrated = sens != null or base_kl != null };
    const sn = sens orelse {
        var s: f64 = 1;
        if (base_kl) |k| {
            var e: f64 = 0;
            for (t.rows) |r| e += r.gate_up[xerr.index(.bp3)] + r.down[xerr.index(.q4)];
            s = if (e > 0) k / e else 1;
        }
        @memset(p.s_gu, s);
        @memset(p.s_dn, s);
        return p;
    };
    if (sn.base_gate_up.len != L or sn.base_down.len != L or sn.rotated != t.rotated) return error.BadSens;
    @memset(p.s_gu, -1);
    @memset(p.s_dn, -1);
    for (sn.entries) |en| {
        if (en.layer >= L) return error.BadSens;
        const r = &t.rows[en.layer];
        const base = if (en.down) r.down[xerr.index(sn.base_down[en.layer])] else r.gate_up[xerr.index(sn.base_gate_up[en.layer])];
        const pert = if (en.down) r.down_rtn[xerr.index(en.to)] else r.gate_up_rtn[xerr.index(en.to)];
        const dk = en.kl - sn.base_kl;
        if (pert > base and dk > 0) (if (en.down) p.s_dn else p.s_gu)[en.layer] = dk / (pert - base);
    }
    const mg = try median(a, p.s_gu);
    const md = try median(a, p.s_dn);
    fill(p.s_gu, mg orelse md orelse 1);
    fill(p.s_dn, md orelse mg orelse 1);
    var plan: xl.Plan = .{};
    @memcpy(plan.gu[0..L], sn.base_gate_up);
    @memcpy(plan.dn[0..L], sn.base_down);
    p.offset = sn.base_kl - p.total(&plan);
    return p;
}

/// The median of the known (non-negative) entries.
fn median(a: std.mem.Allocator, s: []const f64) !?f64 {
    var known: std.ArrayList(f64) = .empty;
    defer known.deinit(a);
    for (s) |v| if (v >= 0) try known.append(a, v);
    std.mem.sort(f64, known.items, {}, std.sort.asc(f64));
    return if (known.items.len > 0) known.items[known.items.len / 2] else null;
}

fn fill(s: []f64, m: f64) void {
    for (s) |*v| if (v.* < 0) {
        v.* = m;
    };
}

pub const Options = struct {
    gate_up: []const Kind = &.{ .bp2, .bp3, .q4 },
    down: []const Kind = &.{ .bp3, .q4, .q8 },
    /// Down gets more bits than gate_up in every layer (as GSQ-RCO's allocation found).
    down_above: bool = true,
};

/// Bytes of the experts file for `plan`, in units of E*I*H/8 (gate_up costs 2 bits a unit,
/// down bits) plus what every plan pays (header, scales).
pub fn units(g: Kind, d: Kind) usize {
    return 2 * @as(usize, g.bits()) + d.bits();
}
pub fn unitBytes(l: xl.Layout) usize {
    return l.experts * l.inter * l.hidden / 8;
}
pub fn fixedBytes(l: xl.Layout) usize {
    return @sizeOf(xl.Header) + l.layers * l.experts * 2 * (l.guScales() + l.dnScales());
}

/// The plan with the least predicted KL whose file fits in `budget` bytes.
pub fn allocate(a: std.mem.Allocator, p: *const Pred, l: xl.Layout, budget: usize, o: Options) !xl.Plan {
    var opts: std.ArrayList([2]Kind) = .empty;
    defer opts.deinit(a);
    for (o.gate_up) |g| for (o.down) |d| {
        if (!o.down_above or d.bits() > g.bits()) try opts.append(a, .{ g, d });
    };
    if (opts.items.len == 0) return error.NoOptions;
    const fixed = fixedBytes(l);
    if (budget < fixed) return error.TooSmall;
    const cap = @min((budget - fixed) / unitBytes(l), l.layers * 24);
    const cost = try a.alloc(usize, opts.items.len);
    defer a.free(cost);
    for (opts.items, cost) |op, *c| c.* = units(op[0], op[1]);
    const val = try a.alloc(f64, l.layers * opts.items.len);
    defer a.free(val);
    for (0..l.layers) |li| for (opts.items, 0..) |op, k| {
        val[li * opts.items.len + k] = p.layer(li, op[0], op[1]);
    };
    const pick = try knapsack(a, l.layers, cost, val, cap);
    defer a.free(pick);
    var plan: xl.Plan = .{};
    for (pick, 0..) |k, li| {
        plan.gu[li] = opts.items[k][0];
        plan.dn[li] = opts.items[k][1];
    }
    return plan;
}

/// One option per layer (cost[k] units, value val[layer][k]) minimizing the summed value
/// with total cost <= cap. Exact (dynamic programming over the cost).
pub fn knapsack(a: std.mem.Allocator, layers: usize, cost: []const usize, val: []const f64, cap: usize) ![]usize {
    const K = cost.len;
    const inf = std.math.inf(f64);
    var dp = try a.alloc(f64, cap + 1);
    defer a.free(dp);
    var nx = try a.alloc(f64, cap + 1);
    defer a.free(nx);
    const from = try a.alloc(u8, layers * (cap + 1));
    defer a.free(from);
    @memset(dp, inf);
    dp[0] = 0;
    for (0..layers) |li| {
        @memset(nx, inf);
        for (0..cap + 1) |c| for (0..K) |k| {
            if (cost[k] > c or dp[c - cost[k]] == inf) continue;
            const v = dp[c - cost[k]] + val[li * K + k];
            if (v < nx[c]) {
                nx[c] = v;
                from[li * (cap + 1) + c] = @intCast(k);
            }
        };
        std.mem.swap([]f64, &dp, &nx);
    }
    var best: usize = 0;
    for (dp, 0..) |v, c| if (v < dp[best]) {
        best = c;
    };
    if (dp[best] == inf) return error.NoFit;
    const pick = try a.alloc(usize, layers);
    var c = best;
    var li = layers;
    while (li > 0) {
        li -= 1;
        pick[li] = from[li * (cap + 1) + c];
        c -= cost[pick[li]];
    }
    return pick;
}

test {
    _ = @import("xalloc_test.zig");
}
