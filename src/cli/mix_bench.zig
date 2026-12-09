//! `zn bench mix`: the drafter mix MODELLED: tok/s of simulated rounds for plain steps,
//! each drafter alone (lookup, MTP, DFlash2) and mixed, from assumed acceptance and costs
//! (spec_mix's planner and Depth as gen runs them). Not a measurement.
const std = @import("std");
const engine = @import("../engine/model.zig");
const spec = engine.spec;
const mix_zig = engine.spec_mix;
const cost = @import("../engine/spec_cost.zig");

/// A simulated source: p[i] the chance draft i holds given those before, `avail` the
/// share of rounds it can draft at all, cost ms (fixed, per draft).
const Sim = struct { name: []const u8, kind: mix_zig.Kind, p: []const f64, avail: f64 = 1, fixed: f64 = 0, per: f64 = 0 };

const Fake = struct {
    fn drafter(s: *const Sim) spec.Drafter {
        return .{ .ctx = @constCast(s), .propose = propose };
    }
    fn propose(_: *anyopaque, _: []const u32, out: []u32) usize {
        @memset(out, 1);
        return out.len;
    }
};

fn held(r: std.Random, s: *const Sim, k: usize) usize {
    var n: usize = 0;
    while (n < k and r.float(f64) < s.p[@min(n, s.p.len - 1)]) n += 1;
    return n;
}

/// tok/s over `rounds` simulated rounds of srcs mixed on rounds costing `c`.
fn simulate(srcs: []const Sim, c: cost.Costs, rounds: usize, tree_ok: bool) f64 {
    var prng = std.Random.DefaultPrng.init(42);
    const r = prng.random();
    var m: mix_zig.Mix = .{};
    for (srcs) |*s| m.add(s.kind, Fake.drafter(s));
    for (m.srcs[0..m.n], srcs) |*x, s| {
        x.fixed_ms = s.fixed;
        x.per_ms = s.per;
    }
    var depth: spec.Depth = .{};
    var ms: f64 = 0;
    var toks: f64 = 0;
    for (0..rounds) |_| {
        // a lookup source drafts only on some rounds: hide it by acceptance 0 for the plan
        var can: [3]bool = undefined;
        for (srcs, 0..) |s, i| can[i] = r.float(f64) < s.avail;
        var saved: [3][spec.Depth.max]f64 = undefined;
        for (0..m.n) |i| {
            saved[i] = m.srcs[i].p;
            if (!can[i]) @memset(&m.srcs[i].p, 0);
        }
        const pl = m.plan(&depth, spec.Depth.max, tree_ok, &.{});
        for (0..m.n) |i| m.srcs[i].p = saved[i];
        var got: usize = 0;
        var rows: usize = 1;
        var draft_ms: f64 = 0;
        inline for (.{ "a", "b" }) |f| if (@field(pl, f)) |pk| {
            const s = &srcs[pk.src];
            const h = if (can[pk.src]) held(r, s, pk.k) else 0;
            m.srcs[pk.src].last = m.rounds;
            m.srcs[pk.src].observe(h, pk.k);
            got = @max(got, h);
            rows += pk.k + @as(usize, if (std.mem.eql(u8, f, "b")) 1 else 0);
            draft_ms += s.fixed + s.per * @as(f64, @floatFromInt(pk.k));
        };
        const round = c.roundMs(rows) * (0.95 + 0.1 * r.float(f64));
        depth.timed(rows, @intFromFloat(round * 1e6), 0, 0, null);
        ms += round + draft_ms;
        toks += @floatFromInt(1 + got);
    }
    return 1000 * toks / ms;
}

pub fn run(out: *std.Io.Writer) !u8 {
    defer out.flush() catch {};
    // DFlash2 acceptance from RadixArk's card (greedy AL 4.66 pooled, 3.0 on MT-Bench, at
    // 7 drafts: p 0.84 and 0.68), its pass 1.6 ms (a guess); MTP as measured on code on the
    // 8 GB rig (untuned, 78-82% a position, its head 9.1 ms a draft on the host); prose MTP
    // a guess; lookup holds well but drafts on a share of rounds only.
    const code = [_]Sim{
        .{ .name = "lookup", .kind = .lookup, .p = &.{0.85}, .avail = 0.45, .fixed = 0.02 },
        .{ .name = "mtp", .kind = .mtp, .p = &.{ 0.82, 0.8, 0.79, 0.78 }, .per = 9.1 },
        .{ .name = "dflash", .kind = .dflash, .p = &.{0.84}, .fixed = 1.6 },
    };
    const prose = [_]Sim{
        .{ .name = "lookup", .kind = .lookup, .p = &.{0.6}, .avail = 0.1, .fixed = 0.02 },
        .{ .name = "mtp", .kind = .mtp, .p = &.{ 0.7, 0.55, 0.45 }, .per = 9.1 },
        .{ .name = "dflash", .kind = .dflash, .p = &.{0.68}, .fixed = 1.6 },
    };
    // rounds: the 8 GB rig (Depth's shape, 20% of expert uses from VRAM), and a 16 GB card
    const rigs = [_]struct { []const u8, cost.Costs }{
        .{ "8 GB", .{ .trunk_ms = 11.7, .row_ms = 1.5, .expert_ms = 0.028, .vram = 0.2 } },
        .{ "16 GB", .{ .trunk_ms = 9.0, .row_ms = 0.8, .expert_ms = 0.022, .vram = 0.6 } },
    };
    try out.writeAll("drafter mix, MODELLED (tok/s of simulated rounds from assumed acceptance and costs; 4000 rounds; trees on the device trunk)\n");
    try out.writeAll("  text   rig     plain  lookup     mtp  dflash     mix  mix(no trees)\n");
    for ([_]struct { []const u8, []const Sim }{ .{ "code", &code }, .{ "prose", &prose } }) |tx| for (rigs) |rg| {
        const plain = 1000 / rg[1].roundMs(1);
        try out.print("  {s:<6} {s:<6} {d:6.1}", .{ tx[0], rg[0], plain });
        for (0..3) |s| try out.print("  {d:6.1}", .{simulate(tx[1][s .. s + 1], rg[1], 4000, false)});
        try out.print("  {d:6.1}  {d:6.1}\n", .{ simulate(tx[1], rg[1], 4000, true), simulate(tx[1], rg[1], 4000, false) });
    };
    try out.flush();
    return 0;
}

test "the simulated mix is at least as fast as its best source alone" {
    const c: cost.Costs = .{ .trunk_ms = 11.7, .row_ms = 1.5, .expert_ms = 0.028, .vram = 0.2 };
    const srcs = [_]Sim{
        .{ .name = "mtp", .kind = .mtp, .p = &.{ 0.75, 0.6 }, .per = 0.6 },
        .{ .name = "dflash", .kind = .dflash, .p = &.{0.84}, .fixed = 1.6 },
    };
    const best = @max(simulate(srcs[0..1], c, 3000, false), simulate(srcs[1..2], c, 3000, false));
    try std.testing.expect(simulate(&srcs, c, 3000, false) > 0.97 * best);
    try std.testing.expect(best > 1000 / c.roundMs(1));
}
