//! ZINC_GDN_HOST_BENCH=1: a host round's GDN layers alone at the real shapes (32 v heads,
//! dk = dv = 128, 30 layers, 8 threads): old (snapshot copy, rows in place, a cut back
//! restores) against new (gdn_round pass; keeping all is a copy of its end state), for
//! rounds of 2, 5 and 9 rows kept whole or cut to one. A cut back's replay is left out of
//! both (the same work). ms a round.
const std = @import("std");
const testing = std.testing;
const gdn = @import("gdn.zig");
const Round = @import("gdn_round.zig").Round;
const model_zig = @import("model.zig");
const tiny = @import("testdata.zig");
const Gpu = @import("gpu.zig").Gpu;

const L = 30;

fn fill(a: std.mem.Allocator, r: std.Random, n: usize, s: f32) ![]f32 {
    const v = try a.alloc(f32, n);
    for (v) |*x| x.* = (r.float(f32) * 2 - 1) * s;
    return v;
}

test "ZINC_GDN_HOST_BENCH=1: host GDN rounds, snapshot copies against the pass" {
    if (std.c.getenv("ZINC_GDN_HOST_BENCH") == null) return error.SkipZigTest;
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    var c = model.cfg;
    c.num_k_heads = 16;
    c.k_head_dim = 128;
    c.num_v_heads = 32;
    c.v_head_dim = 128;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x51);
    const rnd = prng.random();
    const nv = c.num_v_heads;
    const vd = nv * c.v_head_dim;
    const cd = 2 * c.num_k_heads * c.k_head_dim + vd;
    const ns = nv * c.k_head_dim * c.v_head_dim;
    const nh = (c.conv_kernel - 1) * cd;
    const pool = try model_zig.Pool.create(gpa, testing.io, 8);
    defer pool.destroy();
    const aexp = try fill(a, rnd, nv, 0.5);
    for (aexp) |*x| x.* = @abs(x.*);
    const g: gdn.Gdn = .{ .qkv = undefined, .z = undefined, .a = undefined, .b = undefined, .out = undefined, .conv = try fill(a, rnd, cd * c.conv_kernel, 0.5), .a_exp = aexp, .dt_bias = try fill(a, rnd, nv, 0.5), .norm = try fill(a, rnd, c.v_head_dim, 1) };
    const Layer = struct { gdn: ?gdn.Gdn };
    const LState = struct { gdn: ?gdn.GdnState };
    var layers: [L]Layer = undefined;
    var sts: [L]LState = undefined;
    var snap: [L][2][]f32 = undefined;
    for (&layers, &sts, &snap) |*l, *s, *sn| {
        l.* = .{ .gdn = g };
        s.* = .{ .gdn = .{ .s = try fill(a, rnd, ns, 0.05), .hist = try fill(a, rnd, nh, 1) } };
        sn.* = .{ try a.alloc(f32, ns), try a.alloc(f32, nh) };
    }
    const is: [L]bool = @splat(true);
    var r = try Round.init(gpa, &c, &is, 9);
    defer r.deinit();
    const raw = try fill(a, rnd, 9 * cd, 1);
    const z = try fill(a, rnd, 9 * vd, 1);
    const ga = try fill(a, rnd, 9 * nv, 1);
    const gb = try fill(a, rnd, 9 * nv, 1);
    const o = try a.alloc(f32, 9 * vd);
    const qkv = try a.alloc(f32, cd);
    const delta = try a.alloc(f32, c.v_head_dim);
    std.debug.print("host GDN round, 30 layers, 8 threads, ms old/new:", .{});
    for ([_]usize{ 2, 5, 9 }) |n| for ([_]bool{ true, false }) |all| {
        var best: [2]f64 = .{ 1e9, 1e9 };
        for (0..5) |_| for (0..2) |m| {
            const t0 = Gpu.now();
            if (m == 0) {
                for (&sts, &snap) |*s, sn| {
                    @memcpy(sn[0], s.gdn.?.s);
                    @memcpy(sn[1], s.gdn.?.hist);
                    for (0..n) |t| gdn.core(&c, pool, &g, &s.gdn.?, raw[t * cd ..][0..cd], z[t * vd ..][0..vd], ga[t * nv ..][0..nv], gb[t * nv ..][0..nv], qkv, delta, o[0..vd]);
                    if (!all) {
                        @memcpy(s.gdn.?.s, sn[0]);
                        @memcpy(s.gdn.?.hist, sn[1]);
                    }
                }
            } else {
                try r.begin(&.{n});
                for (&sts, 0..) |*s, li| r.pass(&c, pool, li, &g, &s.gdn.?, raw, z, ga, gb, o);
                if (all) r.commit(&c, pool, &layers, &sts, 0, n, qkv, delta, o[0..vd]);
            }
            best[m] = @min(best[m], @as(f64, @floatFromInt(Gpu.now() - t0)) / 1e6);
        };
        std.debug.print("  {d}({s}) {d:.2}/{d:.2}", .{ n, if (all) "all" else "one", best[0], best[1] });
    };
    std.debug.print("\n", .{});
}
