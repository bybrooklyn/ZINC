//! The trainer on the tiny model: forward parity with the engine's head, gradients against
//! finite differences.
const std = @import("std");
const engine = @import("../engine/model.zig");
const nn = @import("nn.zig");
const gemm = @import("gemm.zig");
const head = @import("head.zig");
const loss = @import("loss.zig");
const data = @import("data.zig");
const testing = std.testing;

/// The tiny model with an indexer budget past the windows used here (dense attention).
pub const Tiny = struct {
    arena: std.heap.ArenaAllocator,
    base: engine.Checkpoint,
    ckpt: engine.Checkpoint,
    model: engine.Model,
    mtp: engine.Mtp,

    pub fn init(t: *Tiny, gpa: std.mem.Allocator) !void {
        t.arena = std.heap.ArenaAllocator.init(gpa);
        const a = t.arena.allocator();
        var parsed = try std.json.parseFromSlice(std.json.Value, a, engine.testdata.config, .{});
        try parsed.value.object.getPtr("text_config").?.object.put(a, "indexer_budget", .{ .integer = 64 });
        const json = try std.json.Stringify.valueAlloc(a, parsed.value, .{});
        t.base = engine.Checkpoint.init(gpa);
        try t.base.addSafetensors(engine.testdata.model);
        t.model = try engine.Model.init(gpa, &t.base, json);
        t.ckpt = engine.Checkpoint.init(gpa);
        try t.ckpt.addSafetensors(try @import("../engine/mtp.zig").tinyMtpFile(a, t.model.cfg));
        t.mtp = try engine.Mtp.init(gpa, &t.model, &t.ckpt);
    }

    pub fn deinit(t: *Tiny) void {
        t.mtp.deinit();
        t.ckpt.deinit();
        t.model.deinit();
        t.base.deinit();
        t.arena.deinit();
    }
};

/// A window from the main model over `toks` (n + 1 of them), as collect makes it.
fn window(a: std.mem.Allocator, model: *const engine.Model, toks: []const u32, k: usize) !data.Window {
    const n = toks.len - 1;
    var st = try engine.State.init(testing.allocator, model);
    defer st.deinit();
    const W = st.streams.len;
    const w: data.Window = .{ .hid = try a.alloc(f32, n * W), .tok1 = try a.dupe(u32, toks[1..]), .ids = try a.alloc(u32, n * k), .lq = try a.alloc(f32, n * k) };
    for (toks, 0..) |t, p| {
        const z = (try model.step(&st, t, true)).?;
        if (p < n) @memcpy(w.hid[p * W ..][0..W], st.streams);
        if (p >= 1) data.topk(z, w.ids[(p - 1) * k ..][0..k], w.lq[(p - 1) * k ..][0..k]);
    }
    return w;
}

const seq = [_]u32{ 231, 101, 88, 175, 303, 257, 283, 173, 28, 7, 7, 34, 175, 19, 64, 200, 5, 77 };

test "train head: forward matches the engine's draft logits" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init(gpa);
    defer t.deinit();
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const a = ar.allocator();
    const k = 8;
    const w = try window(a, &t.model, &seq, k);
    const n = seq.len - 1;
    var net = try head.Net.init(gpa, &t.mtp, 0, 1);
    defer net.deinit();
    const c: nn.Ctx = .{ .gpa = gpa, .a = a, .pool = null };
    const H = t.model.cfg.hidden_size;
    const V = t.model.cfg.vocab_size;
    const xf = try a.alloc(f32, n * H);
    _ = try net.forward(c, n, w.hid, w.tok1, xf);
    const z = try a.alloc(f32, n * V);
    try gemm.fwd(gpa, null, net.lm_head, n, xf, z);
    t.mtp.state.kv_f32 = true;
    const W = w.hid.len / n;
    for (0..n) |p| {
        const want = try t.mtp.draftLogits(w.hid[p * W ..][0..W], w.tok1[p], p);
        for (want, z[p * V ..][0..V]) |x, y| try testing.expectApproxEqAbs(x, y, 2e-4);
    }
}

fn lossOf(net: *const head.Net, gpa: std.mem.Allocator, w: data.Window, n: usize, k: usize, grad: bool) !f64 {
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const c: nn.Ctx = .{ .gpa = gpa, .a = ar.allocator(), .pool = null };
    const H = net.cfg.hidden_size;
    const xf = try c.alloc(n * H);
    var f = try net.forward(c, n, w.hid, w.tok1, xf);
    const dxf = try c.zeros(n * H);
    const s = try loss.run(c, net.lm_head, n, k, xf, w.ids, w.lq, 1.0 / @as(f32, @floatFromInt(n)), if (grad) dxf else null);
    if (grad) try net.backward(c, n, &f, dxf);
    return s.loss / @as(f64, @floatFromInt(n));
}

test "train head: gradients match finite differences" {
    const gpa = testing.allocator;
    var t: Tiny = undefined;
    try t.init(gpa);
    defer t.deinit();
    var ar = std.heap.ArenaAllocator.init(gpa);
    defer ar.deinit();
    const k = 8;
    const n = 12;
    const w = try window(ar.allocator(), &t.model, seq[0 .. n + 1], k);
    var net = try head.Net.init(gpa, &t.mtp, 3, 1);
    defer net.deinit();
    var prng = std.Random.DefaultPrng.init(9);
    const rnd = prng.random();
    // adapters with B != 0, so A has a gradient too
    for (net.lins()) |l| for (@constCast(l.b)) |*v| {
        v.* = rnd.floatNorm(f32) * 0.05;
    };
    _ = try lossOf(&net, gpa, w, n, k, true);
    const grad = try gpa.dupe(f32, net.grad);
    defer gpa.free(grad);
    // each trained group: fusion matrices, norms, every adapter's A and B
    var groups: std.ArrayList([2]usize) = .empty;
    defer groups.deinit(gpa);
    const H = net.cfg.hidden_size;
    const W = H * net.cfg.hc_count;
    var at: usize = 0;
    for ([_]usize{ H * H, H * H, H, W }) |len| {
        try groups.append(gpa, .{ at, len });
        at += len;
    }
    for (net.lins()) |l| for ([_]usize{ l.a.len, l.b.len }) |len| {
        try groups.append(gpa, .{ at, len });
        at += len;
    };
    try testing.expectEqual(net.theta.len, at);
    const d = try gpa.alloc(f32, net.theta.len);
    defer gpa.free(d);
    var bad: usize = 0;
    for (groups.items) |g| {
        @memset(d, 0);
        var want: f64 = 0;
        var nrm: f64 = 0;
        for (d[g[0]..][0..g[1]]) |*v| {
            v.* = rnd.floatNorm(f32);
            nrm += v.* * v.*;
        }
        for (d[g[0]..][0..g[1]], grad[g[0]..][0..g[1]]) |*v, gv| {
            v.* /= @floatCast(@sqrt(nrm));
            want += v.* * gv;
        }
        const eps: f32 = 1e-2;
        for (net.theta, d) |*p, v| p.* += eps * v;
        const up = try lossOf(&net, gpa, w, n, k, false);
        for (net.theta, d) |*p, v| p.* -= 2 * eps * v;
        const dn = try lossOf(&net, gpa, w, n, k, false);
        for (net.theta, d) |*p, v| p.* += eps * v;
        const got = (up - dn) / (2 * eps);
        if (@abs(got - want) <= 0.05 * @abs(want) + 2e-6) continue;
        std.debug.print("group at {d} len {d}: fd {d:.7} grad {d:.7}\n", .{ g[0], g[1], got, want });
        bad += 1;
    }
    try testing.expectEqual(@as(usize, 0), bad);
}
