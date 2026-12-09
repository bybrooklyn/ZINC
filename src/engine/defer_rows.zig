//! Expert deferral in rounds (round_dev, batch_round): each row defers as Dev.step does
//! (defer.zig). Its deferred experts leave the CPU's batch (weight 0 there) and run on the
//! runner while the GPU runs the next layer; their sums land at the end of that layer's
//! MoE block with the row's own inject weights (activated, as rounds keep them).
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const Dev = @import("devstep.zig").Dev;
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;
const moe = @import("moe.zig");
const bpx = @import("bpx.zig");
const dz = @import("defer.zig");
const Defer = dz.Defer;
const max_n = @import("defer_run.zig").max_n;

/// The next job, staged while the pending one is still out.
pub const Stage = struct {
    sel: []u32 = &.{},
    row: []u32 = &.{},
    w: []f32 = &.{},
    n: usize = 0,

    pub fn deinit(s: *Stage, gpa: std.mem.Allocator) void {
        gpa.free(s.sel);
        gpa.free(s.row);
        gpa.free(s.w);
        s.* = .{};
    }

    pub fn ensure(s: *Stage, gpa: std.mem.Allocator, n: usize) !void {
        if (s.w.len >= n) return; // (w last: a failed ensure leaves it short)
        s.deinit(gpa);
        s.sel = try gpa.alloc(u32, n);
        s.row = try gpa.alloc(u32, n);
        s.w = try gpa.alloc(f32, n);
    }
};

/// Whether Dev.step takes layer li as resident (it defers nothing there).
pub fn resident(d: *const Dev, model: *const Model, st: *const State, li: usize) bool {
    const x = d.xc orelse return false;
    const bp = model.layers[li].moe.bp orelse return false;
    return x.resident(li) and bpx.cacheable(bp) and !st.bf16_experts and d.gpu.act8;
}

/// The routed experts of n rows (mb) on the CPU, deferring as Dev.step: route, take each
/// row's deferred experts out, the rest into out. res: the layer is resident.
pub fn routed(f: ?*Defer, c: anytype, st: *State, model: *const Model, li: usize, res: bool, mb: *const moe.Batch, n: usize, xs: []const f32, out: []f32) !void {
    const mo = &model.layers[li].moe;
    const d = f orelse return moe.batchRouted(c, st, mo, li, mb, n, xs, out);
    moe.routeBatch(c, li, mb, n);
    if (st.routes) |g| g.put(li, n, mb.sel, c.top_k);
    try split(d, model, st, li, res, mb, n);
    moe.batchChosen(c, st, mo, li, mb, n, xs, out);
}

/// After routeBatch at layer li: each row's deferred experts (defer.pick) staged, their
/// weights zeroed in mb.
pub fn split(f: *Defer, model: *const Model, st: *const State, li: usize, res: bool, mb: *const moe.Batch, n: usize) !void {
    f.on = dz.layerOn(model, st, li, res);
    f.stage.n = 0;
    if (!f.on) return;
    const k = model.cfg.top_k;
    try f.stage.ensure(f.gpa, n * k);
    if (k > max_n) return;
    for (0..n) |r| {
        const ws = mb.wts[r * k ..][0..k];
        var s: [max_n]u32 = undefined;
        var w: [max_n]f32 = undefined;
        @memcpy(s[0..k], mb.sel[r * k ..][0..k]);
        @memcpy(w[0..k], ws);
        const nd = dz.pick(s[0..k], w[0..k], f.k, f.minw);
        f.routed += k;
        f.deferred += nd;
        for (s[k - nd .. k], w[k - nd .. k]) |e, x| {
            const j = std.mem.indexOfScalar(u32, mb.sel[r * k ..][0..k], e).?;
            ws[j] = 0;
            const i = f.stage.n;
            f.stage.sel[i] = e;
            f.stage.row[i] = @intCast(r);
            f.stage.w[i] = x;
            f.stage.n += 1;
        }
    }
}

/// After the layer's experts: the last layer's sums go up, this layer's staged experts
/// start on xs ([n][H]); inj: the rows' activated inject weights [n][hc].
pub fn land(f: *Defer, d: *Dev, li: usize, bp: ?bpx.Layer, xs: []const f32, inj: hal.DevPtr, n: usize) !void {
    if (f.pend) |l| try f.collect(d, l);
    if (!f.on) return;
    try f.save(d, li, inj, n * f.hc);
    f.owner[li % 2] = li;
    const m = f.stage.n;
    @memcpy(f.w[0..m], f.stage.w[0..m]);
    f.nd = m;
    f.nrows = n;
    try f.run.?.kickRows(bp.?, f.stage.sel[0..m], f.stage.row[0..m], xs[0 .. n * f.run.?.H]);
    f.kicked += 1;
    f.pend = li;
    if (f.same_layer) try f.collect(d, li);
}

/// Before layer li's inject: streams ([n][hc][H]) += each row's landed sum, its layer's
/// inject weights.
pub fn inject(f: *Defer, d: *Dev, c: anytype, li: usize, streams: hal.DevPtr, n: usize) !void {
    const l = f.due orelse return;
    f.due = null;
    f.landed += 1;
    if (f.owner[l % 2] != l or li != l + @intFromBool(!f.same_layer)) f.wrong += 1;
    var s = streams;
    var y = f.ydev;
    var inj = Dev.off(f.inj, (l % 2) * f.cap * f.hc);
    var H: u32 = @intCast(c.hidden_size);
    var hc: u32 = @intCast(c.hc_count);
    var nn: u32 = @intCast(n);
    var p = [_]?*anyopaque{ &s, &y, &inj, &H, &hc, &nn };
    try d.gpu.launch(d.k.inject, Dev.grid(c.hidden_size * c.hc_count * n), .{ 256, 1, 1 }, 0, &p);
}
