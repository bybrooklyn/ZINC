const std = @import("std");
const testing = std.testing;
const pf = @import("prefetch.zig");
const bpx = @import("bpx.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const Mat = @import("mat.zig").Mat;
const safetensors = @import("../pack/safetensors.zig");

test "predict picks the router's top experts, best first" {
    inline for (.{ 96, 128 }) |H| try predictCase(H); // matvec, then the bf16 kernel
}

fn predictCase(comptime H: usize) !void {
    const E = 64;
    var prng = std.Random.DefaultPrng.init(5);
    const r = prng.random();
    var w: [E * H]u16 = undefined;
    var x: [H]f32 = undefined;
    for (&w) |*v| v.* = safetensors.f32ToBf16(r.floatNorm(f32));
    for (&x) |*v| v.* = r.floatNorm(f32);
    const m: Mat = .{ .enc = .bf16, .rows = E, .cols = H, .data = std.mem.sliceAsBytes(&w) };
    var logits: [E]f32 = undefined;
    var got: [16]u32 = undefined;
    pf.predict(m, &x, &logits, &got);
    // reference: f64 dot products, every expert sorted
    var ref: [E]f64 = undefined;
    var order: [E]u32 = undefined;
    for (&ref, &order, 0..) |*l, *o, e| {
        var s: f64 = 0;
        for (0..H) |j| s += @as(f64, @as(f32, @bitCast(@as(u32, w[e * H + j]) << 16))) * x[j];
        l.* = s;
        o.* = @intCast(e);
    }
    std.mem.sort(u32, &order, &ref, struct {
        fn f(l: *const [E]f64, a: u32, b: u32) bool {
            return l[a] > l[b];
        }
    }.f);
    for (got, order[0..16]) |g, o| try testing.expectApproxEqAbs(ref[o], ref[g], 1e-4);
}

/// `n` experts of the given shape over one buffer of patterned bytes.
fn layer(a: std.mem.Allocator, n: usize, H: usize, I: usize) !bpx.Layer {
    const gus = try a.alloc(bpx.XMat, n);
    const dns = try a.alloc(bpx.XMat, n);
    for (gus, dns, 0..) |*g, *d, e| {
        const gt = 2 * I / 8 * (H / 128);
        const dt = H / 8 * (I / 128);
        const gp = try a.alloc(u8, gt * bp3.tile_bytes + 4);
        const dp = try a.alloc(u8, dt * q4.tile_bytes);
        const gs = try a.alloc(u16, gt * 8);
        const ds = try a.alloc(u16, dt * 8);
        for (gp, 0..) |*b, i| b.* = @truncate(i * 7 + e);
        for (dp, 0..) |*b, i| b.* = @truncate(i * 13 + e);
        @memset(gs, @bitCast(@as(f16, 0.01)));
        @memset(ds, @bitCast(@as(f16, 0.01)));
        g.* = .init(.bp3, 2 * I, H, gp.ptr, gs.ptr);
        d.* = .init(.q4, H, I, dp.ptr, ds.ptr);
    }
    return .{ .gu = gus, .dn = dns };
}

test "ranges cover each expert's four arrays" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const l = try layer(arena.allocator(), 3, 256, 128);
    var rg: [8][]const u8 = undefined;
    try testing.expectEqual(@as(usize, 8), pf.ranges(l, &.{ 2, 0 }, &rg));
    try testing.expectEqual(@intFromPtr(l.gu[2].data), @intFromPtr(rg[0].ptr));
    try testing.expectEqual(@as(usize, 256 * 2 * 128 * 3 / 8), rg[0].len); // 3 bits a weight
    try testing.expectEqual(@as(usize, 256 * 128 / 2), rg[6].len); // 4 bits
    try testing.expectEqual(@as(usize, 256 * 128 / 128 * 2), rg[7].len); // an f16 a group
}

test "create frees what it allocated when an allocation fails" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var ls: [2]bpx.Layer = undefined;
    for (&ls) |*l| l.* = try layer(arena.allocator(), 16, 256, 128);
    const w: [64]u8 = @splat(0);
    const r: Mat = .{ .enc = .bf16, .rows = 16, .cols = 2, .data = &w };
    const Make = struct {
        fn run(gpa: std.mem.Allocator, l: []const bpx.Layer, rs: []const Mat) !void {
            (try pf.Ahead.create(gpa, testing.io, l, rs, 4, 256, .{ .threads = 0 })).destroy();
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, Make.run, .{ @as([]const bpx.Layer, &ls), @as([]const Mat, &.{ r, r, r }) });
}

test "the helpers read the given experts, score them, and pause when they miss" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const L = 3;
    var ls: [L]bpx.Layer = undefined;
    for (&ls) |*l| l.* = try layer(a, 16, 256, 128);
    const ah = try pf.Ahead.create(testing.allocator, testing.io, &ls, &.{}, 4, 256, .{ .threads = 3, .min_pct = 50 });
    defer ah.destroy();
    const sel = [_]u32{ 1, 2, 3, 4 };
    for (0..2 * 32) |tok| {
        for (0..L) |li| {
            ah.handoff(li, null, if (tok < 32) &sel else &.{ 9, 10, 11, 12 }, &sel);
            ah.release();
            // let the helpers finish the layer (any wait would do; they read ~1.3 MB)
            var spins: usize = 0;
            while (ah.done.load(.acquire) != ah.gen.load(.acquire) and spins < 1_000_000) : (spins += 1) std.atomic.spinLoopHint();
        }
    }
    const s = ah.st[1];
    try testing.expect(s.posted > 0 and s.done > 0);
    try testing.expect(s.hit8 >= 4 * 30 and s.hit8 <= 4 * 32); // the first 32 tokens' predictions hit
    try testing.expect(!ah.on); // the last 32 missed: paused
    try testing.expect(ah.sink.load(.monotonic) != 0);
}
