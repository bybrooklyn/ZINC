//! Saved expert frequencies (~/.zinc/cache/xfreq.bin): the cache's lfu counts at exit, read at
//! start to fill the slots with what the last session used most, so cold requests hit like warm
//! ones (replay of a 600-token cold trace: 41 -> 61% at 3.1 GB, 39 -> 46% at 1.5 GB; the gain is
//! gone once the cache warms). ZINC_XCACHE_SEED=0: neither read nor written.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const XCache = @import("xcache.zig").XCache;
const bpx = @import("bpx.zig");

const magic = "ZXF1";

fn path(buf: []u8) ?[]const u8 {
    if (@import("builtin").is_test) return null;
    if (std.c.getenv("ZINC_XCACHE_SEED")) |v| if (v[0] == '0') return null;
    const io = std.Io.Threaded.global_single_threaded.io();
    const home = std.mem.span(std.c.getenv("HOME") orelse return null);
    return std.fmt.bufPrint(buf, "{s}/{s}/cache/xfreq.bin", .{ home, @import("../config.zig").dataDirName(io, home) }) catch null;
}

/// Header (magic, u16 layers, u16 experts), then [L][E] f32 counts.
pub fn encode(gpa: std.mem.Allocator, x: *const XCache) ![]u8 {
    const n = x.layers * x.experts;
    const b = try gpa.alloc(u8, 8 + 4 * n);
    @memcpy(b[0..4], magic);
    std.mem.writeInt(u16, b[4..6], @intCast(x.layers), .little);
    std.mem.writeInt(u16, b[6..8], @intCast(x.experts), .little);
    for (0..n) |i| std.mem.writeInt(u32, b[8 + 4 * i ..][0..4], @bitCast(x.s.score(i)), .little);
    return b;
}

/// The counts in b if they fit x's shape.
pub fn decode(b: []const u8, x: *const XCache, out: []f32) bool {
    const n = x.layers * x.experts;
    if (b.len != 8 + 4 * n or !std.mem.eql(u8, b[0..4], magic)) return false;
    if (std.mem.readInt(u16, b[4..6], .little) != x.layers or std.mem.readInt(u16, b[6..8], .little) != x.experts) return false;
    for (out[0..n], 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, b[8 + 4 * i ..][0..4], .little));
    return true;
}

/// At exit (after the last step).
pub fn save(x: *const XCache) void {
    if (x.uses == 0) return;
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const p = path(&buf) orelse return;
    const io = std.Io.Threaded.global_single_threaded.io();
    const b = encode(x.gpa, x) catch return;
    defer x.gpa.free(b);
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = b }) catch {};
}

/// At start, before any step: counts from the file, each layer's slots filled with its top.
pub fn load(x: *XCache, layers: []const ?bpx.Layer) void {
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const p = path(&buf) orelse return;
    const io = std.Io.Threaded.global_single_threaded.io();
    const b = std.Io.Dir.cwd().readFileAlloc(io, p, x.gpa, .limited(64 << 20)) catch return;
    defer x.gpa.free(b);
    if (!decode(b, x, x.s.cnt)) return;
    @memset(x.s.at, x.s.token);
    seed(x, layers) catch {};
}

fn seed(x: *XCache, layers: []const ?bpx.Layer) !void {
    const s = &x.s;
    const E = x.experts;
    var n: usize = 0;
    for (0..x.layers) |l| {
        const bp = layers[l] orelse continue;
        if (!bpx.cacheable(bp)) continue;
        for (s.base[l]..s.base[l + 1]) |sl| {
            var best: ?usize = null;
            for (0..E) |e| {
                const i = l * E + e;
                if (s.slot_of[i] >= 0 or s.cnt[i] <= 0) continue;
                if (best == null or s.cnt[i] > s.cnt[best.?]) best = i;
            }
            const i = best orelse break;
            const e = i - l * E;
            const rb = x.rowbuf[0..x.slot_bytes];
            x.convert(&bp.gu[e], &bp.dn[e], rb);
            try hal.Backend.upload(x.pool + x.phys[sl] * x.stride, rb, x.gpu.stream);
            try hal.Backend.syncStream(x.gpu.stream); // before rowbuf is written again
            s.owner[sl] = @intCast(e);
            s.slot_of[i] = @intCast(sl);
            n += 1;
        }
    }
    std.debug.print("expert cache: {d} slots filled from the last session's counts\n", .{n});
}

test "counts round-trip; another shape is refused" {
    const t = std.testing;
    var x: XCache = undefined;
    x.layers = 2;
    x.experts = 4;
    x.s = try @import("xslots.zig").Slots.init(t.allocator, 4, &.{ 1, 1 }, .{ .half = 1e9 });
    defer x.s.deinit(t.allocator);
    x.s.beginToken();
    for (0..3) |_| _ = x.s.lookup(1, 2);
    const b = try encode(t.allocator, &x);
    defer t.allocator.free(b);
    var got: [8]f32 = undefined;
    try t.expect(decode(b, &x, &got) and got[6] == 3 and got[0] == 0);
    x.experts = 8;
    try t.expect(!decode(b, &x, &got));
}
