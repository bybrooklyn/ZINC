//! Expert hotness for prefill's streamed experts (xpf.zig): route counts a layer, from
//! ZINC_ROUTE_TRACE traces (`zn bench xhot`). The GPU streams the hottest experts and the
//! CPU takes the cold tail, so PCIe moves fewer bytes for the work done.
//! File "ZXH1", u16 layers, u16 experts, then u32 counts [layers][experts], little-endian.
const std = @import("std");
const rt = @import("route_trace.zig");

pub const magic = "ZXH1";

pub const Hot = struct {
    layers: usize,
    experts: usize,
    counts: []u32, // [layers][experts]

    pub fn init(gpa: std.mem.Allocator, layers: usize, experts: usize) !Hot {
        const c = try gpa.alloc(u32, layers * experts);
        @memset(c, 0);
        return .{ .layers = layers, .experts = experts, .counts = c };
    }

    pub fn deinit(h: *Hot, gpa: std.mem.Allocator) void {
        gpa.free(h.counts);
    }

    pub fn row(h: *const Hot, li: usize) []const u32 {
        return h.counts[li * h.experts ..][0..h.experts];
    }

    /// Count a trace's choices (prefill records only if `prefill_only`).
    pub fn add(h: *Hot, t: *const rt.Trace, prefill_only: bool) !void {
        if (t.layers != h.layers or t.experts != h.experts) return error.ShapeMismatch;
        for (t.recs) |rc| {
            if (prefill_only and !rc.prefill) continue;
            if (rc.li >= h.layers) continue;
            for (t.ex[rc.at..][0 .. @as(usize, rc.rows) * t.k]) |e| {
                if (e < h.experts) h.counts[@as(usize, rc.li) * h.experts + e] += 1;
            }
        }
    }

    pub fn parse(gpa: std.mem.Allocator, b: []const u8) !Hot {
        if (b.len < 8 or !std.mem.eql(u8, b[0..4], magic)) return error.BadProfile;
        const L: usize = std.mem.readInt(u16, b[4..6], .little);
        const E: usize = std.mem.readInt(u16, b[6..8], .little);
        if (E == 0 or b.len != 8 + 4 * L * E) return error.BadProfile;
        const h = try init(gpa, L, E);
        for (h.counts, 0..) |*c, i| c.* = std.mem.readInt(u32, b[8 + 4 * i ..][0..4], .little);
        return h;
    }

    pub fn write(h: *const Hot, w: *std.Io.Writer) !void {
        try w.writeAll(magic);
        try w.writeInt(u16, @intCast(h.layers), .little);
        try w.writeInt(u16, @intCast(h.experts), .little);
        for (h.counts) |c| try w.writeInt(u32, c, .little);
    }

    /// Layer li's experts, hottest first (ties: lower id first).
    pub fn rank(h: *const Hot, li: usize, out: []u16) void {
        rankOf(h.row(li), out);
    }
};

/// A profile file (no std.Io: the engine reads it at setup).
pub fn load(gpa: std.mem.Allocator, path: [:0]const u8) !Hot {
    const f = std.c.fopen(path, "rb") orelse return error.FileNotFound;
    defer _ = std.c.fclose(f);
    var head: [8]u8 = undefined;
    if (std.c.fread(&head, 1, 8, f) != 8) return error.BadProfile;
    const n = 8 + 4 * @as(usize, std.mem.readInt(u16, head[4..6], .little)) * std.mem.readInt(u16, head[6..8], .little);
    const b = try gpa.alloc(u8, n + 1);
    defer gpa.free(b);
    @memcpy(b[0..8], &head);
    if (std.c.fread(b[8..].ptr, 1, n + 1 - 8, f) != n - 8) return error.BadProfile;
    return Hot.parse(gpa, b[0..n]);
}

pub fn rankOf(cnt: []const u32, out: []u16) void {
    for (out, 0..) |*o, i| o.* = @intCast(i);
    std.mem.sort(u16, out, cnt, struct {
        fn f(c: []const u32, a: u16, b: u16) bool {
            return c[a] > c[b] or (c[a] == c[b] and a < b);
        }
    }.f);
}

/// ids = the first `early` of `rank` in ascending id (copied before routing), the rest of
/// the first eg (the GPU's) ascending, then the others ascending: runs of adjacent ids copy
/// as one span.
pub fn split(rank: []const u16, early: usize, eg: usize, ids: []u16) void {
    @memcpy(ids, rank);
    std.mem.sort(u16, ids[0..early], {}, std.sort.asc(u16));
    std.mem.sort(u16, ids[early..eg], {}, std.sort.asc(u16));
    std.mem.sort(u16, ids[eg..], {}, std.sort.asc(u16));
}

/// Share of `cnt`'s choices outside the first eg of `rank` (the CPU's under that split).
pub fn tail(cnt: []const u32, rank: []const u16, eg: usize) f64 {
    var all: f64 = 0;
    var t: f64 = 0;
    for (rank, 0..) |e, i| {
        const v: f64 = @floatFromInt(cnt[e]);
        all += v;
        if (i >= eg) t += v;
    }
    return if (all == 0) 0 else t / all;
}

test "rank, split and tail" {
    const cnt = [_]u32{ 1, 9, 0, 5, 5, 2 };
    var r: [6]u16 = undefined;
    rankOf(&cnt, &r);
    try std.testing.expectEqualSlices(u16, &.{ 1, 3, 4, 5, 0, 2 }, &r);
    var ids: [6]u16 = undefined;
    split(&r, 3, 3, &ids);
    try std.testing.expectEqualSlices(u16, &.{ 1, 3, 4, 0, 2, 5 }, &ids);
    split(&r, 2, 4, &ids);
    try std.testing.expectEqualSlices(u16, &.{ 1, 3, 4, 5, 0, 2 }, &ids);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0 / 22.0), tail(&cnt, &r, 3), 1e-12);
}

test "a profile writes and parses back" {
    const gpa = std.testing.allocator;
    var h = try Hot.init(gpa, 2, 3);
    defer h.deinit(gpa);
    for (h.counts, 0..) |*c, i| c.* = @intCast(i * 7);
    var buf: [64]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try h.write(&w);
    var g = try Hot.parse(gpa, w.buffered());
    defer g.deinit(gpa);
    try std.testing.expectEqualSlices(u32, h.counts, g.counts);
}
