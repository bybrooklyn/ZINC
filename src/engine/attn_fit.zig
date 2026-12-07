//! VRAM the decode attention mirror (attn_dev.zig) takes, and what to mirror in a budget.
const std = @import("std");
const nvfp4 = @import("../kv/nvfp4.zig");
const fp8 = @import("../kv/fp8.zig");

/// What the mirror holds: the KV codec, index keys in FP8 or f32.
pub const Shape = struct {
    nkv: usize,
    hd: usize,
    D: usize,
    gsz: usize,
    nv4: bool = false,
    f8: bool = false,

    /// Bytes of a token's K (or V) row, every KV head.
    pub fn kvRow(s: Shape) usize {
        return if (s.nv4) s.nkv * nvfp4.rowBytes(s.hd) else s.nkv * s.hd * 2;
    }

    /// Bytes of a group's index key.
    pub fn keyRow(s: Shape) usize {
        return if (s.f8) fp8.rowBytes(s.D) else s.D * 4;
    }

    /// VRAM of a mirror of cap tokens over `layers` layers (scores shared).
    pub fn bytes(s: Shape, layers: usize, cap: usize) usize {
        const ng = cap / s.gsz;
        return layers * (2 * cap * s.kvRow() + ng * s.keyRow() + s.D * 4) + ng * 4;
    }

    /// The most tokens `layers` layers fit in budget bytes.
    pub fn maxTokens(s: Shape, layers: usize, budget: usize) usize {
        const per = @as(f64, @floatFromInt(layers * 2 * s.kvRow())) + @as(f64, @floatFromInt(layers * s.keyRow() + 4)) / @as(f64, @floatFromInt(s.gsz));
        const fixed = layers * s.D * 4;
        if (budget <= fixed) return 0;
        return @intFromFloat(@as(f64, @floatFromInt(budget - fixed)) / per);
    }
};

pub const Plan = struct { cap: usize, layers: usize };

/// The mirror for n + more tokens in budget bytes: all layers with room to grow (room), then
/// with what room the budget leaves (at least min_room), then the first few layers (0: none).
pub fn plan(s: Shape, layers: usize, n: usize, more: usize, room: usize, min_room: usize, budget: usize) Plan {
    const a = 8 * s.gsz;
    const big = std.mem.alignForward(usize, n + more + room, a);
    if (s.bytes(layers, big) <= budget) return .{ .cap = big, .layers = layers };
    const cap = std.mem.alignForward(usize, n + more + @min(room, min_room), a);
    const most = std.mem.alignBackward(usize, s.maxTokens(layers, budget), a);
    if (most >= cap and s.bytes(layers, most) <= budget) return .{ .cap = most, .layers = layers };
    var l = layers;
    while (l > 0 and s.bytes(l, cap) > budget) l -= 1;
    return .{ .cap = cap, .layers = l };
}

const real: Shape = .{ .nkv = 2, .hd = 256, .D = 128, .gsz = 4 };

test "mirror bytes per token at the real shapes" {
    const bf = real;
    const nv = Shape{ .nkv = 2, .hd = 256, .D = 128, .gsz = 4, .nv4 = true };
    const nf = Shape{ .nkv = 2, .hd = 256, .D = 128, .gsz = 4, .nv4 = true, .f8 = true };
    try std.testing.expectEqual(@as(usize, 1024), bf.kvRow());
    try std.testing.expectEqual(@as(usize, 296), nv.kvRow());
    try std.testing.expectEqual(@as(usize, 132), nf.keyRow());
    // a layer at 4096 tokens: K + V + keys (+ tail), the shared scores
    try std.testing.expectEqual(@as(usize, 4096 * 2048 + 1024 * 512 + 512 + 4096), bf.bytes(1, 4096));
    try std.testing.expectEqual(@as(usize, 4096 * 592 + 1024 * 132 + 512 + 4096), nf.bytes(1, 4096));
}

test "plan: room, then the least room, then fewer layers, then none" {
    const s = real;
    const one = s.bytes(1, 8192);
    var p = plan(s, 10, 4000, 1, 4096, 64, 100 * one);
    try std.testing.expectEqual(Plan{ .cap = 8128, .layers = 10 }, p); // 4000 + 1 + 4096, aligned to 32
    p = plan(s, 10, 4000, 1, 4096, 64, 10 * s.bytes(1, 4096));
    try std.testing.expectEqual(Plan{ .cap = 4096, .layers = 10 }, p);
    p = plan(s, 10, 4000, 1, 4096, 64, 3 * s.bytes(1, 4096) + 10);
    try std.testing.expectEqual(Plan{ .cap = 4096, .layers = 3 }, p);
    p = plan(s, 10, 4000, 1, 4096, 64, 10 * s.bytes(1, 6000)); // part of the room
    try std.testing.expectEqual(Plan{ .cap = 5984, .layers = 10 }, p);
    p = plan(s, 10, 4000, 1, 4096, 64, 1000);
    try std.testing.expectEqual(@as(usize, 0), p.layers);
    // maxTokens agrees with bytes
    const n = s.maxTokens(10, 1 << 30);
    try std.testing.expect(s.bytes(10, n / 4 * 4) <= 1 << 30 and s.bytes(10, n + 8) > 1 << 30);
}

test "max context the mirror fits, 10 attention layers, trunk loaded" {
    // budget = card - trunk (docs/22: 2.25 int8, 3.46 tiered, 4.31 GiB bf16) - 0.7 GB desktop
    // and scratch (devstep.makeCache's keep) - 256 MB the mirror leaves free; expert cache off
    const gib: f64 = 1 << 30;
    const mib: usize = 1 << 20;
    const Card = struct { name: []const u8, total: usize, trunk: f64 };
    const cards = [_]Card{
        .{ .name = "8 GB, int8 trunk", .total = 8192 * mib, .trunk = 2.25 },
        .{ .name = "8 GB, tiered trunk", .total = 8192 * mib, .trunk = 3.46 },
        .{ .name = "16 GB, bf16 trunk", .total = 16384 * mib, .trunk = 4.31 },
    };
    for (cards) |cd| {
        const budget = cd.total - @as(usize, @intFromFloat(cd.trunk * gib)) - 700 * mib - 256 * mib;
        var k: [3]usize = undefined;
        for ([_][2]bool{ .{ false, false }, .{ true, false }, .{ true, true } }, &k) |f, *out| {
            var s = real;
            s.nv4 = f[0];
            s.f8 = f[1];
            out.* = s.maxTokens(10, budget);
        }
        std.debug.print("mirror max context, {s} ({d} MiB): bf16 {d}K, nvfp4 {d}K, nvfp4+fp8 keys {d}K tokens\n", .{ cd.name, budget / mib, k[0] / 1000, k[1] / 1000, k[2] / 1000 });
        try std.testing.expect(k[1] > 3 * k[0] and k[2] > k[1]);
    }
}
