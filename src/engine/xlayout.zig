//! The bitplane experts file (Q4ZB): a 4 KiB header, then per layer all gate_up planes, all
//! gate_up scales, all down data, all down scales. Each layer may have its own formats
//! (version 2 lists them); version 1 is gate_up BP3 and down Q4 everywhere.
const std = @import("std");
const Kind = @import("xmat.zig").Kind;

const G = 128;
pub const max_layers = 256;
pub const max_experts = 1024;
/// The kernels' and quantizer's stack buffers: down's rows (512 tiles), expertTokens' inter.
pub const max_hidden = 4096;
pub const max_inter = 1024;

/// Each layer's gate_up and down formats.
pub const Plan = struct {
    gu: [max_layers]Kind = @splat(.bp3),
    dn: [max_layers]Kind = @splat(.q4),

    pub fn uniform(gu: Kind, dn: Kind) Plan {
        return .{ .gu = @splat(gu), .dn = @splat(dn) };
    }
    /// Gate_up BP3 and down Q4 in every layer: a version 1 file.
    pub fn legacy(p: *const Plan, layers: usize) bool {
        for (p.gu[0..layers], p.dn[0..layers]) |g, d| if (g != .bp3 or d != .q4) return false;
        return true;
    }
};

pub const Header = extern struct {
    magic: [4]u8 = "Q4ZB".*,
    version: u32 = 1,
    fingerprint: u64,
    layers: u32,
    experts: u32,
    hidden: u32,
    inter: u32,
    rot: u32 = 0, // 1: Hadamard-rotated inputs (rot.zig), signs from rot_seed
    _r: u32 = 0,
    rot_seed: u64 = 0,
    kinds: [max_layers][2]u8 = @splat(.{ 0, 0 }), // version 2: each layer's gate_up, down bits
    _pad: [4096 - 48 - 2 * max_layers]u8 = @splat(0),

    pub fn make(fp: u64, l: Layout, seed: ?u64) Header {
        var h: Header = .{ .fingerprint = fp, .layers = @intCast(l.layers), .experts = @intCast(l.experts), .hidden = @intCast(l.hidden), .inter = @intCast(l.inter), .rot = @intFromBool(seed != null), .rot_seed = seed orelse 0 };
        if (l.plan.legacy(l.layers)) return h;
        h.version = 2;
        for (0..l.layers) |li| h.kinds[li] = .{ l.plan.gu[li].bits(), l.plan.dn[li].bits() };
        return h;
    }

    /// The formats it records, or null if this build cannot read them.
    pub fn plan(h: *const Header) ?Plan {
        var p: Plan = .{};
        if (h.layers > max_layers) return null;
        for (h.kinds, 0..) |k, li| {
            const used = h.version == 2 and li < h.layers;
            if (!used) {
                if (k[0] != 0 or k[1] != 0) return null;
                continue;
            }
            p.gu[li] = Kind.ofBits(k[0]) orelse return null;
            p.dn[li] = Kind.ofBits(k[1]) orelse return null;
        }
        return if (h.version == 1 or h.version == 2) p else null;
    }
};

pub const Layout = struct {
    layers: usize,
    experts: usize,
    hidden: usize,
    inter: usize,
    plan: Plan = .{},

    pub fn forModel(m: anytype) Layout {
        const c = &m.cfg;
        return .{ .layers = c.numLayers(), .experts = c.num_experts, .hidden = c.hidden_size, .inter = c.moe_inter };
    }
    pub fn ok(l: Layout) bool {
        return l.hidden % G == 0 and l.inter % G == 0 and l.layers <= max_layers and
            l.hidden <= max_hidden and l.inter <= max_inter;
    }
    pub fn guTiles(l: Layout) usize {
        return 2 * l.inter / 8;
    }
    pub fn dnTiles(l: Layout) usize {
        return l.hidden / 8;
    }
    pub fn guPlanes(l: Layout, li: usize) usize { // bytes per expert
        return l.guTiles() * (l.hidden / G) * l.plan.gu[li].tileBytes();
    }
    pub fn guScales(l: Layout) usize { // f16 count per expert
        return l.guTiles() * (l.hidden / G) * 8;
    }
    pub fn dnData(l: Layout, li: usize) usize {
        return l.dnTiles() * (l.inter / G) * l.plan.dn[li].tileBytes();
    }
    pub fn dnScales(l: Layout) usize {
        return l.dnTiles() * (l.inter / G) * 8;
    }
    pub fn layerBytes(l: Layout, li: usize) usize {
        return l.experts * (l.guPlanes(li) + 2 * l.guScales() + l.dnData(li) + 2 * l.dnScales());
    }
    pub fn maxLayerBytes(l: Layout) usize {
        var m: usize = 0;
        for (0..l.layers) |li| m = @max(m, l.layerBytes(li));
        return m;
    }
    pub fn layerOffset(l: Layout, li: usize) usize {
        var at: usize = @sizeOf(Header);
        for (0..li) |k| at += l.layerBytes(k);
        return at;
    }
    pub fn fileBytes(l: Layout) usize {
        return l.layerOffset(l.layers);
    }
    pub fn guPlanesAt(l: Layout, li: usize, e: usize) usize {
        return l.layerOffset(li) + e * l.guPlanes(li);
    }
    pub fn guScalesAt(l: Layout, li: usize, e: usize) usize {
        return l.layerOffset(li) + l.experts * l.guPlanes(li) + e * 2 * l.guScales();
    }
    pub fn dnDataAt(l: Layout, li: usize, e: usize) usize {
        return l.layerOffset(li) + l.experts * (l.guPlanes(li) + 2 * l.guScales()) + e * l.dnData(li);
    }
    pub fn dnScalesAt(l: Layout, li: usize, e: usize) usize {
        return l.layerOffset(li) + l.experts * (l.guPlanes(li) + 2 * l.guScales() + l.dnData(li)) + e * 2 * l.dnScales();
    }
};

test "ok refuses shapes past the stack buffers" {
    const l: Layout = .{ .layers = 1, .experts = 1, .hidden = 2048, .inter = 512 };
    try std.testing.expect(l.ok());
    var w = l;
    w.hidden = 8192;
    try std.testing.expect(!w.ok());
    w = l;
    w.inter = 2048;
    try std.testing.expect(!w.ok());
}

test "a legacy plan writes a version 1 header; others list their formats and read back" {
    const l: Layout = .{ .layers = 3, .experts = 2, .hidden = 256, .inter = 128 };
    const h1 = Header.make(7, l, null);
    try std.testing.expectEqual(@as(u32, 1), h1.version);
    try std.testing.expect(std.mem.allEqual(u8, std.mem.asBytes(&h1.kinds), 0));
    var m = l;
    m.plan.gu[1] = .bp2;
    m.plan.dn[2] = .q8;
    const h2 = Header.make(7, m, null);
    try std.testing.expectEqual(@as(u32, 2), h2.version);
    const p = h2.plan().?;
    try std.testing.expectEqual(Kind.bp2, p.gu[1]);
    try std.testing.expectEqual(Kind.q8, p.dn[2]);
    try std.testing.expectEqual(Kind.bp3, p.gu[0]);
    try std.testing.expect(m.fileBytes() != l.fileBytes());
    var bad = h2;
    bad.kinds[1][0] = 5;
    try std.testing.expect(bad.plan() == null);
    bad = h1;
    bad.kinds[0][0] = 3; // v1 lists nothing
    try std.testing.expect(bad.plan() == null);
}
