//! Model descriptors: the shapes the hot kernels are specialized for. A checkpoint whose
//! config matches one gets its kernels (mv_spec.cuh); any other (the tiny test model) runs
//! the generic ones. Adding a model: a descriptor here, then the kernel instances that the
//! "every descriptor width has its kernels" test asks for.
const std = @import("std");
const Config = @import("config.zig").Config;

pub const Desc = struct {
    name: []const u8,
    hidden: u32,
    hc: u32,
    hc_lowrank: u32,
    conv_kernel: u32,
    k_heads: u32,
    k_dim: u32,
    v_heads: u32,
    v_dim: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    idx_heads: u32,
    idx_head_dim: u32,
    idx_group: u32,
    attn_period: u32, // layer i is attention when i % attn_period == attn_period - 1
    experts: u32,
    top_k: u32,
    moe_inter: u32,
    shared_inter: u32,

    pub const Shape = struct { rows: u32, cols: u32 };

    /// Every per-token trunk matvec but the lm_head (matrices uploaded together as one).
    pub fn shapes(comptime d: Desc) []const Shape {
        const h = d.hidden;
        const h4 = d.hc * h;
        const vd = d.v_heads * d.v_dim;
        const qd = d.q_heads * d.head_dim;
        const kvd = d.kv_heads * d.head_dim;
        return &.{
            .{ .rows = d.hc_lowrank + d.hc, .cols = h4 }, // hyper down | inject
            .{ .rows = d.hc_lowrank, .cols = h4 }, // the mixer's down
            .{ .rows = h4, .cols = d.hc_lowrank }, // hyper up
            .{ .rows = 2 * d.k_heads * d.k_dim + 2 * vd + 2 * d.v_heads, .cols = h }, // qkv | z | a | b
            .{ .rows = h, .cols = vd }, // GDN out
            .{ .rows = 2 * qd + 2 * kvd + (d.idx_heads + 1) * d.idx_head_dim, .cols = h }, // q | k | v | idx
            .{ .rows = h, .cols = qd }, // attention o
            .{ .rows = d.experts + 1, .cols = h }, // router | shared expert scale
            .{ .rows = 2 * d.shared_inter, .cols = h }, // shared gate | up
            .{ .rows = h, .cols = d.shared_inter }, // shared down
        };
    }

    /// Matvec input widths of the trunk.
    pub fn widths(comptime d: Desc) []const u32 {
        comptime var out: []const u32 = &.{};
        inline for (comptime d.shapes()) |s| {
            if (std.mem.indexOfScalar(u32, out, s.cols) == null) out = out ++ [_]u32{s.cols};
        }
        return out;
    }

    pub fn matches(d: Desc, c: *const Config) bool {
        const f = .{ .{ d.hidden, c.hidden_size }, .{ d.hc, c.hc_count }, .{ d.hc_lowrank, c.hc_lowrank }, .{ d.conv_kernel, c.conv_kernel }, .{ d.k_heads, c.num_k_heads }, .{ d.k_dim, c.k_head_dim }, .{ d.v_heads, c.num_v_heads }, .{ d.v_dim, c.v_head_dim }, .{ d.q_heads, c.num_heads }, .{ d.kv_heads, c.num_kv_heads }, .{ d.head_dim, c.head_dim }, .{ d.idx_heads, c.idx_heads }, .{ d.idx_head_dim, c.idx_head_dim }, .{ d.idx_group, c.idx_group }, .{ d.experts, c.num_experts }, .{ d.top_k, c.top_k }, .{ d.moe_inter, c.moe_inter }, .{ d.shared_inter, c.shared_inter } };
        inline for (f) |p| if (p[0] != p[1]) return false;
        // the pattern, not the count (zn bench step runs one period)
        for (c.layer_kinds, 0..) |k, i| {
            if ((k == .indexed_attention) != (i % d.attn_period == d.attn_period - 1)) return false;
        }
        return true;
    }
};

pub const qwen4_35b_a3b: Desc = .{ .name = "Qwen4-35B-A3B", .hidden = 2048, .hc = 4, .hc_lowrank = 256, .conv_kernel = 4, .k_heads = 16, .k_dim = 128, .v_heads = 32, .v_dim = 128, .q_heads = 16, .kv_heads = 2, .head_dim = 256, .idx_heads = 4, .idx_head_dim = 128, .idx_group = 4, .attn_period = 4, .experts = 256, .top_k = 8, .moe_inter = 512, .shared_inter = 512 };

pub const all = [_]Desc{qwen4_35b_a3b};

/// The descriptor `c` matches, if any.
pub fn match(c: *const Config) ?*const Desc {
    for (&all) |*d| if (d.matches(c)) return d;
    return null;
}

/// Whether some descriptor has matvecs `cols` wide.
pub fn hasWidth(cols: usize) bool {
    inline for (all) |d| inline for (comptime d.widths()) |w| if (w == cols) return true;
    return false;
}

test "the model's widths" {
    try std.testing.expectEqualSlices(u32, &.{ 8192, 256, 2048, 4096, 512 }, comptime qwen4_35b_a3b.widths());
}
