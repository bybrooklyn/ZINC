const std = @import("std");

extern "c" fn quarry_fwht_ortho_f32_inplace(x: [*]f32, n: usize) void;

/// Asymmetric 4-bit quantization of a slice of f32 into packed nibbles (2 values/byte).
pub fn quantize4Bit(src: []const f32, dst_nibbles: []u8) struct { scale: f16, zp: f16 } {
    var vmin = src[0];
    var vmax = src[0];
    for (src[1..]) |v| {
        vmin = @min(vmin, v);
        vmax = @max(vmax, v);
    }
    const span = vmax - vmin;
    @memset(dst_nibbles, 0);
    if (span <= 0) return .{ .scale = 0, .zp = 0 };

    const s16: f16 = @floatCast(span / 15.0);
    const scale: f32 = @floatCast(s16);
    if (scale <= 0) return .{ .scale = 0, .zp = 0 };
    const z16: f16 = @floatCast(-vmin / scale);
    const zp: f32 = @floatCast(z16);
    const inv = 1.0 / scale;

    for (src, 0..) |v, i| {
        const q: u8 = @intFromFloat(@round(std.math.clamp(v * inv + zp, 0.0, 15.0)));
        if ((i & 1) == 0) dst_nibbles[i >> 1] |= q else dst_nibbles[i >> 1] |= (q << 4);
    }
    return .{ .scale = s16, .zp = z16 };
}

pub fn dequantize4Bit(nibbles: []const u8, scale_h: f16, zp_h: f16, out: []f32) void {
    const scale: f32 = @floatCast(scale_h);
    const zp: f32 = @floatCast(zp_h);
    for (0..out.len) |i| {
        const b = nibbles[i >> 1];
        const q: u8 = if ((i & 1) == 0) (b & 0x0F) else (b >> 4);
        out[i] = scale * (@as(f32, @floatFromInt(q)) - zp);
    }
}

/// 2-bit superkey indexer over 4-token blocks (128 dims -> 32 bytes/block, docs/05).
pub const SuperkeyIndexer = struct {
    pub const dim: usize = 128;
    pub const block_tokens: usize = 4;
    pub const bytes_per_block: usize = 32; // 128 x 2 bits

    max_blocks: usize,
    n_blocks: usize = 0,
    codes: []u8, // [max_blocks * 32]
    scales: []f16, // [max_blocks]
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, max_blocks: usize) !SuperkeyIndexer {
        const codes = try alloc.alloc(u8, max_blocks * bytes_per_block);
        errdefer alloc.free(codes);
        @memset(codes, 0);
        const scales = try alloc.alloc(f16, max_blocks);
        @memset(scales, 0);
        return .{ .max_blocks = max_blocks, .codes = codes, .scales = scales, .allocator = alloc };
    }

    /// Quantize a 128-dim block superkey (symmetric 2-bit: levels {-1.5, -0.5, +0.5, +1.5}).
    pub fn appendBlock(self: *SuperkeyIndexer, key: *const [dim]f32) !void {
        if (self.n_blocks >= self.max_blocks) return error.IndexerFull;
        var amax: f32 = 0;
        for (key) |v| amax = @max(amax, @abs(v));
        const b = self.n_blocks;
        const dst = self.codes[b * bytes_per_block .. (b + 1) * bytes_per_block];
        @memset(dst, 0);

        if (amax > 0) {
            const s16: f16 = @floatCast(amax / 1.5);
            const scale: f32 = @floatCast(s16);
            self.scales[b] = s16;
            const inv = 1.0 / scale;
            for (0..dim) |i| {
                const q: u8 = @intFromFloat(@round(std.math.clamp(key[i] * inv + 1.5, 0.0, 3.0)));
                const shift: u3 = @intCast((i & 3) * 2);
                dst[i >> 2] |= (q << shift);
            }
        } else {
            self.scales[b] = 0;
        }
        self.n_blocks += 1;
    }

    pub const ScoredBlock = struct { block_idx: u32, score: f32 };

    /// Scan all blocks and return top-k block indices by approximate dot product.
    pub fn selectTopK(self: *const SuperkeyIndexer, query: *const [dim]f32, out_top: []ScoredBlock) usize {
        const k = @min(out_top.len, self.n_blocks);
        for (0..k) |i| out_top[i] = .{ .block_idx = 0, .score = -std.math.inf(f32) };

        for (0..self.n_blocks) |b| {
            const src = self.codes[b * bytes_per_block .. (b + 1) * bytes_per_block];
            const scale: f32 = @floatCast(self.scales[b]);
            var dot: f32 = 0;
            for (0..dim) |i| {
                const shift: u3 = @intCast((i & 3) * 2);
                const q: u8 = (src[i >> 2] >> shift) & 3;
                dot += query[i] * (@as(f32, @floatFromInt(q)) - 1.5);
            }
            const score = dot * scale;

            // Maintain min-slot in top-k
            var min_i: usize = 0;
            for (1..k) |j| {
                if (out_top[j].score < out_top[min_i].score) min_i = j;
            }
            if (score > out_top[min_i].score) {
                out_top[min_i] = .{ .block_idx = @intCast(b), .score = score };
            }
        }
        return k;
    }

    pub fn deinit(self: *SuperkeyIndexer) void {
        self.allocator.free(self.codes);
        self.allocator.free(self.scales);
        self.* = undefined;
    }
};

test "M7 KV4: rotated 4-bit key quantization preserves dot product and 2-bit indexer achieves 100% needle recall" {
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7007_0007);
    const rand = prng.random();

    // 1. Pre-RoPE Hadamard rotation + 4-bit quantization preserves attention score even with 20x outlier channel
    const D = 256;
    var q: [D]f32 = undefined;
    var k: [D]f32 = undefined;
    for (0..D) |i| {
        q[i] = rand.float(f32) * 2.0 - 1.0;
        k[i] = rand.float(f32) * 2.0 - 1.0;
    }
    k[17] = 25.0; // massive outlier channel (typical RoPE/LLM key outlier)
    var exact_dot: f32 = 0;
    for (0..D) |i| exact_dot += q[i] * k[i];

    var nib_raw: [D / 2]u8 = undefined;
    const meta_raw = quantize4Bit(&k, &nib_raw);
    var k_raw_dq: [D]f32 = undefined;
    dequantize4Bit(&nib_raw, meta_raw.scale, meta_raw.zp, &k_raw_dq);

    var qr = q;
    var kr = k;
    quarry_fwht_ortho_f32_inplace(&qr, D);
    quarry_fwht_ortho_f32_inplace(&kr, D);

    var nib: [D / 2]u8 = undefined;
    const meta = quantize4Bit(&kr, &nib);
    var kr_dq: [D]f32 = undefined;
    dequantize4Bit(&nib, meta.scale, meta.zp, &kr_dq);

    var mse_raw: f64 = 0;
    var mse_rot: f64 = 0;
    for (0..D) |i| {
        const er = @as(f64, k[i] - k_raw_dq[i]);
        const eh = @as(f64, kr[i] - kr_dq[i]);
        mse_raw += er * er;
        mse_rot += eh * eh;
    }
    try std.testing.expect(mse_rot * 5.0 < mse_raw); // Hadamard rotation cuts outlier MSE by >5x!

    var rot_dot: f32 = 0;
    var qn: f32 = 0;
    var kn: f32 = 0;
    for (0..D) |i| {
        rot_dot += qr[i] * kr_dq[i];
        qn += q[i] * q[i];
        kn += k[i] * k[i];
    }
    try std.testing.expect(@abs(rot_dot - exact_dot) / @sqrt(qn * kn) < 0.03);

    // 2. Needle-in-a-haystack sweep across 1,024 blocks (4,096 tokens) at 10 depths
    const n_blocks = 1024;
    var hits: usize = 0;
    for (0..10) |depth_i| {
        var idx = try SuperkeyIndexer.init(alloc, n_blocks);
        defer idx.deinit();

        const needle_pos = depth_i * 100 + 37;
        var needle: [128]f32 = undefined;
        for (&needle) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

        for (0..n_blocks) |b| {
            var blk: [128]f32 = undefined;
            if (b == needle_pos) {
                blk = needle;
            } else {
                for (&blk) |*v| v.* = (rand.float(f32) * 2.0 - 1.0) * 0.5;
            }
            try idx.appendBlock(&blk);
        }

        var top: [16]SuperkeyIndexer.ScoredBlock = undefined;
        _ = idx.selectTopK(&needle, &top);
        for (top) |s| {
            if (s.block_idx == needle_pos) {
                hits += 1;
                break;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 10), hits); // 100% recall >= 0.98 gate
}
