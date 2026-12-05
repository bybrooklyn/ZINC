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

/// 4-bit Hadamard-rotated KV cache (4x smaller than FP16) with 2-bit 4-token SuperkeyIndexer
/// for long-context Qwen4 Sparse Attention (QSA) layers.
pub const KvCacheQ4 = struct {
    max_seq: usize,
    n_kv_heads: usize,
    head_dim: usize,
    len: usize = 0,
    k_nib: []u8,   // [max_seq * n_kv_heads * (head_dim / 2)]
    v_nib: []u8,   // [max_seq * n_kv_heads * (head_dim / 2)]
    k_sc: []f16,   // [max_seq * n_kv_heads]
    k_zp: []f16,   // [max_seq * n_kv_heads]
    v_sc: []f16,   // [max_seq * n_kv_heads]
    v_zp: []f16,   // [max_seq * n_kv_heads]
    indexer: SuperkeyIndexer,
    blk_acc: [SuperkeyIndexer.dim]f32 = @splat(0.0),
    blk_cnt: usize = 0,
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, max_seq: usize, n_kv_heads: usize, head_dim: usize) !KvCacheQ4 {
        const nib_stride = (head_dim + 1) / 2;
        const total_heads = max_seq * n_kv_heads;
        const k_nib = try alloc.alloc(u8, total_heads * nib_stride);
        errdefer alloc.free(k_nib);
        const v_nib = try alloc.alloc(u8, total_heads * nib_stride);
        errdefer alloc.free(v_nib);
        const k_sc = try alloc.alloc(f16, total_heads);
        errdefer alloc.free(k_sc);
        const k_zp = try alloc.alloc(f16, total_heads);
        errdefer alloc.free(k_zp);
        const v_sc = try alloc.alloc(f16, total_heads);
        errdefer alloc.free(v_sc);
        const v_zp = try alloc.alloc(f16, total_heads);
        errdefer alloc.free(v_zp);
        const max_blocks = (max_seq + SuperkeyIndexer.block_tokens - 1) / SuperkeyIndexer.block_tokens;
        const indexer = try SuperkeyIndexer.init(alloc, @max(1, max_blocks));
        @memset(k_nib, 0);
        @memset(v_nib, 0);
        @memset(k_sc, 0);
        @memset(k_zp, 0);
        @memset(v_sc, 0);
        @memset(v_zp, 0);
        return .{
            .max_seq = max_seq,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .k_nib = k_nib,
            .v_nib = v_nib,
            .k_sc = k_sc,
            .k_zp = k_zp,
            .v_sc = v_sc,
            .v_zp = v_zp,
            .indexer = indexer,
            .allocator = alloc,
        };
    }

    pub fn deinit(self: *KvCacheQ4) void {
        self.indexer.deinit();
        self.allocator.free(self.v_zp);
        self.allocator.free(self.v_sc);
        self.allocator.free(self.k_zp);
        self.allocator.free(self.k_sc);
        self.allocator.free(self.v_nib);
        self.allocator.free(self.k_nib);
        self.* = undefined;
    }

    pub fn reset(self: *KvCacheQ4) void {
        self.len = 0;
        self.indexer.n_blocks = 0;
        @memset(&self.blk_acc, 0.0);
        self.blk_cnt = 0;
    }

    pub fn append(self: *KvCacheQ4, pos: usize, k_f32: []const f32, v_f32: []const f32) void {
        if (pos >= self.max_seq) return;
        const hd = self.head_dim;
        const nib_stride = (hd + 1) / 2;
        const use_rot = hd <= 256 and std.math.isPowerOfTwo(hd);
        var rot_buf: [256]f32 = undefined;

        for (0..self.n_kv_heads) |h| {
            const slot = pos * self.n_kv_heads + h;
            const k_src = k_f32[h * hd ..][0..hd];
            const v_src = v_f32[h * hd ..][0..hd];
            const kn = self.k_nib[slot * nib_stride ..][0..nib_stride];
            const vn = self.v_nib[slot * nib_stride ..][0..nib_stride];

            if (use_rot) {
                @memcpy(rot_buf[0..hd], k_src);
                quarry_fwht_ortho_f32_inplace(&rot_buf, hd);
                const km = quantize4Bit(rot_buf[0..hd], kn);
                self.k_sc[slot] = km.scale;
                self.k_zp[slot] = km.zp;
            } else {
                const km = quantize4Bit(k_src, kn);
                self.k_sc[slot] = km.scale;
                self.k_zp[slot] = km.zp;
            }
            const vm = quantize4Bit(v_src, vn);
            self.v_sc[slot] = vm.scale;
            self.v_zp[slot] = vm.zp;
        }

        // Accumulate 4-token block superkey into 2-bit indexer
        const copy_d = @min(hd, SuperkeyIndexer.dim);
        for (0..copy_d) |i| self.blk_acc[i] += k_f32[i] * 0.25;
        self.blk_cnt += 1;
        if (self.blk_cnt == SuperkeyIndexer.block_tokens) {
            self.indexer.appendBlock(&self.blk_acc) catch {};
            @memset(&self.blk_acc, 0.0);
            self.blk_cnt = 0;
        }
        if (pos + 1 > self.len) self.len = pos + 1;
    }

    /// Zero-allocation causal GQA over 4-bit Hadamard-rotated KV cache.
    /// When `seq_len > budget`, uses the 2-bit SuperkeyIndexer to prune to top-k blocks.
    pub fn causalGqa(
        self: *const KvCacheQ4,
        q: []const f32,
        n_q_heads: usize,
        budget: usize,
        scores_buf: []f32,
        out: []f32,
    ) void {
        const seq_len = @min(self.len, scores_buf.len);
        const hd = self.head_dim;
        if (seq_len == 0 or hd > 256) {
            @memset(out, 0.0);
            return;
        }
        const nib_stride = (hd + 1) / 2;
        const group_size = @max(1, n_q_heads / self.n_kv_heads);
        const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        const use_rot = std.math.isPowerOfTwo(hd);

        // Select active token indices (all tokens if <= budget, else top-k blocks via 2-bit indexer)
        const use_sparse = seq_len > budget and self.indexer.n_blocks > 0;
        var top_blocks: [512]SuperkeyIndexer.ScoredBlock = undefined;
        var n_sel_blocks: usize = 0;
        if (use_sparse) {
            var q_idx: [SuperkeyIndexer.dim]f32 = @splat(0.0);
            const copy_d = @min(hd, SuperkeyIndexer.dim);
            @memcpy(q_idx[0..copy_d], q[0..copy_d]);
            const k_blocks = @min(@max(1, budget / SuperkeyIndexer.block_tokens), top_blocks.len);
            n_sel_blocks = self.indexer.selectTopK(&q_idx, top_blocks[0..k_blocks]);
        }

        var q_rot: [256]f32 = undefined;
        var dq_buf: [256]f32 = undefined;

        for (0..n_q_heads) |qh| {
            const kvh = qh / group_size;
            const q_head = q[qh * hd ..][0..hd];
            const o_head = out[qh * hd ..][0..hd];
            @memcpy(q_rot[0..hd], q_head);
            if (use_rot) quarry_fwht_ortho_f32_inplace(&q_rot, hd);

            if (!use_sparse) {
                var max_s: f32 = -std.math.inf(f32);
                for (0..seq_len) |t| {
                    const slot = t * self.n_kv_heads + kvh;
                    dequantize4Bit(self.k_nib[slot * nib_stride ..][0..nib_stride], self.k_sc[slot], self.k_zp[slot], dq_buf[0..hd]);
                    var dot: f32 = 0.0;
                    for (0..hd) |j| dot += q_rot[j] * dq_buf[j];
                    const s = dot * inv_sqrt_d;
                    scores_buf[t] = s;
                    if (s > max_s) max_s = s;
                }
                var sum_e: f32 = 0.0;
                for (scores_buf[0..seq_len]) |*s| {
                    s.* = @exp(s.* - max_s);
                    sum_e += s.*;
                }
                const inv_sum = 1.0 / sum_e;
                @memset(o_head, 0.0);
                for (0..seq_len) |t| {
                    const w = scores_buf[t] * inv_sum;
                    const slot = t * self.n_kv_heads + kvh;
                    dequantize4Bit(self.v_nib[slot * nib_stride ..][0..nib_stride], self.v_sc[slot], self.v_zp[slot], dq_buf[0..hd]);
                    for (0..hd) |j| o_head[j] += w * dq_buf[j];
                }
            } else {
                var sel_toks: [2048 + 4]u32 = undefined;
                var n_toks: usize = 0;
                for (top_blocks[0..n_sel_blocks]) |sb| {
                    const base: usize = @as(usize, sb.block_idx) * SuperkeyIndexer.block_tokens;
                    for (0..SuperkeyIndexer.block_tokens) |off| {
                        const t = base + off;
                        if (t < seq_len and n_toks < sel_toks.len) {
                            sel_toks[n_toks] = @intCast(t);
                            n_toks += 1;
                        }
                    }
                }
                // Always include the latest incomplete tail tokens
                const tail_start = self.indexer.n_blocks * SuperkeyIndexer.block_tokens;
                var tt = tail_start;
                while (tt < seq_len and n_toks < sel_toks.len) : (tt += 1) {
                    sel_toks[n_toks] = @intCast(tt);
                    n_toks += 1;
                }

                var max_s: f32 = -std.math.inf(f32);
                for (0..n_toks) |si| {
                    const t: usize = sel_toks[si];
                    const slot = t * self.n_kv_heads + kvh;
                    dequantize4Bit(self.k_nib[slot * nib_stride ..][0..nib_stride], self.k_sc[slot], self.k_zp[slot], dq_buf[0..hd]);
                    var dot: f32 = 0.0;
                    for (0..hd) |j| dot += q_rot[j] * dq_buf[j];
                    const s = dot * inv_sqrt_d;
                    scores_buf[si] = s;
                    if (s > max_s) max_s = s;
                }
                var sum_e: f32 = 0.0;
                for (scores_buf[0..n_toks]) |*s| {
                    s.* = @exp(s.* - max_s);
                    sum_e += s.*;
                }
                const inv_sum = 1.0 / sum_e;
                @memset(o_head, 0.0);
                for (0..n_toks) |si| {
                    const t: usize = sel_toks[si];
                    const w = scores_buf[si] * inv_sum;
                    const slot = t * self.n_kv_heads + kvh;
                    dequantize4Bit(self.v_nib[slot * nib_stride ..][0..nib_stride], self.v_sc[slot], self.v_zp[slot], dq_buf[0..hd]);
                    for (0..hd) |j| o_head[j] += w * dq_buf[j];
                }
            }
        }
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
