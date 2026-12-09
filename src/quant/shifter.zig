//! SQx-GyAmSn fake quantization: Shifter Quantization: Compact Representations for Native
//! Integer Computation (Yufeng Huang, arXiv:2611.33080). Format and fit follow the
//! Apache-2.0 reference at https://github.com/yufenghuang/shifter:
//!   components/shifter-quant/docs/numerical-contract.md  (descriptor, block, H512, drop rule)
//!   components/shifter-quant/python/shifter_quant/quantization.py  (quantize: BF16 row scale
//!     search over 13 candidates, per-group state search, channel-scale refinement)
//!   components/shifter-quant/python/shifter_quant/format.py  (SHQ_AUTO_DROP)
//!   components/shifter-quant/tests/fixtures/codec_blocks.txt  (sq4-g8-a1s1-v1 block fixture)
//! Element: signed 4-bit base q in [-8, 7]. Group of 8 weights shares an m-bit append a and an
//! n-bit shift selector s, state = a + 2^m s. Operand p = floor((2^m q + a) 2^s / 2^d) with
//! d = max(0, 4 + m + (2^n - 1) - 8). A BF16 scale per row (and per input channel after
//! refinement) gives W ~= p * row_scale * channel_scale. H512 rotation: z = H D x per 512 block.
//! Not reproduced: the reference draws signs with numpy Philox; here they come from Xoshiro.
const std = @import("std");
const safetensors = @import("../pack/safetensors.zig");

pub const base_bits = 4;
pub const group = 8;
/// The contract's block size B = max(32, y); K must be divisible by it (no tail padding).
pub const block_elements = 32;
pub const hadamard = 512;
const hadamard_norm: f32 = 0.04419417382415922;

pub const Format = struct {
    append_bits: u3,
    shift_bits: u2,

    /// Repo preset sq4-g8-a1s1-v1: 4 + (1 + 1) / 8 = 4.25 bits per weight.
    pub const sq4_g8a1s1: Format = .{ .append_bits = 1, .shift_bits = 1 };
    /// SQ4-G8A2S2 as drawn in the paper (Figure 1, table rows): 4 + (2 + 2) / 8 = 4.5 bits per weight.
    pub const sq4_g8a2s2: Format = .{ .append_bits = 2, .shift_bits = 2 };

    pub fn stateBits(f: Format) u8 {
        return @as(u8, f.append_bits) + f.shift_bits;
    }

    pub fn stateCount(f: Format) usize {
        return @as(usize, 1) << @intCast(f.stateBits());
    }

    pub fn drop(f: Format) u8 {
        const v = @as(i32, base_bits) + @as(i32, f.append_bits) + (@as(i32, 1) << f.shift_bits) - 1 - 8;
        return @intCast(@max(0, v));
    }

    pub fn bitsPerWeight(f: Format) f64 {
        return base_bits + @as(f64, @floatFromInt(f.stateBits())) / group;
    }

    /// Operand for base code q (signed 4-bit) and group state.
    pub fn operand(f: Format, q: i32, state: usize) i32 {
        const a: i32 = @intCast(state & ((@as(usize, 1) << f.append_bits) - 1));
        const s: u5 = @intCast(state >> f.append_bits);
        const raw = (q * (@as(i32, 1) << f.append_bits) + a) * (@as(i32, 1) << s);
        return @divFloor(raw, @as(i32, 1) << @intCast(f.drop()));
    }
};

/// Signed 4-bit base code for index k in 0..16 (k = 0 is -8).
fn codeAt(k: usize) i32 {
    return @as(i32, @intCast(k)) - 8;
}

/// Operands for one state over base codes -8..7, with duplicates removed (first code kept).
/// Operands are nondecreasing in q, so the table is sorted.
const Table = struct {
    vals: [16]i32 = undefined,
    len: usize = 0,

    fn build(f: Format, state: usize) Table {
        var t: Table = .{};
        for (0..16) |k| {
            const v = f.operand(codeAt(k), state);
            if (t.len == 0 or t.vals[t.len - 1] != v) {
                t.vals[t.len] = v;
                t.len += 1;
            }
        }
        return t;
    }

    /// Index of the nearest operand to z, ties to the lower one (as the reference's searchsorted).
    fn nearest(t: *const Table, z: f32) usize {
        var lo: usize = 0;
        var hi: usize = t.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (@as(f32, @floatFromInt(t.vals[mid])) < z) lo = mid + 1 else hi = mid;
        }
        const right = @min(lo, t.len - 1);
        const left = if (right > 0) right - 1 else 0;
        const zl = @abs(z - @as(f32, @floatFromInt(t.vals[left])));
        const zr = @abs(z - @as(f32, @floatFromInt(t.vals[right])));
        return if (zl <= zr) left else right;
    }
};

/// Largest |operand| over all states: the reference's `extent`.
fn extent(f: Format) f32 {
    var m: i32 = 0;
    for (0..f.stateCount()) |s| for (0..16) |k| {
        m = @max(m, @as(i32, @intCast(@abs(f.operand(codeAt(k), s)))));
    };
    return @floatFromInt(m);
}

/// A format with its operand tables built. Allocation-free, so `comptime` works and a
/// row can be fitted without scratch from the heap.
pub const Fit = struct {
    format: Format,
    tabs: [16]Table,
    ext: f32,

    pub fn init(f: Format) Fit {
        @setEvalBranchQuota(20000);
        var fit: Fit = .{ .format = f, .tabs = undefined, .ext = extent(f) };
        for (0..f.stateCount()) |s| fit.tabs[s] = Table.build(f, s);
        return fit;
    }

    /// Fit one row with channel scales ci (use all ones for no channel scale). cand is scratch
    /// of the row length. out gets operand * BF16 row scale, the reconstruction before ci.
    pub fn row(self: *const Fit, target: []const f32, ci: []const f32, cand: []f32, out: []f32) void {
        fitRow(self.tabs[0..self.format.stateCount()], self.ext, target, ci, cand, out);
    }
};

/// BF16 round to nearest even, returned as f32 (the reference's bf16_words + expand_bf16).
pub fn bf16Round(v: f32) f32 {
    return safetensors.bf16ToF32(safetensors.f32ToBf16(v));
}

/// Fit one row. target and ci have K entries; p_out gets operand * row scale (no channel
/// scale). The row scale is the best of 13 candidates peak * (1 - 0.04 c) / extent, and each
/// group of 8 takes the state with least squared error.
fn fitRow(tabs: []const Table, ext: f32, target: []const f32, ci: []const f32, cand: []f32, p_out: []f32) void {
    var all_zero = true;
    var peak: f32 = 1e-30;
    for (target, ci) |v, c| {
        if (v != 0) all_zero = false;
        peak = @max(peak, @abs(v / c));
    }
    if (all_zero) {
        @memset(p_out, 0);
        return;
    }
    var best_loss: f64 = std.math.inf(f64);
    for (0..13) |c| {
        const frac: f32 = 1.0 - 0.04 * @as(f32, @floatFromInt(c));
        const scale = bf16Round(@max(peak * (frac / ext), 1e-30));
        var row_loss: f64 = 0;
        var g: usize = 0;
        while (g < target.len) : (g += group) {
            var best_g: f64 = std.math.inf(f64);
            var seg: [group]f32 = undefined;
            for (tabs) |*t| {
                var loss: f64 = 0;
                var cur: [group]f32 = undefined;
                for (0..group) |j| {
                    const i = g + j;
                    const z = (target[i] / ci[i]) / scale;
                    const k = t.nearest(z);
                    const p = @as(f32, @floatFromInt(t.vals[k])) * scale;
                    const err: f64 = target[i] - p * ci[i];
                    loss += err * err;
                    cur[j] = p;
                }
                if (loss < best_g) {
                    best_g = loss;
                    seg = cur;
                }
            }
            @memcpy(cand[g..][0..group], &seg);
            row_loss += best_g;
        }
        if (row_loss < best_loss) {
            best_loss = row_loss;
            @memcpy(p_out, cand);
        }
    }
}

/// Orthonormal Sylvester Hadamard on each 512 block, in place. Self-inverse.
fn fwht(x: []f32) void {
    var start: usize = 0;
    while (start < x.len) : (start += hadamard) {
        const b = x[start..][0..hadamard];
        var stride: usize = 1;
        while (stride < hadamard) : (stride *= 2) {
            var i: usize = 0;
            while (i < hadamard) : (i += 2 * stride) {
                for (i..i + stride) |j| {
                    const a = b[j];
                    const c = b[j + stride];
                    b[j] = a + c;
                    b[j + stride] = a - c;
                }
            }
        }
        for (b) |*v| v.* *= hadamard_norm;
    }
}

pub const Options = struct {
    /// Rotate each row by z = H D x (requires cols % 512 == 0).
    rotate: bool = false,
    /// Channel-scale refinement rounds (the reference default is 4). 0 keeps channel scales at 1.
    iterations: usize = 0,
    seed: u64 = 1,
};

pub const Error = error{ ColsNotBlockAligned, RotationNeedsMultipleOf512, OutOfMemory };

/// Fake-quantize a rows x cols f32 matrix (row-major) into out, in the original basis.
pub fn fakeQuant(gpa: std.mem.Allocator, f: Format, w: []const f32, rows: usize, cols: usize, opts: Options, out: []f32) Error!void {
    if (cols % block_elements != 0) return error.ColsNotBlockAligned;
    if (opts.rotate and cols % hadamard != 0) return error.RotationNeedsMultipleOf512;
    std.debug.assert(w.len == rows * cols and out.len == rows * cols);
    const n = rows * cols;

    const target = try gpa.alloc(f32, n);
    defer gpa.free(target);
    @memcpy(target, w);
    const signs = try gpa.alloc(f32, cols);
    defer gpa.free(signs);
    if (opts.rotate) {
        var prng = std.Random.DefaultPrng.init(opts.seed);
        for (signs) |*s| s.* = if (prng.random().boolean()) 1 else -1;
        for (0..rows) |r| {
            const row = target[r * cols ..][0..cols];
            for (row, signs) |*v, s| v.* *= s;
            fwht(row);
        }
    }

    const fit = Fit.init(f);
    const tabs = fit.tabs[0..f.stateCount()];
    const ext = fit.ext;

    const ci = try gpa.alloc(f32, cols);
    defer gpa.free(ci);
    @memset(ci, 1);
    const p = try gpa.alloc(f32, n);
    defer gpa.free(p);
    const cand = try gpa.alloc(f32, cols);
    defer gpa.free(cand);
    const best = try gpa.alloc(f32, n);
    defer gpa.free(best);
    const num = try gpa.alloc(f64, cols);
    defer gpa.free(num);
    const den = try gpa.alloc(f64, cols);
    defer gpa.free(den);
    const logs = try gpa.alloc(f64, cols);
    defer gpa.free(logs);
    const scratch = try gpa.alloc(f64, cols);
    defer gpa.free(scratch);

    var best_loss: f64 = std.math.inf(f64);
    var it: usize = 0;
    while (true) : (it += 1) {
        for (0..rows) |r| {
            const i = r * cols;
            fitRow(tabs, ext, target[i..][0..cols], ci, cand, p[i..][0..cols]);
        }
        var loss: f64 = 0;
        for (0..rows) |r| for (0..cols) |j| {
            const i = r * cols + j;
            const d: f64 = target[i] - p[i] * ci[j];
            loss += d * d;
        };
        if (loss < best_loss) {
            best_loss = loss;
            for (0..rows) |r| for (0..cols) |j| {
                const i = r * cols + j;
                best[i] = p[i] * ci[j];
            };
        }
        if (it == opts.iterations) break;

        @memset(num, 0);
        @memset(den, 0);
        for (0..rows) |r| for (0..cols) |j| {
            const i = r * cols + j;
            num[j] += @as(f64, target[i]) * p[i];
            den[j] += @as(f64, p[i]) * p[i];
        };
        for (logs, num, den) |*l, nu, de| {
            const upd = @max(nu / @max(de, 1e-30), 1e-30);
            l.* = @log2(upd);
        }
        const med = median(logs, scratch);
        for (ci, logs) |*c, l| {
            c.* = bf16Round(@floatCast(std.math.clamp(@exp2(l - med), 0.25, 4)));
        }
    }

    @memcpy(out, best);
    if (opts.rotate) {
        for (0..rows) |r| {
            const row = out[r * cols ..][0..cols];
            fwht(row);
            for (row, signs) |*v, s| v.* *= s;
        }
    }
}

/// Median as numpy computes it: mean of the two middle values for even length.
fn median(values: []const f64, scratch: []f64) f64 {
    @memcpy(scratch, values);
    std.mem.sort(f64, scratch, {}, std.sort.asc(f64));
    const n = scratch.len;
    return if (n % 2 == 1) scratch[n / 2] else 0.5 * (scratch[n / 2 - 1] + scratch[n / 2]);
}

test "shifter operands: sq4-g8-a1s1 and paper SQ4-G8A2S2 stay in INT8" {
    const t = std.testing;
    const a1 = Format.sq4_g8a1s1;
    try t.expectEqual(@as(u8, 0), a1.drop());
    try t.expectEqual(@as(i32, -32), a1.operand(-8, 2));
    try t.expectEqual(@as(i32, 30), a1.operand(7, 3));
    try t.expectEqual(@as(f64, 4.25), a1.bitsPerWeight());
    const a2 = Format.sq4_g8a2s2;
    try t.expectEqual(@as(u8, 1), a2.drop());
    try t.expectEqual(@as(i32, -128), a2.operand(-8, 12));
    try t.expectEqual(@as(i32, 124), a2.operand(7, 15));
    try t.expectEqual(@as(f64, 4.5), a2.bitsPerWeight());
    for ([_]Format{ a1, a2 }) |f| for (0..f.stateCount()) |s| for (0..16) |k| {
        const v = f.operand(codeAt(k), s);
        try t.expect(v >= -128 and v <= 127);
    };
}

test "shifter decodes the sq4-g8-a1s1-v1 fixture block bit-exactly" {
    // components/shifter-quant/tests/fixtures/codec_blocks.txt, sq4-g8-a1s1-v1:
    // 16 code bytes (low nibble first) then one state byte (group g in bits 2g..2g+1).
    const t = std.testing;
    const codes_hex = [16]u8{ 0x98, 0xba, 0xdc, 0xfe, 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0x10, 0x32, 0x54, 0x76 };
    const state_byte: u8 = 0xe4;
    const f = Format.sq4_g8a1s1;
    var got: [32]i32 = undefined;
    for (0..32) |i| {
        const nib: u4 = @truncate(codes_hex[i / 2] >> @intCast(4 * (i & 1)));
        const q: i32 = if (nib >= 8) @as(i32, nib) - 16 else nib;
        const state: usize = (state_byte >> @intCast(2 * (i / 8))) & 3;
        got[i] = f.operand(q, state);
    }
    const want = [32]i32{
        -16, -14, -12, -10, -8,  -6,  -4, -2, 1, 3, 5,  7,  9,  11, 13, 15,
        -32, -28, -24, -20, -16, -12, -8, -4, 2, 6, 10, 14, 18, 22, 26, 30,
    };
    try t.expectEqualSlices(i32, &want, &got);
}

test "shifter represents its own operands exactly" {
    const t = std.testing;
    const gpa = t.allocator;
    const f = Format.sq4_g8a1s1;
    const s0: f32 = 1.0 / 16.0;
    var w: [2 * 32]f32 = undefined;
    for (0..2) |r| for (0..32) |i| {
        const g = i / 8;
        const q: i32 = @intCast((i * 5 + r * 3) % 16);
        const q_signed = q - 8;
        w[r * 32 + i] = @as(f32, @floatFromInt(f.operand(q_signed, g))) * s0;
    };
    for (0..2) |r| w[r * 32 + 16] = -32 * s0;
    var out: [2 * 32]f32 = undefined;
    try fakeQuant(gpa, f, &w, 2, 32, .{}, &out);
    try t.expectEqualSlices(f32, &w, &out);
}

test "shifter paper Figure 1 operand: SQ4-G8A2S2, q=-3, state 11 gives -18" {
    const t = std.testing;
    try t.expectEqual(@as(i32, -18), Format.sq4_g8a2s2.operand(-3, 11));
}

test "shifter represents SQ4-G8A2S2 operands exactly, including -128" {
    const t = std.testing;
    const f = Format.sq4_g8a2s2;
    const s0: f32 = 1.0 / 16.0;
    // Groups use states 12 (a=0, s=3), 0, 5 and 15; element 0 is q=-8 in state 12, i.e. -128.
    const states = [4]usize{ 12, 0, 5, 15 };
    var w: [32]f32 = undefined;
    for (0..32) |i| {
        const q: i32 = @as(i32, @intCast((i * 7) % 16)) - 8;
        w[i] = @as(f32, @floatFromInt(f.operand(q, states[i / 8]))) * s0;
    }
    w[0] = -128 * s0;
    var out: [32]f32 = undefined;
    try fakeQuant(t.allocator, f, &w, 1, 32, .{}, &out);
    try t.expectEqualSlices(f32, &w, &out);
}

test "shifter Fit builds at comptime and matches the runtime extent" {
    const t = std.testing;
    const fit = comptime Fit.init(Format.sq4_g8a1s1);
    try t.expectEqual(@as(f32, 32), fit.ext);
    try t.expectEqual(@as(f32, 128), (comptime Fit.init(Format.sq4_g8a2s2)).ext);
}

test "shifter channel-scale refinement never raises the fit error" {
    const t = std.testing;
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(3);
    const rows = 16;
    const cols = 512;
    var w: [rows * cols]f32 = undefined;
    for (&w) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.05);
    var out0: [rows * cols]f32 = undefined;
    var out4: [rows * cols]f32 = undefined;
    try fakeQuant(gpa, Format.sq4_g8a1s1, &w, rows, cols, .{ .rotate = true, .iterations = 0 }, &out0);
    try fakeQuant(gpa, Format.sq4_g8a1s1, &w, rows, cols, .{ .rotate = true, .iterations = 4 }, &out4);
    const e0 = relErr(&w, &out0);
    const e4 = relErr(&w, &out4);
    try t.expect(e4 <= e0 + 1e-6);
    try t.expect(e4 < 0.2);
}

test "shifter rotated and plain fits stay within the error bound" {
    const t = std.testing;
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(9);
    var w: [4 * 512]f32 = undefined;
    for (&w) |*v| v.* = @floatCast(prng.random().floatNorm(f64));
    var out: [4 * 512]f32 = undefined;
    try fakeQuant(gpa, Format.sq4_g8a2s2, &w, 4, 512, .{ .rotate = true }, &out);
    try t.expect(relErr(&w, &out) < 0.2);
    var rot_free: [4 * 512]f32 = undefined;
    try fakeQuant(gpa, Format.sq4_g8a2s2, &w, 4, 512, .{}, &rot_free);
    try t.expect(relErr(&w, &rot_free) < 0.2);
}

test "shifter rejects unsupported shapes" {
    const t = std.testing;
    var w: [2 * 40]f32 = @splat(1);
    var out: [2 * 40]f32 = undefined;
    try t.expectError(error.ColsNotBlockAligned, fakeQuant(t.allocator, Format.sq4_g8a1s1, &w, 2, 40, .{}, &out));
    var w64: [2 * 64]f32 = @splat(1);
    var out64: [2 * 64]f32 = undefined;
    try t.expectError(error.RotationNeedsMultipleOf512, fakeQuant(t.allocator, Format.sq4_g8a1s1, &w64, 2, 64, .{ .rotate = true }, &out64));
}

fn relErr(w: []const f32, out: []const f32) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (w, out) |a, b| {
        const d = @as(f64, a) - b;
        num += d * d;
        den += @as(f64, a) * a;
    }
    return @sqrt(num / den);
}

test "shifter bf16Round keeps NaN a NaN with its sign" {
    const nan_bits = [_]u32{ 0xFFFF8000, 0xFFFFFFFF, 0x7F800001 };
    for (nan_bits) |bits| {
        const r = bf16Round(@bitCast(bits));
        try std.testing.expect(std.math.isNan(r));
        try std.testing.expectEqual(bits >> 31, @as(u32, @bitCast(r)) >> 31);
    }
}
