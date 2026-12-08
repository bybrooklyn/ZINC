//! Expert rows for the VRAM cache, 8 output bytes at a time: per 16 weights, byte b holds
//! weight b low and weight 8 + b high, then the row's f16 scales, zero padded. Same bytes as
//! unpacking codes with bpx.bp3Row / q4Row and packing them one by one (~7x slower).
const std = @import("std");
const bpx = @import("bpx.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");

const G = 128;

/// spread[p]: byte b is bit b of p.
const spread: [256]u64 = blk: {
    @setEvalBranchQuota(10000);
    var t: [256]u64 = undefined;
    for (0..256) |p| {
        var v: u64 = 0;
        for (0..8) |b| v |= @as(u64, (p >> b) & 1) << (8 * b);
        t[p] = v;
    }
    break :blk t;
};

/// The 8 codes (one a byte) of 8 weights of a bp3 row: bit planes p[0], p[4], p[8].
inline fn bp3Codes(sub: [*]const u8) u64 {
    return spread[sub[0]] | spread[sub[4]] << 1 | spread[sub[8]] << 2;
}

/// The 8 codes of 8 weights of a q4 row: 4 bytes of nibbles, low first.
inline fn q4Codes(p: [*]const u8) u64 {
    var z: u64 = std.mem.readInt(u32, p[0..4], .little);
    z = (z | z << 16) & 0x0000FFFF0000FFFF;
    z = (z | z << 8) & 0x00FF00FF00FF00FF;
    const m: u64 = 0x0F0F0F0F0F0F0F0F;
    return (z & m) | ((z >> 4) & m) << 8;
}

/// nrows rows of a tcq3 matrix (tiles, kernel-order scales) as the cache's tcq3 rows: per
/// 8-weight step a u32 of the step's byte before the row's 3 bytes, then those 3 (k_xc_mv
/// reads weight j's state at bits 3j + 3); then the f16 scales, zero padded. Same size as
/// the 4-bit rows. Returns the bytes written.
pub fn tcqRows(tiles: [*]const u8, scales: [*]const u16, nrows: usize, cols: usize, out: []u8) usize {
    const rb = rowBytes(cols);
    const ng = cols / G;
    for (0..nrows) |r| {
        const row = out[r * rb ..][0..rb];
        @memset(row, 0);
        const rr = r % 8;
        for (0..ng) |g| {
            const t = tiles + ((r / 8) * ng + g) * 384;
            for (0..16) |s| {
                const st = t + s * 24;
                row[g * 64 + s * 4 ..][0..4].* = .{ st[(3 * rr + 23) % 24], st[3 * rr], st[3 * rr + 1], st[3 * rr + 2] };
            }
            std.mem.writeInt(u16, row[cols / 2 + 2 * g ..][0..2], scales[((r / 8) * ng + g) * 8 + rr], .little);
        }
    }
    return nrows * rb;
}

/// Row bytes: codes, then the f16 scales, padded to 8 (the kernel reads codes as uint2).
pub fn rowBytes(cols: usize) usize {
    return std.mem.alignForward(usize, cols / 2 + cols / G * 2, 8);
}

/// nrows rows of m (a bp3.Bp3Matrix or q4.Q4Matrix) into out; returns the bytes written.
pub fn rows(m: anytype, nrows: usize, cols: usize, out: []u8) usize {
    const is_bp3 = @hasField(@TypeOf(m.*), "planes");
    const rb = rowBytes(cols);
    const ng = cols / G;
    for (0..nrows) |r| {
        const row = out[r * rb ..][0..rb];
        const rr = r % 8;
        for (0..ng) |g| {
            for (0..8) |j| { // steps 2j and 2j + 1: 16 weights
                const s = 2 * j;
                const a, const b = if (is_bp3) blk: {
                    const t = m.planes + ((r / 8) * ng + g) * bp3.tile_bytes + (rr >> 2) * 12 + (rr & 3);
                    break :blk .{ bp3Codes(t + s * 24), bp3Codes(t + (s + 1) * 24) };
                } else blk: {
                    const t = m.nibbles + ((r / 8) * ng + g) * q4.tile_bytes + rr * 4;
                    break :blk .{ q4Codes(t + s * 32), q4Codes(t + (s + 1) * 32) };
                };
                std.mem.writeInt(u64, row[g * 64 + j * 8 ..][0..8], a | b << 4, .little);
            }
            std.mem.writeInt(u16, row[cols / 2 + 2 * g ..][0..2], bpx.scaleAt(m.scales_f16, r, g, ng), .little);
        }
        @memset(row[cols / 2 + 2 * ng ..], 0);
    }
    return nrows * rb;
}

/// The one-weight-at-a-time packing, for the test.
fn rowsRef(m: anytype, nrows: usize, cols: usize, out: []u8) void {
    const rb = rowBytes(cols);
    var codes: [4096]u8 = undefined;
    for (0..nrows) |r| {
        if (@hasField(@TypeOf(m.*), "planes")) bpx.bp3Row(m, r, codes[0..cols]) else bpx.q4Row(m, r, codes[0..cols]);
        const row = out[r * rb ..][0..rb];
        @memset(row, 0);
        for (0..cols / 16) |j| {
            for (0..8) |b| row[j * 8 + b] = codes[16 * j + b] | (codes[16 * j + 8 + b] << 4);
        }
        for (0..cols / G) |g| std.mem.writeInt(u16, row[cols / 2 + 2 * g ..][0..2], bpx.scaleAt(m.scales_f16, r, g, cols / G), .little);
    }
}

test "fast rows are byte for byte the reference packing" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(4);
    const rnd = prng.random();
    for ([_][2]usize{ .{ 16, 256 }, .{ 24, 384 }, .{ 8, 128 } }) |rc| {
        const R = rc[0];
        const C = rc[1];
        const planes = try a.alloc(u8, R / 8 * (C / G) * bp3.tile_bytes + 4);
        defer a.free(planes);
        const nib = try a.alloc(u8, R / 8 * (C / G) * q4.tile_bytes);
        defer a.free(nib);
        const sc = try a.alloc(u16, R * (C / G));
        defer a.free(sc);
        rnd.bytes(planes);
        rnd.bytes(nib);
        rnd.bytes(std.mem.sliceAsBytes(sc));
        const m3: bp3.Bp3Matrix = .{ .rows = R, .cols = C, .n_groups = C / G, .n_row_tiles = R / 8, .planes = planes.ptr, .scales_f16 = sc.ptr, .zeros_f16 = null };
        const m4: q4.Q4Matrix = .{ .rows = R, .cols = C, .n_groups = C / G, .n_row_tiles = R / 8, .nibbles = nib.ptr, .scales_f16 = sc.ptr, .zeros_f16 = null };
        const got = try a.alloc(u8, R * rowBytes(C));
        defer a.free(got);
        const want = try a.alloc(u8, R * rowBytes(C));
        defer a.free(want);
        @memset(got, 0xAA); // pad bytes must be written too
        _ = rows(&m3, R, C, got);
        rowsRef(&m3, R, C, want);
        try std.testing.expectEqualSlices(u8, want, got);
        @memset(got, 0xAA);
        _ = rows(&m4, R, C, got);
        rowsRef(&m4, R, C, want);
        try std.testing.expectEqualSlices(u8, want, got);
    }
}
