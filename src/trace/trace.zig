const std = @import("std");
const expert_cache = @import("../sched/expert_cache.zig");

pub const magic = "QTR1".*;
pub const version: u16 = 1;

/// Exact 80-byte .qtrace v1 header (docs/14 §1).
pub const Header = extern struct {
    magic: [4]u8,
    version: u16,
    header_len: u16,
    flags: u32,
    layer_count: u32,
    experts_per_layer: u32,
    top_k: u32,
    token_count: u64,
    record_bytes: u64,
    model_hash: [16]u8,
    corpus_hash: [16]u8,
    header_crc32c: u32,
    reserved: u32,
};

/// Exact 328-byte Type-A decode record (40 layers x 8 expert ids as u8).
pub const RecordA = extern struct {
    token_id: u32,
    flags: u32,
    experts: [40][8]u8,
};

comptime {
    std.debug.assert(@sizeOf(Header) == 80);
    std.debug.assert(@sizeOf(RecordA) == 328);
}

pub fn computeHeaderCrc(hdr: *const Header) u32 {
    const bytes = std.mem.asBytes(hdr);
    return std.hash.crc.@"CRC-32/ISCSI".hash(bytes[0..72]);
}

pub fn encodeTraceA(alloc: std.mem.Allocator, model_hash: [16]u8, corpus_hash: [16]u8, records: []const RecordA) ![]u8 {
    const total = @sizeOf(Header) + records.len * @sizeOf(RecordA);
    const buf = try alloc.alloc(u8, total);
    var hdr = Header{
        .magic = magic,
        .version = version,
        .header_len = @sizeOf(Header),
        .flags = 0,
        .layer_count = 40,
        .experts_per_layer = 256,
        .top_k = 8,
        .token_count = records.len,
        .record_bytes = @sizeOf(RecordA),
        .model_hash = model_hash,
        .corpus_hash = corpus_hash,
        .header_crc32c = 0,
        .reserved = 0,
    };
    hdr.header_crc32c = computeHeaderCrc(&hdr);
    @memcpy(buf[0..@sizeOf(Header)], std.mem.asBytes(&hdr));
    if (records.len > 0) {
        @memcpy(buf[@sizeOf(Header)..], std.mem.sliceAsBytes(records));
    }
    return buf;
}

pub const ReplayReport = struct {
    tokens: u64,
    hit_rate: f64,
    min_layer_hit: f64,
    demand_bytes: u64,
    bytes_saved: u64,
    evictions_before_reuse: u64,
};

pub fn replayTraceA(
    alloc: std.mem.Allocator,
    trace_bytes: []const u8,
    slots_per_layer: usize,
    admission: expert_cache.Admission,
    expert_bytes: u64,
) !ReplayReport {
    if (trace_bytes.len < @sizeOf(Header)) return error.InvalidTrace;
    var hdr: Header = undefined;
    @memcpy(std.mem.asBytes(&hdr), trace_bytes[0..@sizeOf(Header)]);
    if (!std.mem.eql(u8, &hdr.magic, &magic) or hdr.version != version or hdr.header_len != @sizeOf(Header)) {
        return error.InvalidTrace;
    }
    if (hdr.header_crc32c != computeHeaderCrc(&hdr)) return error.ChecksumMismatch;
    if (hdr.record_bytes != @sizeOf(RecordA)) return error.UnsupportedRecord;
    const body_len = std.math.mul(u64, hdr.token_count, @sizeOf(RecordA)) catch return error.InvalidTrace;
    const expected_len = std.math.add(u64, @sizeOf(Header), body_len) catch return error.InvalidTrace;
    if (@as(u64, trace_bytes.len) != expected_len) return error.InvalidTrace;

    var cache = try expert_cache.ExpertCache.init(alloc, 40, slots_per_layer, admission);
    defer cache.deinit();

    var demand: u64 = 0;
    var total_bytes: u64 = 0;
    const recs = std.mem.bytesAsSlice(RecordA, trace_bytes[@sizeOf(Header)..]);
    for (recs) |*rec| {
        for (0..40) |l| {
            for (0..8) |k| {
                total_bytes += expert_bytes;
                if (!cache.access(l, rec.experts[l][k])) {
                    demand += expert_bytes;
                }
            }
        }
    }

    var ebr: u64 = 0;
    for (cache.stats) |s| ebr += s.evictions_before_reuse;

    return .{
        .tokens = hdr.token_count,
        .hit_rate = cache.aggregateHitRate(),
        .min_layer_hit = cache.minLayerHitRate(),
        .demand_bytes = demand,
        .bytes_saved = total_bytes - demand,
        .evictions_before_reuse = ebr,
    };
}

test "M6 .qtrace: 80B header + 328B record round-trip and skewed-routing replay" {
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x74AC_E001);
    const rand = prng.random();

    const n_toks = 256;
    const recs = try alloc.alloc(RecordA, n_toks);
    defer alloc.free(recs);

    // Skewed coding-session routing: 75% from hot set [0..31], 25% uniform tail [32..255]
    for (recs, 0..) |*r, t| {
        r.token_id = @intCast(t);
        r.flags = 0;
        for (0..40) |l| {
            for (0..8) |k| {
                r.experts[l][k] = if (rand.intRangeLessThan(u8, 0, 100) < 75)
                    @intCast(rand.intRangeLessThan(u8, 0, 32))
                else
                    rand.intRangeAtMost(u8, 32, 255);
            }
        }
    }

    const bytes = try encodeTraceA(alloc, @splat(0xAA), @splat(0xBB), recs);
    defer alloc.free(bytes);

    const rep = try replayTraceA(alloc, bytes, 40, .lru, 1_442_840);
    try std.testing.expectEqual(@as(u64, n_toks), rep.tokens);
    try std.testing.expect(rep.hit_rate > 0.55);
    try std.testing.expect(rep.min_layer_hit > 0.40);
    try std.testing.expect(rep.bytes_saved > 0);
}

test "trace: a token count that overflows the length arithmetic is InvalidTrace" {
    const alloc = std.testing.allocator;
    const bytes = try encodeTraceA(alloc, @splat(0), @splat(0), &[_]RecordA{});
    defer alloc.free(bytes);

    // Header-only buffer whose token_count * sizeof(RecordA) overflows u64,
    // with a CRC that is valid for the forged field.
    var hdr: Header = undefined;
    @memcpy(std.mem.asBytes(&hdr), bytes[0..@sizeOf(Header)]);
    hdr.token_count = 1 << 57;
    hdr.header_crc32c = computeHeaderCrc(&hdr);
    @memcpy(bytes[0..@sizeOf(Header)], std.mem.asBytes(&hdr));

    try std.testing.expectError(error.InvalidTrace, replayTraceA(alloc, bytes, 4, .lru, 1));
}
