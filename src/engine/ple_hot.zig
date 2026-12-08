//! Hot PLE rows: those a text reads most, kept exact (BF16) beside a q8 table.
const std = @import("std");
const ple = @import("ple.zig");
const Config = @import("config.zig").Config;

/// Up to `max` rows `tokens` read (most read first, ties by id), sorted by id.
pub fn pick(gpa: std.mem.Allocator, c: *const Config, p: *const ple.Ple, tokens: []const u32, max: usize) ![]u32 {
    var counts: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    defer counts.deinit(gpa);
    var hist: [ple.max_hist]u32 = @splat(c.eos_token_id); // as a new sequence starts
    const h = hist[0 .. c.ngram_size - 1];
    for (tokens) |t| {
        var it = ple.RowIds.init(c, p, h, t);
        while (it.next()) |r| {
            const e = try counts.getOrPut(gpa, @intCast(r));
            e.value_ptr.* = if (e.found_existing) e.value_ptr.* + 1 else 1;
        }
        ple.push(h, t);
    }
    const Hit = struct { id: u32, n: u32 };
    const all = try gpa.alloc(Hit, counts.count());
    defer gpa.free(all);
    var kv = counts.iterator();
    var i: usize = 0;
    while (kv.next()) |e| : (i += 1) all[i] = .{ .id = e.key_ptr.*, .n = e.value_ptr.* };
    std.mem.sort(Hit, all, {}, struct {
        fn lt(_: void, a: Hit, b: Hit) bool {
            return a.n > b.n or (a.n == b.n and a.id < b.id);
        }
    }.lt);
    const ids = try gpa.alloc(u32, @min(max, all.len));
    for (ids, all[0..ids.len]) |*d, e| d.* = e.id;
    std.mem.sort(u32, ids, {}, std.sort.asc(u32));
    return ids;
}

/// The index of the first id >= r in `hot` (sorted).
pub fn lowerBound(hot: []const u32, r: usize) usize {
    return std.sort.lowerBound(u32, hot, r, struct {
        fn cmp(key: usize, x: u32) std.math.Order {
            return std.math.order(key, x);
        }
    }.cmp);
}

/// Identifies a hot list (a file's header keeps it).
pub fn hash(hot: []const u32) u64 {
    return hashBytes(std.mem.sliceAsBytes(hot));
}

/// hash of the ids as stored (u32 little-endian, as a package's hot_ids).
pub fn hashBytes(ids: []const u8) u64 {
    return if (ids.len == 0) 0 else std.hash.Wyhash.hash(0x686f74, ids);
}
