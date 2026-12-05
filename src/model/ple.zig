const std = @import("std");

/// Layer-2 Engram / PLE (Per-Layer N-gram Embedding) lookup table.
/// Qwen4-35B-A3B has ~10M rows (~20.5B params) at ngram_size=3.
/// Zero matmul: each token hashes (t-2, t-1, t) into a few rows, fetches them from
/// an INT8+FP16-scale mmap'd table (MADV_RANDOM on NVMe) through a tiny RAM LRU cache.
pub const PleRowCache = struct {
    pub const Entry = struct {
        row_idx: u64 = std.math.maxInt(u64),
        last_use: u64 = 0,
        scale: f32 = 0.0,
        data: []i8 = &.{},
    };

    entries: []Entry,
    backing: []i8,
    hidden: usize,
    tick: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    allocator: std.mem.Allocator,

    pub fn init(alloc: std.mem.Allocator, capacity: usize, hidden: usize) !PleRowCache {
        const entries = try alloc.alloc(Entry, capacity);
        errdefer alloc.free(entries);
        const backing = try alloc.alloc(i8, capacity * hidden);
        for (entries, 0..) |*e, i| {
            e.* = .{ .data = backing[i * hidden ..][0..hidden] };
        }
        return .{ .entries = entries, .backing = backing, .hidden = hidden, .allocator = alloc };
    }

    pub fn deinit(self: *PleRowCache) void {
        self.allocator.free(self.backing);
        self.allocator.free(self.entries);
    }

    /// Direct-mapped 2-way set-associative lookup for O(1) microsecond access.
    pub fn fetchAdd(
        self: *PleRowCache,
        row_idx: u64,
        table_i8: []const i8,
        table_scales: []const f32,
        weight: f32,
        out: []f32,
    ) void {
        self.tick += 1;
        const cap = self.entries.len;
        const s0: usize = @intCast(row_idx % cap);
        const s1: usize = (s0 + 1) % cap;

        var hit_entry: ?*Entry = null;
        if (self.entries[s0].row_idx == row_idx) {
            hit_entry = &self.entries[s0];
        } else if (self.entries[s1].row_idx == row_idx) {
            hit_entry = &self.entries[s1];
        }

        if (hit_entry) |e| {
            self.hits += 1;
            e.last_use = self.tick;
            const sc = e.scale * weight;
            for (0..self.hidden) |j| out[j] += @as(f32, @floatFromInt(e.data[j])) * sc;
            return;
        }

        self.misses += 1;
        const victim = if (self.entries[s0].last_use <= self.entries[s1].last_use) &self.entries[s0] else &self.entries[s1];
        const base: usize = @intCast(row_idx * self.hidden);
        @memcpy(victim.data, table_i8[base..][0..self.hidden]);
        victim.scale = table_scales[@intCast(row_idx)];
        victim.row_idx = row_idx;
        victim.last_use = self.tick;

        const sc = victim.scale * weight;
        for (0..self.hidden) |j| out[j] += @as(f32, @floatFromInt(victim.data[j])) * sc;
    }
};

/// Deterministic SplitMix64-based n-gram hash matching multi-head bigram/trigram table lookup.
pub fn hashNgram(t_prev2: u32, t_prev1: u32, t_cur: u32, head: u32, table_rows: u64) u64 {
    var x: u64 = (@as(u64, t_prev2) *% 0x9E3779B97F4A7C15) ^
        (@as(u64, t_prev1) *% 0xBF58476D1CE4E5B9) ^
        (@as(u64, t_cur) *% 0x94D049BB133111EB) ^
        (@as(u64, head) *% 0xD6E8FEB86659FD93);
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    x = x ^ (x >> 31);
    return x % table_rows;
}

pub const PleTable = struct {
    rows: u64,
    hidden: usize,
    n_heads: u32,
    table_i8: []const i8,
    scales: []const f32,
    cache: PleRowCache,

    pub fn init(alloc: std.mem.Allocator, rows: u64, hidden: usize, n_heads: u32, cache_cap: usize, table_i8: []const i8, scales: []const f32) !PleTable {
        return .{
            .rows = rows,
            .hidden = hidden,
            .n_heads = n_heads,
            .table_i8 = table_i8,
            .scales = scales,
            .cache = try PleRowCache.init(alloc, cache_cap, hidden),
        };
    }

    pub fn deinit(self: *PleTable) void {
        self.cache.deinit();
    }

    /// Lookup bigram + trigram rows for the current token and add into Layer-2 residual.
    pub fn lookupAdd(self: *PleTable, t_prev2: u32, t_prev1: u32, t_cur: u32, out_hidden: []f32) void {
        const w = 1.0 / @as(f32, @floatFromInt(self.n_heads * 2));
        for (0..self.n_heads) |hi| {
            const h: u32 = @intCast(hi);
            const r_bi = hashNgram(0, t_prev1, t_cur, h * 2, self.rows);
            const r_tri = hashNgram(t_prev2, t_prev1, t_cur, h * 2 + 1, self.rows);
            self.cache.fetchAdd(r_bi, self.table_i8, self.scales, w, out_hidden);
            self.cache.fetchAdd(r_tri, self.table_i8, self.scales, w, out_hidden);
        }
    }
};

test "PLE Layer-2 Engram lookup: exact row fetch and hot-row LRU hit rate" {
    const alloc = std.testing.allocator;
    const rows: u64 = 512;
    const hidden: usize = 16;

    const table_i8 = try alloc.alloc(i8, rows * hidden);
    defer alloc.free(table_i8);
    const scales = try alloc.alloc(f32, rows);
    defer alloc.free(scales);

    for (0..rows) |r| {
        scales[r] = 0.01 * @as(f32, @floatFromInt((r % 7) + 1));
        for (0..hidden) |j| {
            table_i8[r * hidden + j] = @intCast(@as(i32, @intCast((r + j) % 200)) - 100);
        }
    }

    var ple = try PleTable.init(alloc, rows, hidden, 2, 64, table_i8, scales);
    defer ple.deinit();

    var out1: [hidden]f32 = @splat(0.0);
    var out2: [hidden]f32 = @splat(0.0);
    ple.lookupAdd(10, 20, 30, &out1);
    try std.testing.expectEqual(@as(u64, 4), ple.cache.misses);
    try std.testing.expectEqual(@as(u64, 0), ple.cache.hits);

    // Repeating the same trigram must be 100% cache hit and bit-exact identical
    ple.lookupAdd(10, 20, 30, &out2);
    try std.testing.expectEqual(@as(u64, 4), ple.cache.hits);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&out1), std.mem.sliceAsBytes(&out2));
}
