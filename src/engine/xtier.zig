//! Expert residency tiers for small RAM: the hottest experts (by routed counts) move into
//! anonymous memory in place (warm.moveChunk), the rest stay file-mapped and fault in from
//! the SSD when routed (the prefetcher, ZINC_PREFETCH=1, reads them ahead). Every address
//! stays valid and reads the same bytes, so outputs are unchanged. setBudget(0) gives all
//! the copied RAM back (idle, pause); a larger budget brings the hottest back. Linux only.
const std = @import("std");
const linux = std.os.linux;
const bpx = @import("bpx.zig");
const prefetch = @import("prefetch.zig");
const filemap = @import("filemap.zig");
const warm = @import("warm.zig");
const os = @import("../sys/os.zig");

pub const Tiers = struct {
    layers: []const bpx.Layer,
    counts: []std.atomic.Value(u32), // [layer * experts + e], routed uses since the last decay
    hot: []bool, // resident (anonymous)
    expert_bytes: []u64, // page-interior bytes a move covers, per expert
    resident: std.atomic.Value(u64) = .init(0),
    budget: std.atomic.Value(u64),
    mu: std.atomic.Mutex = .unlocked, // one rebalance at a time
    moves: u64 = 0,
    drops: u64 = 0,
    last_li: std.atomic.Value(usize) = .init(0),

    pub fn create(gpa: std.mem.Allocator, layers: []const bpx.Layer, budget: u64, all_hot: bool) !*Tiers {
        const ne = layers[0].gu.len;
        const n = layers.len * ne;
        const t = try gpa.create(Tiers);
        t.* = .{ .layers = layers, .counts = try gpa.alloc(std.atomic.Value(u32), n), .hot = try gpa.alloc(bool, n), .expert_bytes = try gpa.alloc(u64, n), .budget = .init(budget) };
        @memset(t.counts, .init(0));
        @memset(t.hot, all_hot);
        var total: u64 = 0;
        for (layers, 0..) |l, li| for (0..ne) |e| {
            var rs: [4][]const u8 = undefined;
            _ = prefetch.ranges(l, &.{@intCast(e)}, &rs);
            var b: u64 = 0;
            for (rs) |r| b += interior(r)[1] - interior(r)[0];
            t.expert_bytes[li * ne + e] = b;
            if (all_hot) total += b;
        };
        t.resident.store(total, .release);
        return t;
    }

    pub fn destroy(t: *Tiers, gpa: std.mem.Allocator) void {
        gpa.free(t.counts);
        gpa.free(t.hot);
        gpa.free(t.expert_bytes);
        gpa.destroy(t);
    }

    fn layerOf(t: *Tiers, l: bpx.Layer) ?usize {
        const g = t.last_li.load(.monotonic);
        if (g < t.layers.len and t.layers[g].gu.ptr == l.gu.ptr) return g;
        for (t.layers, 0..) |x, li| if (x.gu.ptr == l.gu.ptr) {
            t.last_li.store(li, .monotonic);
            return li;
        };
        return null;
    }

    /// Experts `sel` of layer `l` were routed (the step thread; a few atomics).
    pub fn note(t: *Tiers, l: bpx.Layer, sel: []const u32) void {
        const li = t.layerOf(l) orelse return;
        const ne = t.layers[0].gu.len;
        for (sel) |e| if (e < ne) {
            _ = t.counts[li * ne + e].fetchAdd(1, .monotonic);
            if (!t.hot[li * ne + e]) willNeed(t.layers[li], e);
        };
    }

    /// Start reading a cold expert's pages (async readahead): a layer's misses then load
    /// together (bench-lowram experts: 8 in flight 2.6 GB/s vs 0.3 one fault at a time).
    fn willNeed(l: bpx.Layer, e: u32) void {
        var rs: [4][]const u8 = undefined;
        _ = prefetch.ranges(l, &.{e}, &rs);
        for (rs) |r| {
            const lo = std.mem.alignBackward(usize, @intFromPtr(r.ptr), std.heap.pageSize());
            std.posix.madvise(@ptrFromInt(lo), @intFromPtr(r.ptr) + r.len - lo, std.posix.MADV.WILLNEED) catch {};
        }
    }

    /// Keep the hottest experts within `budget` bytes resident (0: none).
    pub fn setBudget(t: *Tiers, budget: u64) void {
        t.budget.store(budget, .release);
        t.rebalance(std.math.maxInt(u64));
    }

    /// Move at most `max_move` bytes toward the hottest set within the budget: drop the
    /// cold first, then copy the hot. Halves the counts after (recent use weighs most).
    pub fn rebalance(t: *Tiers, max_move: u64) void {
        if (!t.mu.tryLock()) return;
        defer t.mu.unlock();
        const n = t.counts.len;
        const order = std.heap.page_allocator.alloc(u32, n) catch return;
        defer std.heap.page_allocator.free(order);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        std.mem.sort(u32, order, t, struct {
            fn hotter(s: *Tiers, a: u32, b: u32) bool {
                const ca = s.counts[a].load(.monotonic);
                const cb = s.counts[b].load(.monotonic);
                return ca > cb or (ca == cb and a < b);
            }
        }.hotter);
        const budget = t.budget.load(.acquire);
        // the wanted set: hottest first while it fits (never-routed experts too, if room)
        const want = std.heap.page_allocator.alloc(bool, n) catch return;
        defer std.heap.page_allocator.free(want);
        @memset(want, false);
        var sum: u64 = 0;
        for (order) |i| if (sum + t.expert_bytes[i] <= budget) {
            want[i] = true;
            sum += t.expert_bytes[i];
        };
        var moved: u64 = 0;
        for (0..n) |i| if (t.hot[i] and !want[i]) {
            if (t.apply(i, false)) moved += t.expert_bytes[i];
        };
        for (order) |i| if (want[i] and !t.hot[i]) {
            if (moved >= max_move) break;
            if (t.apply(i, true)) moved += t.expert_bytes[i];
        };
        for (t.counts) |*c| c.store(c.load(.monotonic) / 2, .monotonic);
    }

    fn apply(t: *Tiers, i: usize, hot: bool) bool {
        const ne = t.layers[0].gu.len;
        var rs: [4][]const u8 = undefined;
        _ = prefetch.ranges(t.layers[i / ne], &.{@intCast(i % ne)}, &rs);
        var ok = true;
        for (rs) |r| {
            const lo, const hi = interior(r);
            if (hi > lo) ok = ok and (if (hot) warm.moveChunk(lo, hi - lo) else unmove(lo, hi - lo));
        }
        if (!ok) return false;
        t.hot[i] = hot;
        if (hot) {
            _ = t.resident.fetchAdd(t.expert_bytes[i], .acq_rel);
            t.moves += 1;
        } else {
            _ = t.resident.fetchSub(t.expert_bytes[i], .acq_rel);
            t.drops += 1;
        }
        return true;
    }

    pub fn json(t: *const Tiers, w: *std.Io.Writer) !void {
        var nh: usize = 0;
        for (t.hot) |h| nh += @intFromBool(h);
        try w.print("{{\"resident_mb\":{d},\"budget_mb\":{d},\"hot\":{d},\"experts\":{d},\"moves\":{d},\"drops\":{d}}}", .{ t.resident.load(.acquire) >> 20, t.budget.load(.acquire) >> 20, nh, t.hot.len, t.moves, t.drops });
    }
};

/// The whole pages inside r (edge pages hold a neighbour's bytes: they stay as they are).
fn interior(r: []const u8) [2]usize {
    const lo = std.mem.alignForward(usize, @intFromPtr(r.ptr), std.heap.pageSize());
    const hi = std.mem.alignBackward(usize, @intFromPtr(r.ptr) + r.len, std.heap.pageSize());
    return .{ lo, @max(lo, hi) };
}

/// Map the file back over [at, at+n) (copied pages freed); false if not file-backed.
pub fn unmove(at: usize, n: usize) bool {
    if (!os.linux) return false;
    const f = filemap.lookup(at) orelse return false;
    const rc = linux.mmap(@ptrFromInt(at), n, .{ .READ = true }, .{ .TYPE = .PRIVATE, .FIXED = true }, f.fd, @intCast(f.off));
    return linux.errno(rc) == .SUCCESS;
}

/// The tiers of the attached experts (load.zig), read by bpx.experts and the governor.
pub var current: ?*Tiers = null;

var driver: ?std.Thread = null;
var stopping: std.atomic.Value(bool) = .init(false);
/// Bytes a background round may move (copying 256 MB takes ~0.1-0.3 s).
pub var round_bytes: u64 = 256 << 20;

/// Rebalance `current` every `period_ms` on a background thread while experts are routed.
pub fn startDriver(period_ms: u64) void {
    stopping.store(false, .release);
    driver = std.Thread.spawn(.{}, drive, .{period_ms}) catch null;
}

pub fn stopDriver() void {
    stopping.store(true, .release);
    if (driver) |d| d.join();
    driver = null;
}

fn drive(period_ms: u64) void {
    _ = @import("../gov/prio.zig").set(.helper);
    while (!stopping.load(.acquire)) {
        var ts: std.c.timespec = .{ .sec = @intCast(period_ms / 1000), .nsec = @intCast((period_ms % 1000) * std.time.ns_per_ms) };
        _ = std.c.nanosleep(&ts, &ts);
        const t = current orelse continue;
        if (warm.busy()) continue;
        var used: u64 = 0;
        for (t.counts) |*c| used += c.load(.monotonic);
        if (used > 0) t.rebalance(round_bytes);
    }
}

pub fn note(l: bpx.Layer, sel: []const u32) void {
    if (current) |t| t.note(l, sel);
}

test {
    _ = @import("xtier_test.zig");
}
