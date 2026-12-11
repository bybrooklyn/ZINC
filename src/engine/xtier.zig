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
    hot: []bool, // resident (anonymous); written under mu, read unlocked: atomic bytes
    expert_bytes: []u64, // page-interior bytes a move covers, per expert
    resident: std.atomic.Value(u64) = .init(0),
    budget: std.atomic.Value(u64),
    mu: std.atomic.Mutex = .unlocked, // one rebalance at a time
    moves: u64 = 0,
    drops: u64 = 0,
    last_li: std.atomic.Value(usize) = .init(0),
    span: []const u8, // the experts file's mapping
    total: u64 = 0, // every expert's movable bytes
    max_hot: usize, // experts a partial tier may hold apart (mapping count)
    /// WILLNEED on route: only on an uncompressed file (compressed, it reads synchronously).
    willneed: bool = false,
    /// An expert already resident stays until its decayed count falls below this share of
    /// the budget's cutoff count (hysteresis: a fluid conversation must not thrash the
    /// boundary). 0 disables. Set from ZINC_XTIER_HYST or by load_tier (docs/38).
    hyst: f32 = 0,
    /// Experts at whose last move the count was sampled (the swap test's memory).
    moved_at: []u32 = &.{},

    pub fn create(gpa: std.mem.Allocator, layers: []const bpx.Layer, span: []const u8, budget: u64, all_hot: bool) !*Tiers {
        const ne = layers[0].gu.len;
        const n = layers.len * ne;
        const t = try gpa.create(Tiers);
        t.* = .{ .layers = layers, .span = span, .max_hot = maxHot(), .counts = try gpa.alloc(std.atomic.Value(u32), n), .hot = try gpa.alloc(bool, n), .expert_bytes = try gpa.alloc(u64, n), .budget = .init(budget) };
        @memset(t.counts, .init(0));
        @memset(t.hot, all_hot);
        t.moved_at = try gpa.alloc(u32, n);
        @memset(t.moved_at, 0);
        var total: u64 = 0;
        for (layers, 0..) |l, li| for (0..ne) |e| {
            var rs: [4][]const u8 = undefined;
            _ = prefetch.ranges(l, &.{@intCast(e)}, &rs);
            var b: u64 = 0;
            for (rs) |r| b += interior(r)[1] - interior(r)[0];
            t.expert_bytes[li * ne + e] = b;
            total += b;
        };
        t.total = total;
        t.resident.store(if (all_hot) total else 0, .release);
        return t;
    }

    /// (vm.max_map_count - 16384 for the rest of the process) / 8 pieces an expert.
    fn maxHot() usize {
        var buf: [32]u8 = undefined;
        const fd = std.c.open("/proc/sys/vm/max_map_count", .{});
        var lim: usize = 65530;
        if (fd >= 0) {
            defer _ = std.c.close(fd);
            const k = std.c.read(fd, &buf, buf.len);
            if (k > 0) lim = std.fmt.parseInt(usize, std.mem.trim(u8, buf[0..@intCast(k)], " \n"), 10) catch lim;
        }
        return (lim -| 16384) / 8;
    }

    pub fn destroy(t: *Tiers, gpa: std.mem.Allocator) void {
        gpa.free(t.counts);
        gpa.free(t.hot);
        gpa.free(t.expert_bytes);
        if (t.moved_at.len != 0) gpa.free(t.moved_at);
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
            if (t.willneed and !@atomicLoad(bool, &t.hot[li * ne + e], .monotonic)) willNeed(t.layers[li], e);
        };
    }

    /// Start reading a cold expert's pages (async readahead): a layer's misses then load
    /// together (bench-lowram experts: 8 in flight 2.6 GB/s vs 0.3 one fault at a time).
    fn willNeed(l: bpx.Layer, e: u32) void {
        var rs: [4][]const u8 = undefined;
        _ = prefetch.ranges(l, &.{e}, &rs);
        for (rs) |r| filemap.advise(r);
    }

    /// Keep the hottest experts within `budget` bytes resident (0: none); waits for a
    /// round in progress. All or none move the whole span at once (one mapping, 2 MB
    /// pages, warm.swapIn's 4 threads), not expert by expert.
    pub fn setBudget(t: *Tiers, budget: u64) void {
        _ = warm.moving.fetchAdd(1, .acq_rel); // no page-lock may start over pages moving
        defer _ = warm.moving.fetchSub(1, .acq_rel);
        t.budget.store(budget, .release);
        while (!t.mu.tryLock()) std.Thread.yield() catch {};
        defer t.mu.unlock();
        if (t.span.len > 0 and (budget == 0 or budget >= t.total)) return t.whole(budget > 0);
        t.round(std.math.maxInt(u64));
    }

    fn whole(t: *Tiers, hot: bool) void {
        const lo, const hi = interior(t.span);
        const ok = if (hot) warm.swapIn(t.span) else hi <= lo or unmove(lo, hi - lo);
        if (!ok) return;
        for (t.hot) |*h| @atomicStore(bool, h, hot, .monotonic);
        t.resident.store(if (hot) t.total else 0, .release);
        if (hot) t.moves += 1 else t.drops += 1;
    }

    /// Move at most `max_move` bytes toward the hottest set within the budget (the driver).
    pub fn rebalance(t: *Tiers, max_move: u64) void {
        _ = warm.moving.fetchAdd(1, .acq_rel);
        defer _ = warm.moving.fetchSub(1, .acq_rel);
        if (!t.mu.tryLock()) return;
        defer t.mu.unlock();
        t.round(max_move);
    }

    /// Drop the cold first, then copy the hot, at most max_hot experts (each splits the
    /// mapping into up to 8 pieces: vm.max_map_count). Halves the counts after.
    pub fn round(t: *Tiers, max_move: u64) void {
        if (!os.linux) return;
        const n = t.counts.len;
        // from a whole copy, cold holes would split the mapping as badly: start from none
        if (t.span.len > 0 and std.mem.allEqual(bool, t.hot, true)) t.whole(false);
        const order = std.heap.page_allocator.alloc(u32, n) catch return;
        defer std.heap.page_allocator.free(order);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        // Sort a snapshot: decode threads bump the live counts while this runs, and a
        // comparator whose answers change mid-sort let std.mem.sort index outside `order`
        // (SIGSEGV in mem.reverse under rebalance, #70).
        const snap = std.heap.page_allocator.alloc(u32, n) catch return;
        defer std.heap.page_allocator.free(snap);
        for (snap, 0..) |*c, i| c.* = t.counts[i].load(.monotonic);
        std.mem.sort(u32, order, snap, struct {
            fn hotter(c: []const u32, a: u32, b: u32) bool {
                return c[a] > c[b] or (c[a] == c[b] and a < b);
            }
        }.hotter);
        const budget = t.budget.load(.acquire);
        // the wanted set: hottest first while it fits (never-routed experts too, if room).
        // Hysteresis (docs/38): a resident expert past the cutoff stays while its count is
        // at least hyst * (the cutoff count) and the budget still holds it -- swapping two
        // near-equal experts every round costs a copy each way and gains nothing.
        const want = std.heap.page_allocator.alloc(bool, n) catch return;
        defer std.heap.page_allocator.free(want);
        @memset(want, false);
        var sum: u64 = 0;
        var nw: usize = 0;
        for (order) |i| if (sum + t.expert_bytes[i] <= budget and nw < t.max_hot) {
            want[i] = true;
            sum += t.expert_bytes[i];
            nw += 1;
        };
        if (t.hyst > 0 and nw > 0 and nw < n) {
            const cut = cutoff(t, order, nw);
            if (cut > 0) {
                const floor: f32 = @as(f32, @floatFromInt(cut)) * t.hyst;
                for (0..n) |i| {
                    if (want[i] or !t.hot[i]) continue;
                    const c: f32 = @floatFromInt(t.counts[i].load(.monotonic));
                    if (c < floor) continue;
                    // swap out the coldest wanted non-resident (it is the boundary expert:
                    // near-equal counts are exactly what hysteresis protects against)
                    var victim: ?u32 = null;
                    for (order[0..nw]) |j| if (want[j] and !t.hot[j]) {
                        victim = j;
                    };
                    const v = victim orelse continue;
                    if (sum - t.expert_bytes[v] + t.expert_bytes[i] > budget) continue;
                    want[v] = false;
                    sum -= t.expert_bytes[v];
                    want[i] = true;
                    sum += t.expert_bytes[i];
                }
            }
        }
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
        if (!os.linux) return false;
        const ne = t.layers[0].gu.len;
        var rs: [4][]const u8 = undefined;
        _ = prefetch.ranges(t.layers[i / ne], &.{@intCast(i % ne)}, &rs);
        var ok = true;
        for (rs) |r| {
            const lo, const hi = interior(r);
            if (hi > lo) ok = ok and (if (hot) warm.moveChunk(lo, hi - lo) else unmove(lo, hi - lo));
        }
        if (!ok) return false;
        @atomicStore(bool, &t.hot[i], hot, .monotonic);
        if (i < t.moved_at.len) t.moved_at[i] = t.counts[i].load(.monotonic);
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
        try w.print("{{\"resident_mb\":{d},\"budget_mb\":{d},\"hot\":{d},\"experts\":{d},\"max_hot\":{d},\"moves\":{d},\"drops\":{d}}}", .{ t.resident.load(.acquire) >> 20, t.budget.load(.acquire) >> 20, nh, t.hot.len, t.max_hot, t.moves, t.drops });
    }
};

/// The count of the last (coldest) of the first `nw` in sorted order (the cutoff).
fn cutoff(t: *Tiers, order: []const u32, nw: usize) u32 {
    if (nw == 0 or nw > order.len) return 0;
    return t.counts[order[nw - 1]].load(.monotonic);
}

pub const hyst_default: f32 = 0.5;

/// Whether a resident expert with count `c` may stay over a wanted non-resident with
/// count `v` at hysteresis `h` (the cutoff is `v`'s count when it is the boundary expert).
pub fn keeps(c: u32, v: u32, h: f32) bool {
    return h > 0 and @as(f32, @floatFromInt(c)) >= @as(f32, @floatFromInt(v)) * h;
}

/// The whole pages inside r (edge pages hold a neighbour's bytes: they stay as they are).
fn interior(r: []const u8) [2]usize {
    const lo = std.mem.alignForward(usize, @intFromPtr(r.ptr), std.heap.pageSize());
    const hi = std.mem.alignBackward(usize, @intFromPtr(r.ptr) + r.len, std.heap.pageSize());
    return .{ lo, @max(lo, hi) };
}

/// Map the file back over [at, at+n) (copied pages freed); false if not file-backed.
/// The range may cross from one mapped part into the next (ZIR shards are separate
/// files): each piece is mapped from its own file. Mapping it all from the first file ran
/// past that shard's end, and the first touch across the boundary raised SIGBUS (#70).
/// Every byte must be file-backed before anything changes.
pub fn unmove(at: usize, n: usize) bool {
    if (!os.linux) return false;
    const end = at + n;
    var p = at;
    while (p < end) p = @min(end, (filemap.piece(p) orelse return false).hi);
    p = at;
    while (p < end) {
        const f = filemap.piece(p).?;
        const len = @min(end, f.hi) - p;
        const rc = linux.mmap(@ptrFromInt(p), len, .{ .READ = true }, .{ .TYPE = .PRIVATE, .FIXED = true }, f.fd, @intCast(f.off));
        if (linux.errno(rc) != .SUCCESS) return false;
        p += len;
    }
    return true;
}

/// The tiers of the attached experts (load.zig), read by bpx.experts and the governor.
pub var current: ?*Tiers = null;

var driver: ?std.Thread = null;
var stopping: std.atomic.Value(bool) = .init(false);
/// Bytes a background round may move (copying 256 MB takes ~0.1-0.3 s).
pub var round_bytes: u64 = 256 << 20;

/// Rebalance `current` every `period_ms` on a background thread while experts are routed.
pub fn startDriver(period_ms: u64) void {
    warm.no_pin = true; // it moves pages under the span at any time: never page-lock it
    stopping.store(false, .release);
    driver = std.Thread.spawn(.{}, drive, .{period_ms}) catch null;
}

pub fn stopDriver() void {
    stopping.store(true, .release);
    if (driver) |d| d.join();
    driver = null;
    warm.no_pin = false;
}

/// Before the experts are unmapped (after warm.stop, which cuts moves short): the driver
/// joined and a round or budget change under way finished (idle's refill: Idle.deinit).
pub fn stop() void {
    stopDriver();
    const t = current orelse return;
    while (!t.mu.tryLock()) std.Thread.yield() catch {};
    t.mu.unlock();
}

fn drive(period_ms: u64) void {
    _ = @import("../gov/prio.zig").set(.helper);
    while (!stopping.load(.acquire)) {
        // slice the sleep: stop() joins this thread and must not wait out the period
        var slept: u64 = 0;
        while (slept < period_ms and !stopping.load(.acquire)) {
            const step = @min(period_ms - slept, 20);
            var ts: std.c.timespec = .{ .sec = 0, .nsec = @intCast(step * @as(u64, 1_000_000)) };
            _ = std.c.nanosleep(&ts, &ts);
            slept += step;
        }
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

test "hysteresis: a near-cutoff resident expert is not swapped for a barely hotter one" {
    const t = std.testing;
    // cutoff count 100, hyst 0.5: a resident expert at 60 stays; at 40 it goes
    try t.expect(keeps(60, 100, 0.5));
    try t.expect(keeps(50, 100, 0.5));
    try t.expect(!keeps(49, 100, 0.5));
    try t.expect(!keeps(1000, 1, 0)); // disabled: always the strict hottest set
}
