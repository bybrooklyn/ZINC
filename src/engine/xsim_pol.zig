//! Replay-only policies (not in the engine). lru1: LRU, admitted on the first miss (the
//! "next token reuses the last one's experts" predictor). twoq: 2Q/ARC-like, a quarter of
//! the layer's slots a FIFO for new experts, the rest LRU for experts missed again while
//! in the ghost list (evicted from the FIFO within `ghost` tokens). Both admit at most
//! c.o.fills a token, the heaviest misses first, landed after the token.
const std = @import("std");
const xsim = @import("xsim.zig");
const Trace = @import("route_trace.zig").Trace;

const ghost = 64;
const Cand = struct { i: u32, w: f32 };

pub fn run(gpa: std.mem.Allocator, t: *const Trace, acc: []const xsim.Acc, c: xsim.Cfg) !xsim.Result {
    const L = t.layers;
    const E = t.experts;
    const base = try gpa.alloc(usize, L + 1);
    defer gpa.free(base);
    base[0] = 0;
    for (0..L) |l| base[l + 1] = base[l] + (if (xsim.resident(t, c, l)) 0 else @min(c.quota[l], E));
    const n = base[L];
    const owner = try gpa.alloc(i32, n);
    defer gpa.free(owner);
    const stamp = try gpa.alloc(u64, n);
    defer gpa.free(stamp);
    const slot_of = try gpa.alloc(i32, L * E);
    defer gpa.free(slot_of);
    const gone = try gpa.alloc(u32, L * E); // twoq: token it left the FIFO, from 1
    defer gpa.free(gone);
    const cpu = try gpa.alloc(u32, L);
    defer gpa.free(cpu);
    const seen = try gpa.alloc(bool, L);
    defer gpa.free(seen);
    @memset(owner, -1);
    @memset(stamp, 0);
    @memset(slot_of, -1);
    @memset(gone, 0);
    @memset(cpu, 0);
    @memset(seen, false);
    var cand: std.ArrayList(Cand) = .empty;
    defer cand.deinit(gpa);
    var r: xsim.Result = .{};
    var r0: xsim.Result = .{};
    var clock: u64 = 0;
    var tok: u32 = 1;
    var step = acc[0].step;
    const two = c.mode == .twoq;
    for (acc, 0..) |a, ai| {
        r.uses += 1;
        seen[a.li] = true;
        const i = @as(usize, a.li) * E + a.e;
        if (xsim.resident(t, c, a.li)) r.hits += 1 else if (slot_of[i] >= 0) {
            r.hits += 1;
            const s: usize = @intCast(slot_of[i]);
            clock += 1;
            if (!two or s >= base[a.li] + fifo(base, a.li)) stamp[s] = clock;
        } else {
            cpu[a.li] += 1;
            if (base[a.li + 1] > base[a.li]) try cand.append(gpa, .{ .i = @intCast(i), .w = @floatCast(a.w) });
        }
        if (ai + 1 < acc.len and acc[ai + 1].step == step) continue;
        // the token's end: admit, then count
        std.mem.sort(Cand, cand.items, {}, struct {
            fn f(_: void, x: Cand, y: Cand) bool {
                return x.w > y.w;
            }
        }.f);
        var left = c.o.fills;
        for (cand.items) |cd| {
            if (left == 0) break;
            if (slot_of[cd.i] >= 0) continue;
            const li = cd.i / E;
            const b = base[li];
            const k = fifo(base, li);
            const q = base[li + 1] - b;
            // twoq: the ghost's experts go to the LRU part, new ones to the FIFO
            const main = two and q > k and gone[cd.i] != 0 and tok - gone[cd.i] <= ghost;
            const lo, const hi = if (!two) .{ b, b + q } else if (main) .{ b + k, b + q } else .{ b, b + k };
            var v = lo;
            for (lo..hi) |s| if (owner[s] < 0 or (owner[v] >= 0 and stamp[s] < stamp[v])) {
                v = s;
            };
            if (owner[v] >= 0) {
                const old = li * E + @as(usize, @intCast(owner[v]));
                slot_of[old] = -1;
                if (two and !main) gone[old] = tok;
            }
            clock += 1;
            owner[v] = @intCast(cd.i % E);
            stamp[v] = clock;
            slot_of[cd.i] = @intCast(v);
            gone[cd.i] = 0;
            r.fills += 1;
            left -= 1;
        }
        cand.clearRetainingCapacity();
        xsim.endStep(&r, &r0, t, c, cpu, seen);
        tok += 1;
        if (ai + 1 < acc.len) step = acc[ai + 1].step;
    }
    return xsim.counted(r, r0, c);
}

/// twoq: the FIFO's slots in layer li (a quarter, at least one).
fn fifo(base: []const usize, li: usize) usize {
    return @max(1, (base[li + 1] - base[li]) / 4);
}
