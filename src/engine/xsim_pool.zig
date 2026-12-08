//! Replay-only: one pool of slots shared by every layer. pool: LRU, admitted on a miss in
//! arrival order (the "before" of the per-layer split, 46% -> 87% reported). heat: scored by
//! decayed counts (half c.o.half), a token's best misses admitted if they beat the pool's
//! weakest by c.o.margin (hysteresis; llama.cpp ClassLRU, FastLLM, exllamav3). c.o.fills a token.
const std = @import("std");
const xsim = @import("xsim.zig");
const Trace = @import("route_trace.zig").Trace;

const Cand = struct { i: u32, sc: f32 };

pub fn run(gpa: std.mem.Allocator, t: *const Trace, acc: []const xsim.Acc, c: xsim.Cfg) !xsim.Result {
    const L = t.layers;
    const E = t.experts;
    var n: usize = 0;
    for (0..L) |l| n += if (xsim.resident(t, c, l)) 0 else @min(c.quota[l], E);
    const owner = try gpa.alloc(i32, @max(n, 1));
    defer gpa.free(owner);
    const stamp = try gpa.alloc(u64, @max(n, 1));
    defer gpa.free(stamp);
    const slot_of = try gpa.alloc(i32, L * E);
    defer gpa.free(slot_of);
    const cnt = try gpa.alloc(f32, L * E);
    defer gpa.free(cnt);
    const at = try gpa.alloc(u32, L * E);
    defer gpa.free(at);
    const cpu = try gpa.alloc(u32, L);
    defer gpa.free(cpu);
    const seen = try gpa.alloc(bool, L);
    defer gpa.free(seen);
    @memset(owner, -1);
    @memset(stamp, 0);
    @memset(slot_of, -1);
    @memset(cnt, 0);
    @memset(at, 0);
    @memset(cpu, 0);
    @memset(seen, false);
    var cand: std.ArrayList(Cand) = .empty;
    defer cand.deinit(gpa);
    const heat = c.mode == .heat;
    var tok: u32 = 0;
    const Sc = struct {
        cnt: []f32,
        at: []u32,
        half: f32,
        fn of(s: @This(), i: usize, now: u32) f32 {
            return s.cnt[i] * std.math.exp2(-@as(f32, @floatFromInt(now - s.at[i])) / s.half);
        }
    };
    const sc: Sc = .{ .cnt = cnt, .at = at, .half = c.o.half };
    if (c.seed) |sd| seed(t, c, sd, owner[0..n], slot_of, cnt, xsim.resident);
    var r: xsim.Result = .{};
    var r0: xsim.Result = .{};
    var clock: u64 = 0;
    var left = c.o.fills;
    for (acc, 0..) |a, ai| {
        r.uses += 1;
        seen[a.li] = true;
        const i = @as(usize, a.li) * E + a.e;
        clock += 1;
        if (heat) {
            cnt[i] = sc.of(i, tok) + 1;
            at[i] = tok;
        }
        if (xsim.resident(t, c, a.li)) r.hits += 1 else if (slot_of[i] >= 0) {
            r.hits += 1;
            stamp[@intCast(slot_of[i])] = clock;
        } else {
            cpu[a.li] += 1;
            if (heat) try cand.append(gpa, .{ .i = @intCast(i), .sc = 0 }) else if (n > 0 and left > 0) {
                left -= 1;
                const v = lruVictim(owner[0..n], stamp);
                if (owner[v] >= 0) slot_of[@intCast(owner[v])] = -1;
                owner[v] = @intCast(i);
                stamp[v] = clock;
                slot_of[i] = @intCast(v);
                r.fills += 1;
            }
        }
        if (ai + 1 < acc.len and acc[ai + 1].step == a.step) continue;
        if (heat and n > 0) {
            for (cand.items) |*cd| cd.sc = sc.of(cd.i, tok);
            std.mem.sort(Cand, cand.items, {}, struct {
                fn f(_: void, x: Cand, y: Cand) bool {
                    return x.sc > y.sc;
                }
            }.f);
            var k: usize = 0;
            for (cand.items) |cd| {
                if (k == c.o.fills) break;
                if (slot_of[cd.i] >= 0) continue;
                var v: usize = 0;
                var vs: f32 = std.math.inf(f32);
                for (owner[0..n], 0..) |o, s| {
                    const x: f32 = if (o < 0) -1 else sc.of(@intCast(o), tok);
                    if (x < vs) {
                        v = s;
                        vs = x;
                    }
                }
                if (cd.sc <= vs + c.o.margin) break;
                if (owner[v] >= 0) slot_of[@intCast(owner[v])] = -1;
                owner[v] = @intCast(cd.i);
                slot_of[cd.i] = @intCast(v);
                r.fills += 1;
                k += 1;
            }
            cand.clearRetainingCapacity();
        }
        xsim.endStep(&r, &r0, t, c, cpu, seen);
        left = c.o.fills;
        tok += 1;
    }
    return xsim.counted(r, r0, c);
}

fn lruVictim(owner: []const i32, stamp: []const u64) usize {
    var v: usize = 0;
    for (owner, 0..) |o, s| {
        if (o < 0) return s;
        if (stamp[s] < stamp[v]) v = s;
    }
    return v;
}

/// Saved frequencies (sd, [L][E], as decayed counts) seed the pool: its slots hold the
/// strongest entries, the counts start at sd.
pub fn seed(t: *const Trace, c: xsim.Cfg, sd: []const f32, owner: []i32, slot_of: []i32, cnt: []f32, res: anytype) void {
    const E = t.experts;
    var taken: usize = 0;
    while (taken < owner.len) : (taken += 1) {
        var best: ?usize = null;
        for (sd, 0..) |v, i| {
            if (slot_of[i] >= 0 or res(t, c, i / E) or v <= 0) continue;
            if (best == null or v > sd[best.?]) best = i;
        }
        const b = best orelse break;
        owner[taken] = @intCast(b);
        slot_of[b] = @intCast(taken);
    }
    for (cnt, sd) |*o, v| o.* = v;
}
