//! `zn bench xcache`'s replay: a route trace's decode steps through the engine's own slot
//! bookkeeping (xslots), or through bounds: belady (the best any policy could do with
//! unlimited fills) and static (each layer's most used experts, never changed); lru1 and
//! twoq are replay-only policies (xsim_pol.zig), pool one shared LRU (xsim_pool.zig).
const std = @import("std");
const xslots = @import("xslots.zig");
const xshares = @import("xshares.zig");
const Trace = @import("route_trace.zig").Trace;
const none = @import("route_trace.zig").none;

pub const Mode = enum { slots, belady, static, warm, lru1, twoq, pool, heat };

pub const Cfg = struct {
    quota: []const usize, // [L] slots; experts (all) is a resident layer
    o: xslots.Opts = .{},
    mode: Mode = .slots,
    warm: usize = 256, // warm: decode tokens counted before the slots are frozen
    skip: usize = 0, // steps run but not counted (the cache warming)
    seed: ?[]const f32 = null, // saved frequencies [L][E] (decayed counts): slots, pool, heat start from them
};

pub const Result = struct {
    tokens: u64 = 0,
    uses: u64 = 0, // expert uses (decode)
    hits: u64 = 0, // ... served from VRAM (resident layers included)
    fills: u64 = 0,
    trips: u64 = 0, // layer handoffs to the CPU (non-resident layers)
    idle: u64 = 0, // ... of which every expert was in VRAM

    fn minus(a: Result, b: Result) Result {
        var d: Result = undefined;
        inline for (comptime std.meta.fieldNames(Result)) |f| @field(d, f) = @field(a, f) - @field(b, f);
        return d;
    }

    pub fn rate(r: Result) f64 {
        return if (r.uses == 0) 0 else @as(f64, @floatFromInt(r.hits)) / @as(f64, @floatFromInt(r.uses));
    }
};

/// The decode steps' accesses, in order: (li, e, w) and the step each starts.
pub const Acc = struct { li: u16, e: u16, w: f16, step: u32 };

pub fn accesses(gpa: std.mem.Allocator, t: *const Trace) ![]Acc {
    var out: std.ArrayList(Acc) = .empty;
    errdefer out.deinit(gpa);
    var step: u32 = 0;
    var prev: i32 = std.math.maxInt(i32);
    for (t.recs) |r| {
        if (r.prefill) continue;
        if (@as(i32, r.li) <= prev) step += 1;
        prev = r.li;
        for (0..@as(usize, r.rows) * t.k) |j| {
            const e = t.ex[r.at + j];
            if (e == none or e >= t.experts or r.li >= t.layers) continue;
            try out.append(gpa, .{ .li = r.li, .e = e, .w = t.w[r.at + j], .step = step });
        }
    }
    return out.toOwnedSlice(gpa);
}

pub fn run(gpa: std.mem.Allocator, t: *const Trace, c: Cfg) !Result {
    const acc = try accesses(gpa, t);
    defer gpa.free(acc);
    if (acc.len == 0) return .{};
    return switch (c.mode) {
        .slots => slots(gpa, t, acc, c),
        .belady => belady(gpa, t, acc, c),
        .static, .warm => static(gpa, t, acc, c),
        .lru1, .twoq => @import("xsim_pol.zig").run(gpa, t, acc, c),
        .pool, .heat => @import("xsim_pool.zig").run(gpa, t, acc, c),
    };
}

pub fn resident(t: *const Trace, c: Cfg, li: usize) bool {
    return c.quota[li] >= t.experts;
}

/// Trips and idle layers: called at each step's end with the step's CPU experts a layer;
/// r0 takes the counts once c.skip steps are done.
pub fn endStep(r: *Result, r0: *Result, t: *const Trace, c: Cfg, cpu: []u32, seen: []bool) void {
    for (0..t.layers) |l| if (seen[l] and !resident(t, c, l)) {
        r.trips += 1;
        r.idle += @intFromBool(cpu[l] == 0);
    };
    @memset(cpu, 0);
    @memset(seen, false);
    r.tokens += 1;
    if (r.tokens == c.skip) r0.* = r.*;
}

pub fn counted(r: Result, r0: Result, c: Cfg) Result {
    return if (r.tokens > c.skip) r.minus(r0) else r;
}

fn slots(gpa: std.mem.Allocator, t: *const Trace, acc: []const Acc, c: Cfg) !Result {
    const q = try gpa.alloc(usize, t.layers);
    defer gpa.free(q);
    for (q, c.quota) |*d, s| d.* = if (s >= t.experts) 0 else s;
    var s = try xslots.Slots.init(gpa, t.experts, q, c.o);
    defer s.deinit(gpa);
    if (c.seed) |sd| seedSlots(&s, sd);
    const cpu = try gpa.alloc(u32, t.layers);
    defer gpa.free(cpu);
    const seen = try gpa.alloc(bool, t.layers);
    defer gpa.free(seen);
    @memset(cpu, 0);
    @memset(seen, false);
    var r: Result = .{};
    var r0: Result = .{};
    var step: u32 = 0;
    s.beginToken();
    for (acc) |a| {
        if (a.step != step) {
            r.fills = s.fills;
            if (step != 0) endStep(&r, &r0, t, c, cpu, seen);
            s.endToken();
            s.land();
            if (c.o.rebal > 0 and s.token % c.o.rebal == 0) if (try xshares.rebalance(gpa, &s)) |f| gpa.free(f);
            s.beginToken();
            step = a.step;
        }
        r.uses += 1;
        seen[a.li] = true;
        if (resident(t, c, a.li)) {
            r.hits += 1;
            continue;
        }
        if (s.lookupW(a.li, a.e, @floatCast(a.w)) != null) r.hits += 1 else {
            cpu[a.li] += 1;
            _ = s.missed(a.li, a.e);
        }
    }
    s.endToken();
    s.land();
    r.fills = s.fills;
    endStep(&r, &r0, t, c, cpu, seen);
    return counted(r, r0, c);
}

/// Each layer's slots hold its strongest saved entries; the counts start at them.
fn seedSlots(s: *xslots.Slots, sd: []const f32) void {
    const E = s.experts;
    @memcpy(s.cnt, sd);
    for (0..s.layers) |l| for (s.base[l]..s.base[l + 1]) |sl| {
        var best: ?usize = null;
        for (0..E) |e| {
            const i = l * E + e;
            if (s.slot_of[i] >= 0 or sd[i] <= 0) continue;
            if (best == null or sd[i] > sd[best.?]) best = i;
        }
        const b = best orelse break;
        s.owner[sl] = @intCast(b - l * E);
        s.slot_of[b] = @intCast(sl);
    };
}

/// MIN per layer: on a miss keep the q experts used again soonest (or bypass).
fn belady(gpa: std.mem.Allocator, t: *const Trace, acc: []const Acc, c: Cfg) !Result {
    const E = t.experts;
    const next = try gpa.alloc(u32, acc.len);
    defer gpa.free(next);
    const last = try gpa.alloc(u32, t.layers * E);
    defer gpa.free(last);
    @memset(last, std.math.maxInt(u32));
    var i = acc.len;
    while (i > 0) {
        i -= 1;
        const k = @as(usize, acc[i].li) * E + acc[i].e;
        next[i] = last[k];
        last[k] = @intCast(i);
    }
    // per layer: cached experts and their next use
    const nxt = try gpa.alloc(u32, t.layers * E); // [L][E] next use if cached, else 0
    defer gpa.free(nxt);
    @memset(nxt, 0);
    const held = try gpa.alloc(std.ArrayList(u16), t.layers);
    defer {
        for (held) |*h| h.deinit(gpa);
        gpa.free(held);
    }
    for (held) |*h| h.* = .empty;
    const cpu = try gpa.alloc(u32, t.layers);
    defer gpa.free(cpu);
    const seen = try gpa.alloc(bool, t.layers);
    defer gpa.free(seen);
    @memset(cpu, 0);
    @memset(seen, false);
    var r: Result = .{};
    var r0: Result = .{};
    var step: u32 = acc[0].step;
    for (acc, 0..) |a, ai| {
        if (a.step != step) {
            endStep(&r, &r0, t, c, cpu, seen);
            step = a.step;
        }
        r.uses += 1;
        seen[a.li] = true;
        const k = @as(usize, a.li) * E + a.e;
        if (resident(t, c, a.li)) {
            r.hits += 1;
            continue;
        }
        const h = &held[a.li];
        if (std.mem.indexOfScalar(u16, h.items, a.e) != null) {
            r.hits += 1;
            nxt[k] = next[ai];
            continue;
        }
        cpu[a.li] += 1;
        if (c.quota[a.li] == 0 or next[ai] == std.math.maxInt(u32)) continue;
        if (h.items.len < c.quota[a.li]) {
            try h.append(gpa, a.e);
        } else {
            var far: usize = 0;
            for (h.items, 0..) |e, j| {
                if (nxt[@as(usize, a.li) * E + e] > nxt[@as(usize, a.li) * E + h.items[far]]) far = j;
            }
            const fe = h.items[far];
            if (nxt[@as(usize, a.li) * E + fe] <= next[ai]) continue; // bypass
            nxt[@as(usize, a.li) * E + fe] = 0;
            h.items[far] = a.e;
        }
        nxt[k] = next[ai];
        r.fills += 1;
    }
    endStep(&r, &r0, t, c, cpu, seen);
    return counted(r, r0, c);
}

/// static: the whole trace's top q a layer from the start; warm: the first c.warm steps'
/// top q, filled then (those steps run uncached).
fn static(gpa: std.mem.Allocator, t: *const Trace, acc: []const Acc, c: Cfg) !Result {
    const E = t.experts;
    const n = try gpa.alloc(u32, t.layers * E);
    defer gpa.free(n);
    @memset(n, 0);
    const first = acc[0].step;
    for (acc) |a| {
        if (c.mode == .warm and a.step - first >= c.warm) break;
        n[@as(usize, a.li) * E + a.e] += 1;
    }
    const in = try gpa.alloc(bool, t.layers * E);
    defer gpa.free(in);
    @memset(in, false);
    const ord = try gpa.alloc(u16, E);
    defer gpa.free(ord);
    var r: Result = .{};
    for (0..t.layers) |l| {
        for (ord, 0..) |*o, e| o.* = @intCast(e);
        const cnt = n[l * E ..][0..E];
        std.mem.sort(u16, ord, cnt, struct {
            fn f(cn: []u32, a: u16, b: u16) bool {
                return cn[a] > cn[b];
            }
        }.f);
        const q = @min(c.quota[l], E);
        for (ord[0..q]) |e| in[l * E + e] = true;
        if (q < E) r.fills += q;
    }
    const cpu = try gpa.alloc(u32, t.layers);
    defer gpa.free(cpu);
    const seen = try gpa.alloc(bool, t.layers);
    defer gpa.free(seen);
    @memset(cpu, 0);
    @memset(seen, false);
    var r0: Result = .{};
    var step = first;
    for (acc) |a| {
        if (a.step != step) {
            endStep(&r, &r0, t, c, cpu, seen);
            step = a.step;
        }
        r.uses += 1;
        seen[a.li] = true;
        const cold = c.mode == .warm and a.step - first < c.warm and !resident(t, c, a.li);
        if (!cold and in[@as(usize, a.li) * E + a.e]) r.hits += 1 else cpu[a.li] += 1;
    }
    endStep(&r, &r0, t, c, cpu, seen);
    return counted(r, r0, c);
}
