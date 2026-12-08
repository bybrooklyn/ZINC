//! `zn bench xhot`: expert hotness for prefill's streamed experts (engine/xhot.zig). No
//! model, no GPU; traces from ZINC_ROUTE_TRACE or `zn bench xcache --gen`.
//!   --out P.zxh TRACE...   a profile (prefill records; every record if a trace has none)
//!   --check A B            does A's hotness hold on B? the CPU's share of B's choices
//!   --gain B [--from A | --profile P]   modelled ms a chunk, id order vs hottest first
//! [--window N] chunk for --check (512); ZINC_XPF_COST sets the rates (xpf_cost.zig).
const std = @import("std");
const rt = @import("../engine/route_trace.zig");
const xhot = @import("../engine/xhot.zig");
const xc = @import("../engine/xpf_cost.zig");

const shape = xc.Shape.of(256, 8, 2048, 512, 1359872); // the real expert (E, k set per trace)

pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    defer out.flush() catch {};
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var window: usize = 512;
    var mode: enum { none, out, check, gain } = .none;
    var dest: []const u8 = "";
    var prof: ?[]const u8 = null;
    var from: ?[]const u8 = null;
    var files: std.ArrayList([]const u8) = .empty;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const s = args[i];
        const more = i + 1 < args.len;
        if (std.mem.eql(u8, s, "--out") and more) {
            mode = .out;
            i += 1;
            dest = args[i];
        } else if (std.mem.eql(u8, s, "--check")) mode = .check else if (std.mem.eql(u8, s, "--gain")) mode = .gain else if (std.mem.eql(u8, s, "--window") and more) {
            i += 1;
            window = std.fmt.parseInt(usize, args[i], 10) catch return usage(out);
        } else if (std.mem.eql(u8, s, "--profile") and more) {
            i += 1;
            prof = args[i];
        } else if (std.mem.eql(u8, s, "--from") and more) {
            i += 1;
            from = args[i];
        } else if (std.mem.startsWith(u8, s, "--")) return usage(out) else try files.append(a, s);
    }
    switch (mode) {
        .none => return usage(out),
        .out => {
            if (files.items.len == 0) return usage(out);
            var h: ?xhot.Hot = null;
            for (files.items) |f| {
                const t = try load(io, a, f);
                if (h == null) h = try xhot.Hot.init(a, t.layers, t.experts);
                const pf = for (t.recs) |rc| (if (rc.prefill) break true) else false;
                try h.?.add(&t, pf);
                try out.print("{s}: {d} layers x {d} experts, {s} records\n", .{ f, t.layers, t.experts, if (pf) "prefill" else "all (no prefill)" });
            }
            const file = try std.Io.Dir.cwd().createFile(io, dest, .{ .truncate = true });
            defer file.close(io);
            var buf: [1 << 14]u8 = undefined;
            var w = file.writer(io, &buf);
            try h.?.write(&w.interface);
            try w.interface.flush();
            try out.print("wrote {s}; use it with ZINC_XPF_HOT={s}\n", .{ dest, dest });
        },
        .check => {
            if (files.items.len != 2) return usage(out);
            const ta = try load(io, a, files.items[0]);
            const tb = try load(io, a, files.items[1]);
            try check(a, &ta, &tb, window, out);
        },
        .gain => {
            if (files.items.len != 1) return usage(out);
            const tb = try load(io, a, files.items[0]);
            var h = try xhot.Hot.init(a, tb.layers, tb.experts);
            if (prof) |p| {
                const b = try std.Io.Dir.cwd().readFileAlloc(io, p, a, .unlimited);
                h = try xhot.Hot.parse(a, b);
            } else if (from) |f| {
                try h.add(&try load(io, a, f), false);
            } else return usage(out);
            if (h.layers != tb.layers or h.experts != tb.experts) return error.ShapeMismatch;
            try gain(a, &h, &tb, out);
        },
    }
    return 0;
}

fn usage(out: *std.Io.Writer) !u8 {
    try out.writeAll("usage: zn bench xhot --out P.zxh TRACE... | --check A B [--window N] | --gain B (--from A | --profile P)\n");
    return 2;
}

fn load(io: std.Io, a: std.mem.Allocator, path: []const u8) !rt.Trace {
    const b = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .unlimited);
    return rt.Trace.parse(a, b);
}

/// Each layer's choices in token order (k a token).
fn streams(a: std.mem.Allocator, t: *const rt.Trace) ![][]u16 {
    var ls = try a.alloc(std.ArrayList(u16), t.layers);
    for (ls) |*l| l.* = .empty;
    for (t.recs) |rc| if (rc.li < t.layers) {
        try ls[rc.li].appendSlice(a, t.ex[rc.at..][0 .. @as(usize, rc.rows) * t.k]);
    };
    const o = try a.alloc([]u16, t.layers);
    for (o, ls) |*s, *l| s.* = l.items;
    return o;
}

fn countWin(s: []const u16, E: usize, cnt: []u32) void {
    @memset(cnt, 0);
    for (s) |e| if (e < E) {
        cnt[e] += 1;
    };
}

/// The CPU's share of B's choices when A's coldest f of experts go to it.
fn check(a: std.mem.Allocator, ta: *const rt.Trace, tb: *const rt.Trace, window: usize, out: *std.Io.Writer) !void {
    if (ta.layers != tb.layers or ta.experts != tb.experts) return error.ShapeMismatch;
    const L = ta.layers;
    const E = ta.experts;
    var ha = try xhot.Hot.init(a, L, E);
    try ha.add(ta, false);
    var hb = try xhot.Hot.init(a, L, E);
    try hb.add(tb, false);
    const sb = try streams(a, tb);
    const fr = [_]usize{ 8, 4, 2 }; // E/8, E/4, E/2 on the CPU
    var glob: [3][3]f64 = @splat(@splat(0)); // [f][A on B, B on B, win: A, oracle]
    var win: [3][2]f64 = @splat(@splat(0));
    var nwin: f64 = 0;
    var overlap: f64 = 0;
    const ra = try a.alloc(u16, E);
    const rb = try a.alloc(u16, E);
    const rw = try a.alloc(u16, E);
    const cw = try a.alloc(u32, E);
    for (0..L) |l| {
        ha.rank(l, ra);
        hb.rank(l, rb);
        for (ra[0 .. E / 4]) |e| overlap += @floatFromInt(@intFromBool(std.mem.indexOfScalar(u16, rb[0 .. E / 4], e) != null));
        for (fr, 0..) |d, fi| {
            glob[fi][0] += xhot.tail(hb.row(l), ra, E - E / d);
            glob[fi][1] += xhot.tail(hb.row(l), rb, E - E / d);
        }
        const step = window * tb.k;
        var w: usize = 0;
        while (w + step <= sb[l].len) : (w += step) {
            countWin(sb[l][w..][0..step], E, cw);
            xhot.rankOf(cw, rw);
            for (fr, 0..) |d, fi| {
                win[fi][0] += xhot.tail(cw, ra, E - E / d);
                win[fi][1] += xhot.tail(cw, rw, E - E / d);
            }
            nwin += 1;
        }
    }
    const fl: f64 = @floatFromInt(L);
    try out.print("A's top quarter of experts holds {d:.0}% of B's top quarter (a layer, mean)\n", .{100 * overlap / fl / @as(f64, @floatFromInt(E / 4))});
    try out.print("the CPU's share of B's choices (%), its experts the coldest by:\n  experts  uniform  A on B   B on B   A, {d}-token chunks  each chunk's own\n", .{window});
    for (fr, 0..) |d, fi| {
        const nw = @max(nwin, 1);
        try out.print("  1/{d}   {d:>7.1}  {d:>7.1}  {d:>7.1}  {d:>12.1}  {d:>15.1}\n", .{ d, 100 / @as(f64, @floatFromInt(d)), 100 * glob[fi][0] / fl, 100 * glob[fi][1] / fl, 100 * win[fi][0] / nw, 100 * win[fi][1] / nw });
    }
    try out.writeAll("(A on B near B on B: hotness holds across the texts; near uniform: it does not)\n");
}

/// Modelled ms of a chunk's streamed-expert layers on B's chunks: experts in id order with
/// eg from uniform shares (today) vs hottest first by the profile, eg from its shares.
fn gain(a: std.mem.Allocator, h: *const xhot.Hot, tb: *const rt.Trace, out: *std.Io.Writer) !void {
    const L = tb.layers;
    const E = tb.experts;
    var s = shape;
    s.E = E;
    s.k = tb.k;
    const sb = try streams(a, tb);
    const uni = try a.alloc(f32, E);
    @memset(uni, 1 / @as(f32, @floatFromInt(E)));
    const base = xc.Cost.fromEnv();
    const hs = try a.alloc(f32, L * E);
    const rank = try a.alloc(u16, L * E);
    for (0..L) |l| {
        h.rank(l, rank[l * E ..][0..E]);
        xc.shares(h.row(l), rank[l * E ..][0..E], base.trust, hs[l * E ..][0..E]);
    }
    const id = try a.alloc(u16, E);
    for (id, 0..) |*v, e| v.* = @intCast(e);
    const cw = try a.alloc(u32, E);
    const m = try a.alloc(f32, E);
    const prev = try a.alloc(u32, L * E); // the last chunk's counts
    const ar = try a.alloc(u16, L * E); // ranked by the profile and the last chunk
    const as = try a.alloc(f32, L * E);
    const sc = try a.alloc(u32, E);
    const ps = try a.alloc(f32, E); // the profile's shares by id
    for ([_]f64{ base.trunk_us, 3.8 }, 0..) |tu, pass| {
        if (pass == 1 and tu == base.trunk_us) break;
        var c = base;
        c.trunk_us = tu;
        try out.print("modelled, {d} layers, trunk {d:.1} us a token; eg and ms a chunk: id order (today), hottest first by the profile, by the profile and the chunk before\n", .{ L, tu });
        for ([_]usize{ 256, 512, 1024, 2048, 4096 }) |n| {
            const eu = xc.pick(c, s, uni, n, 32);
            const ep = xc.pick(c, s, hs, n, 32);
            var t = [3]f64{ 0, 0, 0 };
            var nw: usize = 0;
            const step = n * tb.k;
            var w: usize = 0;
            while (w + step <= sb[0].len) : (w += step) {
                const ea = if (nw == 0) ep else blk: {
                    for (0..L) |l| {
                        const pr = prev[l * E ..][0..E];
                        var tot: f64 = 0;
                        for (pr) |v| tot += @floatFromInt(v);
                        for (rank[l * E ..][0..E], hs[l * E ..][0..E]) |e, v| ps[e] = v;
                        for (sc, pr, ps) |*o, v, p| o.* = @intFromFloat(1e6 * (p + @as(f64, @floatFromInt(v)) / @max(tot, 1)));
                        xhot.rankOf(sc, ar[l * E ..][0..E]);
                        xc.shares(sc, ar[l * E ..][0..E], 1, as[l * E ..][0..E]);
                    }
                    break :blk xc.pick(c, s, as, n, 32);
                };
                for (0..L) |l| {
                    if (w + step > sb[l].len) continue;
                    countWin(sb[l][w..][0..step], E, cw);
                    xc.shares(cw, id, 1, m);
                    t[0] += xc.layerMs(c, s, m, n, eu);
                    xc.shares(cw, rank[l * E ..][0..E], 1, m);
                    t[1] += xc.layerMs(c, s, m, n, ep);
                    xc.shares(cw, if (nw == 0) rank[l * E ..][0..E] else ar[l * E ..][0..E], 1, m);
                    t[2] += xc.layerMs(c, s, m, n, ea);
                    @memcpy(prev[l * E ..][0..E], cw);
                }
                nw += 1;
            }
            if (nw == 0) {
                try out.print("  {d:>5}: trace too short\n", .{n});
                continue;
            }
            const f: f64 = @floatFromInt(nw);
            try out.print("  {d:>5}  {d:>3} {d:>7.1}   {d:>3} {d:>7.1} ({d:>5.1}%)   {d:>7.1} ({d:>5.1}%)\n", .{ n, eu, t[0] / f, ep, t[1] / f, 100 * (t[0] - t[1]) / t[0], t[2] / f, 100 * (t[0] - t[2]) / t[0] });
        }
    }
    try out.writeAll("(every layer as a GDN layer; attention layers hide more of the copy)\n");
}
