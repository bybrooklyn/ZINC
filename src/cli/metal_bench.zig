//! `zn metal-check --bench`: the decode expert phase on random experts in the real shapes
//! (gate_up BP3 1024x2048, down Q4 2048x512, 8 of 64 a layer, 4 layers: past the caches),
//! on the Apple GPU (k_mx_sel over the host block wrapped in place) and on the CPU
//! (bpx.experts on the same bytes). The GPU runs the matrices only, no silu or requantization.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const bpx = @import("../engine/bpx.zig");
const Pool = @import("../engine/pool.zig").Pool;
const os = @import("../sys/os.zig");

const H = 2048;
const I = 512;
const E = 64;
const L = 4;
const K = 8;
const steps = 200; // layers a timing
const gu_b = 2 * I / 8 * (H / 128) * 384; // one expert's gate_up tiles
const dn_b = H / 8 * (I / 128) * 512;
const gu_s = 2 * I * (H / 128); // its scales (u16)
const dn_s = H * (I / 128);

fn up(comptime T: type, v: []const T) !hal.DevPtr {
    const d = try B.alloc(@max(16, v.len * @sizeOf(T)));
    try B.upload(d, std.mem.sliceAsBytes(v), null);
    return d;
}

fn launch(f: hal.Func, grid: [3]u32, args: anytype) !void {
    var vals: [args.len]u64 = @splat(0);
    var ptrs: [args.len]?*anyopaque = undefined;
    inline for (0..args.len) |i| {
        const v = args[i];
        @memcpy(std.mem.asBytes(&vals[i])[0..@sizeOf(@TypeOf(v))], std.mem.asBytes(&v));
        ptrs[i] = &vals[i];
    }
    try B.launch(f, grid, .{ 32, 1, 1 }, 0, null, &ptrs);
}

pub fn run(io: std.Io, a: std.mem.Allocator, mod: hal.Module, out: *std.Io.Writer) !void {
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    // a layer: E gate_up experts back to back, then E down experts
    const lb = E * (gu_b + dn_b);
    const host = try a.alignedAlloc(u8, .fromByteUnits(16384), std.mem.alignForward(usize, L * lb + 64, 16384));
    rnd.bytes(host);
    const sc = try a.alloc(u16, L * E * (gu_s + dn_s));
    @memset(sc, @bitCast(@as(f16, 0.01)));
    if (!B.hostRegister(host)) return error.HostRegisterFailed;
    defer B.hostUnregister(host);
    const dsc = try up(u16, sc);

    const x = try a.alloc(f32, K * H);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    const aq = try a.alloc(i8, K * H);
    const sum = try a.alloc(i32, K * H / 64);
    const as = try a.alloc(f32, K * H / 64);
    for (0..K) |k| bpx.quantAct(x[k * H ..][0..H], aq[k * H ..][0..H], sum[k * H / 64 ..][0 .. H / 64], as[k * H / 64 ..][0 .. H / 64]);
    const daq = try up(i8, aq);
    const dsum = try up(i32, sum);
    const das = try up(f32, as);
    const dy = try B.alloc(K * H * 4);

    // each layer's 8 experts, distinct, for every step
    const sel = try a.alloc(u32, steps * K);
    for (0..steps) |s| {
        var used: [E]bool = @splat(false);
        for (sel[s * K ..][0..K]) |*e| {
            var v = rnd.uintLessThan(u32, E);
            while (used[v]) v = rnd.uintLessThan(u32, E);
            used[v] = true;
            e.* = v;
        }
    }
    const dsel = try up(u32, sel);
    const f = try B.getFunc(mod, "k_mx_sel");
    const one = struct {
        /// d: scales, aq, sums, act scales, sel, y
        fn layer(fx: hal.Func, h: []u8, d: [6]hal.DevPtr, s: usize) !void {
            const l = s % L;
            const base: hal.DevPtr = @intFromPtr(h.ptr + l * lb);
            const sbase = d[0] + l * E * (gu_s + dn_s) * 2;
            const sp = d[4] + s * K * 4;
            // gate_up: x shared by the 8; down: each its own h (astride I)
            try launch(fx, .{ 2 * I / 8, K, 1 }, .{ base, sbase, d[1], d[2], d[3], d[5], sp, @as(u32, 3), @as(u32, 2 * I), @as(u32, H / 128), @as(u64, gu_b), @as(u64, gu_s), @as(u32, 0) });
            try launch(fx, .{ H / 8, K, 1 }, .{ base + E * gu_b, sbase + E * gu_s * 2, d[1], d[2], d[3], d[5], sp, @as(u32, 4), @as(u32, H), @as(u32, I / 128), @as(u64, dn_b), @as(u64, dn_s), @as(u32, I) });
        }
    };
    const d: [6]hal.DevPtr = .{ dsc, daq, dsum, das, dsel, dy };
    const layer_mb = @as(f64, @floatFromInt(K * (gu_b + dn_b + 2 * (gu_s + dn_s)))) / 1e6;
    try out.print("decode expert phase, {d} random experts a layer ({d:.1} MB), {d} MB of experts; best of 5\n", .{ K, layer_mb, L * lb >> 20 });

    for (0..2) |w| try one.layer(f, host, d, w); // warm: pipeline and page tables
    try B.syncStream(null);
    var best = [2]f64{ 1e30, 1e30 };
    for (0..5) |_| for (0..2) |mode| {
        const t0 = os.monoNs();
        for (0..steps) |s| {
            try one.layer(f, host, d, s);
            if (mode == 1) try B.syncStream(null);
        }
        try B.syncStream(null);
        best[mode] = @min(best[mode], @as(f64, @floatFromInt(os.monoNs() - t0)) / 1e3 / steps);
    };
    for (best, [_][]const u8{ "queued", "a sync each layer" }) |us, what|
        try out.print("  GPU k_mx_sel, {s: <18}: {d:>7.1} us a layer ({d:>5.1} GB/s; x40 = {d:.1} ms a token)\n", .{ what, us, layer_mb * 1e3 / us, us * 40 / 1e3 });
    try out.flush();

    // the CPU on the same bytes
    const gus = try a.alloc(bpx.XMat, L * E);
    const dns = try a.alloc(bpx.XMat, L * E);
    for (0..L) |l| for (0..E) |e| {
        const base = host.ptr + l * lb;
        const s = sc.ptr + l * E * (gu_s + dn_s);
        gus[l * E + e] = .init(.bp3, 2 * I, H, base + e * gu_b, s + e * gu_s);
        dns[l * E + e] = .init(.q4, H, I, base + E * gu_b + e * dn_b, s + E * gu_s + e * dn_s);
    };
    const gu = try a.alloc(f32, K * 2 * I);
    const y = try a.alloc(f32, K * H);
    for ([_]usize{ os.defaultThreads(), std.Thread.getCpuCount() catch 4 }) |threads| {
        const pool = try Pool.create(a, io, threads);
        defer pool.destroy();
        var cbest: f64 = 1e30;
        for (0..5) |_| {
            const t0 = os.monoNs();
            for (0..steps) |s| {
                const l = s % L;
                const layer: bpx.Layer = .{ .gu = gus[l * E ..][0..E], .dn = dns[l * E ..][0..E] };
                bpx.experts(pool, layer, sel[s * K ..][0..K], aq[0..H], sum[0 .. H / 64], as[0 .. H / 64], I, H, 2, gu, y);
            }
            cbest = @min(cbest, @as(f64, @floatFromInt(os.monoNs() - t0)) / 1e3 / steps);
        }
        try out.print("  CPU {s} {d: >2} threads   : {d:>7.1} us a layer ({d:>5.1} GB/s; x40 = {d:.1} ms a token)\n", .{ @tagName(@import("../cpu/kern.zig").active().isa), threads, cbest, layer_mb * 1e3 / cbest, cbest * 40 / 1e3 });
        try out.flush();
    }
}
