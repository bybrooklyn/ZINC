//! image.zig's bicubic resize, fast: coefficients once per axis, rows across threads, the
//! vertical pass over whole rows (it vectorizes). Integer math, so bit-exact with the
//! one-axis-at-a-time oracle (image.resampleAxis).
const std = @import("std");

/// Torchvision's i16 coefficients of one axis: output o reads taps[o * max_taps ..][0..len[o]]
/// from input start[o].
pub const Coefs = struct {
    start: []usize,
    len: []usize,
    taps: []i16,
    max_taps: usize,
    precision: u5,
    unit: i32,

    pub fn deinit(c: Coefs, a: std.mem.Allocator) void {
        a.free(c.start);
        a.free(c.len);
        a.free(c.taps);
    }
};

/// Keys cubic with a = -0.5 (PIL's and torchvision's antialiased bicubic).
fn cubic(x: f64) f64 {
    const a: f64 = -0.5;
    const t = @abs(x);
    if (t < 1) return ((a + 2) * t - (a + 3)) * t * t + 1;
    if (t < 2) return (((t - 5) * t + 8) * t - 4) * a;
    return 0;
}

/// The support widens when downsampling; the most fractional bits that keep the rounded
/// coefficients in i16.
pub fn coefs(a: std.mem.Allocator, n_in: usize, n_out: usize) !Coefs {
    const scale = @as(f64, @floatFromInt(n_in)) / @as(f64, @floatFromInt(n_out));
    const fs = @max(scale, 1.0);
    const support = 2.0 * fs;
    const max_taps = @as(usize, @intFromFloat(@ceil(support))) * 2 + 1;
    const start = try a.alloc(usize, n_out);
    errdefer a.free(start);
    const len = try a.alloc(usize, n_out);
    errdefer a.free(len);
    const w = try a.alloc(f64, n_out * max_taps);
    defer a.free(w);
    var max_weight: f64 = 0;
    for (0..n_out) |o| {
        const center = (@as(f64, @floatFromInt(o)) + 0.5) * scale;
        const lo: usize = @intFromFloat(@max(0, @floor(center - support + 0.5)));
        const hi: usize = @min(n_in, @as(usize, @intFromFloat(@max(0, @floor(center + support + 0.5)))));
        start[o] = lo;
        len[o] = hi - lo;
        const row = w[o * max_taps ..][0 .. hi - lo];
        var total: f64 = 0;
        for (row, lo..) |*e, i| {
            e.* = cubic((@as(f64, @floatFromInt(i)) - center + 0.5) / fs);
            total += e.*;
        }
        for (row) |*e| {
            e.* /= total;
            max_weight = @max(max_weight, e.*);
        }
    }
    var precision: u5 = 1;
    var unit: i32 = 2;
    while (precision < 22 and max_weight * @as(f64, @floatFromInt(unit * 2)) < 32767.5) {
        precision += 1;
        unit *= 2;
    }
    const taps = try a.alloc(i16, n_out * max_taps);
    for (0..n_out) |o| for (0..len[o]) |k| {
        taps[o * max_taps + k] = @intFromFloat(@round(w[o * max_taps + k] * @as(f64, @floatFromInt(unit))));
    };
    return .{ .start = start, .len = len, .taps = taps, .max_taps = max_taps, .precision = precision, .unit = unit };
}

const max_threads = 8;

/// f(ctx, lo, hi, thread) over 0..n split across up to 8 threads (this one included).
pub fn par(n: usize, ctx: anytype, comptime f: fn (@TypeOf(ctx), usize, usize, usize) void) void {
    const cpus = std.Thread.getCpuCount() catch 1;
    const nt = @max(1, @min(max_threads, cpus, n / 16));
    var ts: [max_threads]?std.Thread = @splat(null);
    const step = (n + nt - 1) / nt;
    for (1..nt) |i| {
        const lo = @min(n, i * step);
        const hi = @min(n, lo + step);
        ts[i] = std.Thread.spawn(.{}, f, .{ ctx, lo, hi, i }) catch blk: {
            f(ctx, lo, hi, i);
            break :blk null;
        };
    }
    f(ctx, 0, @min(n, step), 0);
    for (ts) |t| if (t) |x| x.join();
}

fn clamp8(v: i32, p: u5) u8 {
    return @intCast(std.math.clamp(v >> p, 0, 255));
}

const Job = struct {
    rgb: []const u8,
    h: usize,
    w: usize,
    th: usize,
    tw: usize,
    cx: Coefs,
    cy: Coefs,
    mid: []u8, // planar 3 x h x tw
    out: []u8, // planar 3 x th x tw
    acc: []i32, // tw a thread

    /// Rows lo..hi across: interleaved RGB in, planar out.
    fn across(j: *const Job, lo: usize, hi: usize, _: usize) void {
        const c = j.cx;
        for (lo..hi) |y| {
            const src = j.rgb[y * j.w * 3 ..][0 .. j.w * 3];
            for (0..j.tw) |o| {
                const taps = c.taps[o * c.max_taps ..][0..c.len[o]];
                const s = src[c.start[o] * 3 ..];
                var sum = [3]i32{ c.unit >> 1, c.unit >> 1, c.unit >> 1 };
                for (taps, 0..) |t, k| for (0..3) |ch| {
                    sum[ch] += @as(i32, t) * s[k * 3 + ch];
                };
                for (0..3) |ch| j.mid[(ch * j.h + y) * j.tw + o] = clamp8(sum[ch], c.precision);
            }
        }
    }

    /// Output rows lo..hi down: each a weighted sum of whole rows of mid.
    fn down(j: *const Job, lo: usize, hi: usize, t: usize) void {
        const c = j.cy;
        const tw = j.tw;
        const acc = j.acc[t * tw ..][0..tw];
        for (lo..hi) |o| for (0..3) |ch| {
            @memset(acc, c.unit >> 1);
            for (c.taps[o * c.max_taps ..][0..c.len[o]], c.start[o]..) |tap, i| {
                const row = j.mid[(ch * j.h + i) * tw ..][0..tw];
                for (acc, row) |*s, p| s.* += @as(i32, tap) * p;
            }
            for (j.out[(ch * j.th + o) * tw ..][0..tw], acc) |*d, s| d.* = clamp8(s, c.precision);
        };
    }
};

/// Interleaved RGB8 h x w -> planar RGB8 3 x th x tw.
pub fn resize(a: std.mem.Allocator, rgb: []const u8, h: usize, w: usize, th: usize, tw: usize) ![]u8 {
    const cx = try coefs(a, w, tw);
    defer cx.deinit(a);
    const cy = try coefs(a, h, th);
    defer cy.deinit(a);
    const mid = try a.alloc(u8, 3 * h * tw);
    defer a.free(mid);
    const acc = try a.alloc(i32, max_threads * tw);
    defer a.free(acc);
    const out = try a.alloc(u8, 3 * th * tw);
    const j: Job = .{ .rgb = rgb, .h = h, .w = w, .th = th, .tw = tw, .cx = cx, .cy = cy, .mid = mid, .out = out, .acc = acc };
    par(h, &j, Job.across);
    par(th, &j, Job.down);
    return out;
}
