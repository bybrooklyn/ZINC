const std = @import("std");

pub inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

pub inline fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

pub inline fn softplus(x: f32) f32 {
    return if (x > 20.0) x else std.math.log1p(@exp(x));
}

pub fn dot(a: []const f32, b: []const f32) f32 {
    var sum: f32 = 0.0;
    for (a, b) |x, y| sum += x * y;
    return sum;
}

pub fn axpy(a: f32, x: []const f32, y: []f32) void {
    for (x, y) |xv, *yv| yv.* += a * xv;
}

pub fn l2Normalize(x: []f32, scale: f32) void {
    var ss: f32 = 0.0;
    for (x) |v| ss += v * v;
    const inv = scale / @sqrt(ss + 1e-6);
    for (x) |*v| v.* *= inv;
}

pub fn rmsNorm(x: []f32, w1p: []const f32, eps: f32) void {
    var ss: f32 = 0.0;
    for (x) |v| ss += v * v;
    const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, w1p) |*v, w| v.* = v.* * inv * w;
}

pub fn groupRms(x: []const f32, w1p: []const f32, group: usize, eps: f32, out: []f32) void {
    var g: usize = 0;
    while (g < x.len) : (g += group) {
        var ss: f32 = 0.0;
        for (x[g..][0..group]) |v| ss += v * v;
        const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(group)) + eps);
        for (x[g..][0..group], w1p[g..][0..group], out[g..][0..group]) |v, w, *o| o.* = v * inv * w;
    }
}

pub fn rotate(x: []f32, cos: []const f32, sin: []const f32) void {
    const half = x.len / 2;
    for (0..half) |i| {
        const a = x[i];
        const b = x[i + half];
        x[i] = a * cos[i] - b * sin[i];
        x[i + half] = b * cos[i] + a * sin[i];
    }
}

pub fn selectTopK(scores: []const f32, out: []u32) void {
    const k = out.len;
    std.debug.assert(k <= scores.len);
    if (k == 0) return;
    const worse = struct {
        fn f(s: []const f32, a: u32, b: u32) bool {
            return s[a] < s[b] or (s[a] == s[b] and a > b);
        }
    }.f;
    const siftDown = struct {
        fn f(s: []const f32, heap: []u32, start: usize) void {
            var i = start;
            while (true) {
                var m = i;
                const l = 2 * i + 1;
                const r = l + 1;
                if (l < heap.len and worse(s, heap[l], heap[m])) m = l;
                if (r < heap.len and worse(s, heap[r], heap[m])) m = r;
                if (m == i) return;
                std.mem.swap(u32, &heap[i], &heap[m]);
                i = m;
            }
        }
    }.f;
    for (out, 0..) |*o, i| o.* = @intCast(i);
    var i = k / 2;
    while (i > 0) {
        i -= 1;
        siftDown(scores, out, i);
    }
    for (k..scores.len) |j| {
        const cand: u32 = @intCast(j);
        if (worse(scores, out[0], cand)) {
            out[0] = cand;
            siftDown(scores, out, 0);
        }
    }
    std.mem.sort(u32, out, {}, std.sort.asc(u32));
}

test "selectTopK picks the largest scores, lower index on ties" {
    var out: [3]u32 = undefined;
    selectTopK(&.{ 0.1, 0.9, 0.5, 0.9, -1.0, 0.7 }, &out);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 5 }, &out);
    selectTopK(&.{ 0.0, 0.0, 0.0, 0.0 }, out[0..2]);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, out[0..2]);
    selectTopK(&.{ 3.0, 1.0 }, out[0..2]);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, out[0..2]);
}
