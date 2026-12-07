const std = @import("std");
const testing = std.testing;
const Mat = @import("mat.zig").Mat;
const gpu_zig = @import("gpu.zig");
const Gpu = gpu_zig.Gpu;
const safetensors = @import("../pack/safetensors.zig");

fn gpuOrSkip() !*Gpu {
    return Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
}

/// The int8 row with a scale per 2^gl as floats (the scalar reference).
fn dequant(q: []const u8, cols: usize, gl: u8, out: []f32) void {
    for (out, 0..) |*o, i| {
        const sc: f16 = @bitCast(std.mem.readInt(u16, q[cols + 2 * (i >> @intCast(gl)) ..][0..2], .little));
        o.* = @as(f32, @floatFromInt(@as(i8, @bitCast(q[i])))) * @as(f32, sc);
    }
}

fn bf16Mat(a: std.mem.Allocator, rnd: std.Random, rows: usize, cols: usize) !Mat {
    const raw = try a.alloc(u8, rows * cols * 2);
    for (std.mem.bytesAsSlice(u16, raw)) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
    return .{ .enc = .bf16, .rows = rows, .cols = cols, .data = raw };
}

test "int8 per 16/32/64 kernels match the scalar reference: warp, block, batch" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x9816);
    const rnd = prng.random();
    for ([_]u8{ 4, 5, 6 }) |gl| for ([_]usize{ 64, 2048 }) |cols| for ([_]usize{ 3, 1030 }) |rows| {
        const m = try bf16Mat(a, rnd, rows, cols);
        try gpu.uploadQ8G(m, gl, true);
        const n = 3;
        const x = try a.alloc(f32, n * cols);
        for (x) |*v| v.* = rnd.floatNorm(f32);
        const want = try a.alloc(f32, n * rows);
        const w = try a.alloc(f32, cols);
        const tmp = try a.alloc(f32, cols);
        const q = try a.alloc(u8, Gpu.q8gRowBytes(cols, gl));
        for (0..rows) |r| {
            m.row(r, tmp);
            @memset(q, 0);
            gpu_zig.quantRowQ8G(tmp, q, @as(usize, 1) << @intCast(gl));
            dequant(q, cols, gl, w);
            for (0..n) |t| {
                var s: f64 = 0;
                for (w, x[t * cols ..][0..cols]) |wi, xi| s += wi * xi;
                want[t * rows + r] = @floatCast(s);
            }
        }
        const got = try a.alloc(f32, n * rows);
        for ([_]@TypeOf(gpu.kind){ .warp, .block }) |kind| {
            gpu.kind = kind;
            try testing.expect(gpu.matvec(m, x[0..cols], got[0..rows]));
            for (want[0..rows], got[0..rows]) |e, g| try testing.expectApproxEqAbs(e, g, 1e-4 * @max(1.0, @abs(e)));
        }
        try testing.expect(gpu.matmat(m, n, x, got));
        for (want, got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-4 * @max(1.0, @abs(e)));
    };
}

test "mvDevMany runs int8, fine int8 and bf16 groups each as one launch, outputs in order" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x9817);
    const rnd = prng.random();
    const cols = 256;
    var ms: [6]Mat = undefined;
    for (&ms, [_]usize{ 40, 24, 8, 8, 16, 4 }) |*m, r| m.* = try bf16Mat(a, rnd, r, cols);
    try gpu.uploadQ8Many(ms[0..2]);
    try gpu.uploadMany(ms[2..4]);
    try gpu.uploadQ8ManyG(ms[4..6], 5, true);
    const x = try a.alloc(f32, cols);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    const dx = try gpu.allocF32(cols);
    defer gpu.freeDev(dx);
    const dy = try gpu.allocF32(100);
    defer gpu.freeDev(dy);
    try gpu.put(dx, x);
    const l0 = gpu.launches;
    try gpu.mvDevMany(&ms, dx, dy);
    try testing.expectEqual(@as(u64, 3), gpu.launches - l0);
    const got = try a.alloc(f32, 100);
    try gpu.get(got, dy);
    var off: usize = 0;
    const row = try a.alloc(f32, cols);
    for (ms, 0..) |m, i| {
        for (0..m.rows) |r| {
            m.row(r, row);
            var s: f32 = 0;
            for (row, x) |wi, xi| s += wi * xi;
            const tol: f32 = if (i >= 2 and i < 4) 1e-3 else 0.03 * @sqrt(@as(f32, cols));
            try testing.expectApproxEqAbs(s, got[off + r], tol);
        }
        off += m.rows;
    }
}

/// Heavy-tailed: a normal over the root of a chi-square with 3 degrees of freedom.
fn heavy(rnd: std.Random) f32 {
    var c: f32 = 0;
    for (0..3) |_| {
        const z = rnd.floatNorm(f32);
        c += z * z;
    }
    return rnd.floatNorm(f32) / @sqrt(c / 3);
}

fn quantX(x: []const f32, g: usize, out: []f32) void {
    var i: usize = 0;
    while (i < x.len) : (i += g) {
        var m: f32 = 0;
        for (x[i..][0..g]) |v| m = @max(m, @abs(v));
        const s = m / 127;
        for (x[i..][0..g], out[i..][0..g]) |v, *o| o.* = if (s > 0) @round(v / s) * s else 0;
    }
}

test "int8 per 32 with float activations: well under q8r64's error on heavy-tailed rows" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x9818);
    const rnd = prng.random();
    const rows = 64;
    const cols = 2048;
    const w = try a.alloc(f32, cols);
    defer a.free(w);
    const x = try a.alloc(f32, cols);
    defer a.free(x);
    const xq = try a.alloc(f32, cols);
    defer a.free(xq);
    const d64 = try a.alloc(f32, cols);
    defer a.free(d64);
    const d32 = try a.alloc(f32, cols);
    defer a.free(d32);
    var q: [cols + cols / 8 + 16]u8 = undefined;
    // activations: heavy tails and a few large channels (as the HC streams have)
    for (x, 0..) |*v, i| v.* = heavy(rnd) * @as(f32, if (i % 97 == 0) 8 else 1);
    quantX(x, 64, xq);
    var e64: f64 = 0;
    var e32: f64 = 0;
    var ref: f64 = 0;
    for (0..rows) |_| {
        for (w) |*v| v.* = heavy(rnd);
        @memset(&q, 0);
        gpu_zig.quantRowQ8G(w, q[0..Gpu.q8gRowBytes(cols, 6)], 64);
        dequant(&q, cols, 6, d64);
        @memset(&q, 0);
        gpu_zig.quantRowQ8G(w, q[0..Gpu.q8gRowBytes(cols, 5)], 32);
        dequant(&q, cols, 5, d32);
        var y: f64 = 0;
        var y64: f64 = 0;
        var y32: f64 = 0;
        for (0..cols) |i| {
            y += w[i] * x[i];
            y64 += d64[i] * xq[i];
            y32 += d32[i] * x[i];
        }
        ref += y * y;
        e64 += (y64 - y) * (y64 - y);
        e32 += (y32 - y) * (y32 - y);
    }
    const r64 = @sqrt(e64 / ref);
    const r32 = @sqrt(e32 / ref);
    try testing.expect(r32 < 0.6 * r64);
}

test "class sizes of the tiny model: int8 <= fine int8 <= bf16 and a scale" {
    const gpa = testing.allocator;
    const model_zig = @import("model.zig");
    const tiny = @import("testdata.zig");
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const zs = model_zig.offload.classSizes(&model);
    for (zs) |z| try testing.expect(z.q8 <= z.fine and z.fine <= z.bf16 + z.bf16 / 2);
    try testing.expect(zs[@backingInt(model_zig.gpu_prec.Class.hyper_down)].bf16 > 0);
}

test "fine regions take float activations with act8 on: mvDev and the prefill multiply" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    gpu.act8 = true;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x9819);
    const rnd = prng.random();
    const rows = 1030;
    const cols = 2048;
    const n = 3;
    const x = try a.alloc(f32, n * cols);
    for (x, 0..) |*v, i| v.* = rnd.floatNorm(f32) * @as(f32, if (i % 97 == 0) 30 else 1);
    const dx = try gpu.allocF32(n * cols);
    defer gpu.freeDev(dx);
    const dy = try gpu.allocF32(n * rows);
    defer gpu.freeDev(dy);
    try gpu.put(dx, x);
    try gpu.quantX(dx, cols); // an int8 copy exists: fine regions must not read it
    const got = try a.alloc(f32, n * rows);
    const w = try a.alloc(f32, cols);
    const tmp = try a.alloc(f32, cols);
    for ([_]u8{ 5, 6 }) |gl| {
        const m = try bf16Mat(a, rnd, rows, cols);
        try gpu.uploadQ8G(m, gl, true);
        const q = try a.alloc(u8, Gpu.q8gRowBytes(cols, gl));
        const want = try a.alloc(f32, n * rows);
        for (0..rows) |r| {
            m.row(r, tmp);
            @memset(q, 0);
            gpu_zig.quantRowQ8G(tmp, q, @as(usize, 1) << @intCast(gl));
            dequant(q, cols, gl, w);
            for (0..n) |t| {
                var s: f64 = 0;
                for (w, x[t * cols ..][0..cols]) |wi, xi| s += wi * xi;
                want[t * rows + r] = @floatCast(s);
            }
        }
        try gpu.mvDev(m, dx, dy);
        try gpu.get(got[0..rows], dy);
        for (want[0..rows], got[0..rows]) |e, g| try testing.expectApproxEqAbs(e, g, 1e-4 * @max(1.0, @abs(e)));
        try gpu.mmDev(m, n, dx, dy);
        try gpu.get(got, dy);
        for (want, got) |e, g| try testing.expectApproxEqAbs(e, g, 1e-4 * @max(1.0, @abs(e)));
    }
}
