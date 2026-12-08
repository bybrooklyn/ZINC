//! The skinny multiplies (rounds) give each row's floats exactly as a one-row matvec does.
const std = @import("std");
const testing = std.testing;
const Mat = @import("mat.zig").Mat;
const gpu_zig = @import("gpu.zig");
const Gpu = gpu_zig.Gpu;
const descr = @import("descr.zig");
const sf = @import("../pack/safetensors.zig");

const Up = enum { q8, q8g5, q8g4, q8f, bf16, f16, f32 };

/// mmDev of n rows against n mvDev calls (int8 x made by quantX, as the step's are).
fn check(gpu: *Gpu, a: std.mem.Allocator, rnd: std.Random, up: Up, rows: usize, cols: usize) !void {
    const raw = try a.alloc(u16, rows * cols);
    for (raw) |*v| v.* = sf.f32ToBf16(rnd.floatNorm(f32));
    var m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    switch (up) {
        .q8 => try gpu.uploadQ8(m),
        .q8g5 => try gpu.uploadQ8G(m, 5, true),
        .q8g4 => try gpu.uploadQ8G(m, 4, true),
        .q8f => try gpu.uploadQ8G(m, 6, true),
        .bf16 => try gpu.upload(m),
        .f16, .f32 => {
            const f = try a.alloc(f32, rows * cols);
            for (f, raw) |*o, r| o.* = @bitCast(@as(u32, r) << 16);
            if (up == .f32) {
                m = .{ .enc = .f32, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(f) };
            } else {
                const h = try a.alloc(f16, rows * cols);
                for (h, f) |*o, v| o.* = @floatCast(v);
                m = .{ .enc = .f16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(h) };
            }
            try gpu.upload(m);
        },
    }
    const n_max = gpu_zig.skinny_max;
    const xh = try a.alloc(f32, n_max * cols);
    for (xh) |*v| v.* = rnd.floatNorm(f32);
    const X = try gpu.allocF32(n_max * cols);
    defer gpu.freeDev(X);
    const Y = try gpu.allocF32(n_max * rows);
    defer gpu.freeDev(Y);
    const x1 = try gpu.allocF32(cols);
    defer gpu.freeDev(x1);
    defer gpu.dropSlots(); // 8 slots only
    try gpu.put(X, xh);
    const want = try a.alloc(f32, n_max * rows);
    for (0..n_max) |t| {
        try gpu.copy(x1, X + t * cols * 4, cols);
        try gpu.quantX(x1, cols);
        try gpu.mvDev(m, x1, Y + t * rows * 4);
    }
    try gpu.get(want, Y);
    const got = try a.alloc(f32, n_max * rows);
    for ([_]usize{ 2, 3, 9, n_max }) |n| {
        try gpu.mmDev(m, n, X, Y);
        try gpu.get(got[0 .. n * rows], Y);
        try testing.expectEqualSlices(f32, want[0 .. n * rows], got[0 .. n * rows]);
    }
}

/// The shared expert's gate and up (512 rows each, 1024 together: a warp a row, not a block).
fn group(gpu: *Gpu, a: std.mem.Allocator, rnd: std.Random) !void {
    const rows = 512;
    const cols = 2048;
    var ms: [2]Mat = undefined;
    for (&ms) |*m| {
        const raw = try a.alloc(u16, rows * cols);
        for (raw) |*v| v.* = sf.f32ToBf16(rnd.floatNorm(f32));
        m.* = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    }
    try gpu.uploadQ8Many(&ms);
    const n = 3;
    const xh = try a.alloc(f32, n * cols);
    for (xh) |*v| v.* = rnd.floatNorm(f32);
    const X = try gpu.allocF32(n * cols);
    defer gpu.freeDev(X);
    const x1 = try gpu.allocF32(cols);
    defer gpu.freeDev(x1);
    const Y = try gpu.allocF32(n * 2 * rows);
    defer gpu.freeDev(Y);
    defer gpu.dropSlots();
    try gpu.put(X, xh);
    const want = try a.alloc(f32, n * 2 * rows);
    for (0..n) |t| {
        try gpu.copy(x1, X + t * cols * 4, cols);
        try gpu.quantX(x1, cols);
        try gpu.mvDevMany(&ms, x1, Y + t * 2 * rows * 4);
    }
    try gpu.get(want, Y);
    const got = try a.alloc(f32, n * rows);
    for (ms, 0..) |m, k| {
        try gpu.mmDev(m, n, X, Y);
        try gpu.get(got, Y);
        for (0..n) |t| try testing.expectEqualSlices(f32, want[(t * 2 + k) * rows ..][0..rows], got[t * rows ..][0..rows]);
    }
}

test "skinny multiplies: each row's floats are the one-row matvec's, every format and kernel" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (@import("../gpu/hal.zig").metal) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x5c1);
    gpu.act8 = true;
    defer gpu.dropSlots();
    // the model's widths (shape-specialized kernels), then the generic ones
    for ([_]?*const descr.Desc{ &descr.qwen4_35b_a3b, null }) |model| {
        gpu.spec.model = model;
        inline for (comptime descr.qwen4_35b_a3b.widths()) |w| {
            for ([_]usize{ 37, 1030 }) |rows| for ([_]Up{ .q8, .q8g5, .bf16 }) |up| {
                try check(gpu, arena.allocator(), prng.random(), up, rows, w);
            };
        }
    }
    for ([_]usize{ 64, 192 }) |cols| for ([_]Up{ .q8, .q8g4, .q8f, .bf16, .f16, .f32 }) |up| {
        try check(gpu, arena.allocator(), prng.random(), up, 1030, cols);
    };
    for ([_]usize{ 1, 17, 36 }) |cols| for ([_]Up{ .bf16, .f16, .f32 }) |up| {
        try check(gpu, arena.allocator(), prng.random(), up, 5, cols);
    };
    // a group (the step runs it whole): each member alone in a round sums as the group
    gpu.spec.model = &descr.qwen4_35b_a3b;
    try group(gpu, arena.allocator(), prng.random());
    gpu.act8 = false; // int8 weights with float x
    try check(gpu, arena.allocator(), prng.random(), .q8, 300, 2048);
    try testing.expect(!gpu.failed);
}
