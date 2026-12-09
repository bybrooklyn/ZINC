//! Every kernel table this CPU runs against the scalar oracles, bit for bit.
const std = @import("std");
const t = std.testing;
const kern = @import("kern.zig");
const xmat = @import("../engine/xmat.zig");
const Kind = xmat.Kind;

fn same(want: []const f32, got: []const f32) !void {
    try t.expectEqualSlices(u32, @ptrCast(want), @ptrCast(got));
}

test "activation quantization: every table gives the scalar bytes" {
    var prng = std.Random.DefaultPrng.init(31);
    const rnd = prng.random();
    var buf: [5]*const kern.Table = undefined;
    for ([_]usize{ 128, 200, 512, 2048 }) |cols| {
        var x: [2048]f32 = undefined;
        for (x[0..cols]) |*v| v.* = rnd.floatNorm(f32) * 3;
        x[5] = 0.5 * 127.0 / 127.0; // halves round away from zero
        @memset(x[64..128], 0); // an all-zero group
        const na = 2 * ((cols + 127) / 128);
        var aq0: [2048]i8 = undefined;
        var s0: [32]i32 = undefined;
        var c0: [32]f32 = undefined;
        kern.scalar.act(&x, cols, &aq0, &s0, &c0);
        for (kern.available(&buf)) |k| {
            var aq: [2048]i8 = undefined;
            var s: [32]i32 = undefined;
            var c: [32]f32 = undefined;
            k.act(&x, cols, &aq, &s, &c);
            try t.expectEqualSlices(i8, aq0[0 .. na * 64], aq[0 .. na * 64]);
            try t.expectEqualSlices(i32, s0[0..na], s[0..na]);
            try t.expectEqualSlices(u32, @ptrCast(c0[0..na]), @ptrCast(c[0..na]));
        }
    }
}

fn gemv(k: *const kern.Table, m: *const xmat.XMat, aq: [*]const i8, s: [*]const i32, c: [*]const f32, y: [*]f32) void {
    switch (m.kind) {
        .bp2 => k.bp2(&m.asBp2(), aq, s, c, y),
        .bp3 => k.bp3(&m.asBp3(), aq, s, c, y),
        .q4 => k.q4(&m.asQ4(), aq, s, c, y),
        .q8 => k.q8(&m.asQ8(), aq, s, c, y),
        .tcq3 => k.tcq3(&m.asTcq(), aq, s, c, y),
    }
}

fn gemm(k: *const kern.Table, m: *const xmat.XMat, n: usize, aq: [*]const [*]const i8, s: [*]const [*]const i32, c: [*]const [*]const f32, y: [*]const [*]f32) bool {
    switch (m.kind) {
        .bp2 => (k.mm_bp2 orelse return false)(&m.asBp2(), n, aq, s, c, y),
        .bp3 => (k.mm_bp3 orelse return false)(&m.asBp3(), n, aq, s, c, y),
        .q4 => (k.mm_q4 orelse return false)(&m.asQ4(), n, aq, s, c, y),
        .q8 => (k.mm_q8 orelse return false)(&m.asQ8(), n, aq, s, c, y),
        .tcq3 => (k.mm_tcq3 orelse return false)(&m.asTcq(), n, aq, s, c, y),
    }
    return true;
}

test "gemv and gemm of every table and format equal the oracle bit for bit" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(32);
    const rnd = prng.random();
    const T = 5;
    const max_cols = 4096 + 128; // one past the batched kernels' 32 groups
    const aq = try a.alignedAlloc(i8, .@"64", T * max_cols);
    const na = max_cols / 64;
    const sum = try a.alloc(i32, T * na);
    const sc = try a.alloc(f32, T * na);
    var ap: [T][*]const i8 = undefined;
    var sp: [T][*]const i32 = undefined;
    var cp: [T][*]const f32 = undefined;
    const x = try a.alloc(f32, max_cols);
    for (0..T) |i| {
        for (x) |*v| v.* = rnd.floatNorm(f32);
        x[i * 7] = 40; // outliers: groups' scales differ
        kern.scalar.act(x.ptr, max_cols, aq[i * max_cols ..].ptr, sum[i * na ..].ptr, sc[i * na ..].ptr);
        ap[i] = aq[i * max_cols ..].ptr;
        sp[i] = sum[i * na ..].ptr;
        cp[i] = sc[i * na ..].ptr;
    }
    var buf: [5]*const kern.Table = undefined;
    const tables = kern.available(&buf);
    for ([_][2]usize{ .{ 37, 256 }, .{ 16, 2048 }, .{ 24, max_cols } }) |shape| {
        const rows, const cols = shape;
        for (Kind.all ++ [_]Kind{.tcq3}) |kd| {
            const nrt = (rows + 7) / 8;
            const ng = cols / 128;
            const data = try a.alignedAlloc(u8, .@"64", nrt * ng * kd.tileBytes() + 64); // BP3 reads past
            rnd.bytes(data);
            const scl = try a.alloc(u16, nrt * ng * 8);
            for (scl) |*s| s.* = @bitCast(@as(f16, @floatCast((rnd.float(f32) - 0.3) * 0.03)));
            var m = xmat.XMat.init(kd, rows, cols, data.ptr, scl.ptr);
            var table: xmat.TcqTable = undefined;
            rnd.bytes(&table);
            if (kd == .tcq3) m.table = &table;
            var want: [T][64]f32 = undefined;
            for (0..T) |i| gemv(&kern.scalar, &m, ap[i], sp[i], cp[i], &want[i]);
            for (tables) |k| {
                var got: [T][64]f32 = undefined;
                var yp: [T][*]f32 = undefined;
                for (0..T) |i| {
                    gemv(k, &m, ap[i], sp[i], cp[i], &got[i]);
                    same(want[i][0..rows], got[i][0..rows]) catch |e| {
                        std.debug.print("gemv {s} {s} {d}x{d}\n", .{ @tagName(k.isa), @tagName(kd), rows, cols });
                        return e;
                    };
                }
                for ([_]usize{ 1, 2, 3, T }) |n| {
                    @memset(std.mem.sliceAsBytes(&got), 0xff);
                    for (0..n) |i| yp[i] = &got[i];
                    if (!gemm(k, &m, n, &ap, &sp, &cp, &yp)) break;
                    for (0..n) |i| same(want[i][0..rows], got[i][0..rows]) catch |e| {
                        std.debug.print("gemm {s} {s} {d}x{d} n {d}\n", .{ @tagName(k.isa), @tagName(kd), rows, cols, n });
                        return e;
                    };
                }
            }
        }
    }
}

test "the active table is one this CPU has" {
    var buf: [5]*const kern.Table = undefined;
    const all = kern.available(&buf);
    try t.expect(all[all.len - 1].isa == .scalar);
    if (std.c.getenv("ZINC_KERN_LIST") != null) for (all) |x| std.debug.print("kern: {s}\n", .{@tagName(x.isa)});
    const k = kern.active();
    for (all) |x| {
        if (x == k) return;
    }
    return error.TestUnexpectedResult;
}
