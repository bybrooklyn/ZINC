const std = @import("std");
const testing = std.testing;
const xmat = @import("xmat.zig");
const bpx = @import("bpx.zig");
const Kind = xmat.Kind;
const XMat = xmat.XMat;
const G = xmat.G;

fn randMat(a: std.mem.Allocator, rnd: std.Random, k: Kind, rows: usize, cols: usize, codes: []u8) !XMat {
    const nrt = (rows + 7) / 8;
    const ng = cols / G;
    const data = try a.alignedAlloc(u8, .@"64", nrt * ng * k.tileBytes() + 64); // bp3 gemm reads past
    const sc = try a.alloc(u16, nrt * ng * 8);
    for (codes) |*c| c.* = rnd.uintLessThan(u8, k.levels());
    for (sc) |*s| s.* = @bitCast(@as(f16, @floatCast(0.01 + rnd.float(f32) * 0.02)));
    for (0..nrt) |rt| for (0..ng) |g| {
        var tc: [8][G]u8 = undefined;
        for (0..8) |rr| {
            const r = @min(rt * 8 + rr, rows - 1);
            @memcpy(&tc[rr], codes[r * cols + g * G ..][0..G]);
        }
        xmat.pack(k, &tc, data[(rt * ng + g) * k.tileBytes() ..]);
    };
    return XMat.init(k, rows, cols, data.ptr, sc.ptr);
}

test "every format packs and unpacks the same codes" {
    var prng = std.Random.DefaultPrng.init(71);
    const rnd = prng.random();
    for (Kind.all) |k| {
        var codes: [8][G]u8 = undefined;
        for (&codes) |*row| for (row) |*c| {
            c.* = rnd.uintLessThan(u8, k.levels());
        };
        var tile: [1024]u8 = undefined;
        xmat.pack(k, &codes, &tile);
        var got: [G]u8 = undefined;
        for (0..8) |rr| {
            xmat.unpack(k, tile[0..k.tileBytes()], rr, &got);
            try testing.expectEqualSlices(u8, &codes[rr], &got);
        }
    }
}

test "gemv of every format equals a scalar dot of its codes; gemm equals gemv exactly" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(72);
    const rnd = prng.random();
    const rows = 40;
    const cols = 256;
    const T = 9;
    const aq = try a.alignedAlloc(i8, .@"64", T * cols);
    const na = cols / bpx.ag;
    var sum: [T][na]i32 = undefined;
    var sc: [T][na]f32 = undefined;
    var ap: [T][*]const i8 = undefined;
    var sp: [T][*]const i32 = undefined;
    var cp: [T][*]const f32 = undefined;
    for (0..T) |t| {
        var x: [cols]f32 = undefined;
        for (&x) |*v| v.* = rnd.floatNorm(f32);
        bpx.quantAct(&x, aq[t * cols ..][0..cols], &sum[t], &sc[t]);
        ap[t] = aq[t * cols ..].ptr;
        sp[t] = &sum[t];
        cp[t] = &sc[t];
    }
    for (Kind.all) |k| {
        const codes = try a.alloc(u8, rows * cols);
        const m = try randMat(a, rnd, k, rows, cols, codes);
        var want: [T][rows]f32 = undefined;
        for (0..T) |t| {
            xmat.gemv(&m, ap[t], sp[t], cp[t], &want[t]);
            // the C scalar oracle of each format
            var orc: [rows]f32 = undefined;
            switch (k) {
                .bp2 => xmat.zinc_gemv_bp2g_oracle(&m.asBp2(), ap[t], sp[t], cp[t], &orc),
                .bp3 => @import("../quant/bp3.zig").quarry_gemv_bp3_oracle(&m.asBp3(), ap[t], sp[t], cp[t], &orc),
                .q4 => @import("../quant/q4.zig").zinc_gemv_q4_oracle(&m.asQ4(), ap[t], sp[t], cp[t], &orc),
                .q8 => xmat.zinc_gemv_q8_oracle(&m.asQ8(), ap[t], sp[t], cp[t], &orc),
                .tcq3 => unreachable, // not in Kind.all: its own test below
            }
            for (orc, want[t]) |o, g| try testing.expectApproxEqAbs(o, g, 1e-4 * (1 + @abs(o)));
            for (0..rows) |r| {
                var ref: f64 = 0;
                for (0..cols) |c| {
                    const sf: f32 = @as(f16, @bitCast(m.scaleAt(r, c / G)));
                    ref += @as(f64, sf) * (@as(f64, @floatFromInt(codes[r * cols + c])) - k.zp()) * @as(f64, @floatFromInt(aq[t * cols + c])) * sc[t][c / bpx.ag];
                }
                try testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), want[t][r], 1e-3 * (1 + @abs(want[t][r])));
            }
        }
        // the rows a code row at a time match
        var got_codes: [cols]u8 = undefined;
        for (0..rows) |r| {
            m.rowCodes(r, &got_codes);
            try testing.expectEqualSlices(u8, codes[r * cols ..][0..cols], &got_codes);
        }
        // batched, whole and over a partial view of the row tiles
        var v = m.tiles(1, m.n_row_tiles);
        v.rows -= 3;
        for ([_]XMat{ m, v }) |mm| {
            var ref: [T][rows]f32 = undefined;
            for (0..T) |t| xmat.gemv(&mm, ap[t], sp[t], cp[t], &ref[t]);
            for ([_]usize{ 1, 2, 5, T }) |nt| {
                var got: [T][rows]f32 = @splat(@splat(0));
                var yp: [T][*]f32 = undefined;
                for (0..nt) |t| yp[t] = &got[t];
                xmat.gemm(&mm, ap[0..nt], sp[0..nt], cp[0..nt], yp[0..nt]);
                for (0..nt) |t| try testing.expectEqualSlices(u32, @ptrCast(ref[t][0..mm.rows]), @ptrCast(got[t][0..mm.rows]));
            }
        }
    }
}

test "tcq3: gemv equals a scalar dot of the weights its codebook gives, the states tail-bite" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(73);
    const rnd = prng.random();
    const tcq = @import("../quant/tcq.zig");
    const rows = 40;
    const cols = 256;
    const data = try a.alignedAlloc(u8, .@"64", rows / 8 * cols / G * 384);
    rnd.bytes(data); // any bits are a valid stream
    const sc = try a.alloc(u16, rows / 8 * cols / G * 8);
    for (sc) |*s| s.* = @bitCast(@as(f16, @floatCast(0.01 + rnd.float(f32) * 0.02)));
    var table: xmat.TcqTable = undefined;
    for (&table, tcq.cb7) |*t, c| t.* = @intCast(@as(i16, c) + 128);
    var m = XMat.init(.tcq3, rows, cols, data.ptr, sc.ptr);
    m.table = &table;
    // states: row r's weight (step s, j) reads the 7 bits ending 2 past its own 3
    var st: [G]u8 = undefined;
    xmat.unpack(.tcq3, data[0..384], 3, &st);
    for (0..16) |s| for (0..8) |j| {
        const p = 3 * 8 + j;
        try testing.expectEqual(tcq.stepState(7, data[s * 24 ..][0..24], p), st[s * 8 + j]);
    };
    var x: [cols]f32 = undefined;
    for (&x) |*v| v.* = rnd.floatNorm(f32);
    var aq: [cols]i8 align(64) = undefined;
    var sum: [cols / bpx.ag]i32 = undefined;
    var asc: [cols / bpx.ag]f32 = undefined;
    bpx.quantAct(&x, &aq, &sum, &asc);
    var y: [rows]f32 = undefined;
    xmat.gemv(&m, &aq, &sum, &asc, &y);
    var orc: [rows]f32 = undefined;
    xmat.zinc_gemv_tcq3_oracle(&m.asTcq(), &aq, &sum, &asc, &orc);
    try testing.expectEqualSlices(u32, @ptrCast(&orc), @ptrCast(&y));
    var codes: [cols]u8 = undefined;
    for (0..rows) |r| {
        m.rowCodes(r, &codes);
        var ref: f64 = 0;
        for (0..cols) |c| {
            const sf: f32 = @as(f16, @bitCast(m.scaleAt(r, c / G)));
            ref += @as(f64, sf) * (@as(f64, @floatFromInt(codes[c])) - Kind.tcq3.zp()) * @as(f64, @floatFromInt(aq[c])) * asc[c / bpx.ag];
        }
        try testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), y[r], 1e-3 * (1 + @abs(y[r])));
    }
}
