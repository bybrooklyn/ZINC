//! The Zen 5 .S kernels against their C oracles bit for bit: odd rows, odd tile counts,
//! 1-66 tokens, > 32 groups, zero points, weights and scales ending at a guard page.
const std = @import("std");
const builtin = @import("builtin");
const t = std.testing;
const q4 = @import("../quant/q4.zig");
const bp3 = @import("../quant/bp3.zig");
const bp2 = @import("../quant/bp2.zig");
const xmat = @import("../engine/xmat.zig");
const kern = @import("kern.zig");

/// n Ts ending where a PROT_NONE page starts
fn guarded(comptime T: type, n: usize) ![]T {
    const ps = std.heap.pageSize();
    const len = n * @sizeOf(T);
    const body = (len + ps - 1) / ps * ps;
    const m = try std.posix.mmap(null, body + ps, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
    if (std.c.mprotect(@ptrCast(@alignCast(m.ptr + body)), ps, .{}) != 0) return error.Mprotect;
    return @alignCast(std.mem.bytesAsSlice(T, m[body - len .. body]));
}

const N = 66; // past the chunks (1024 / groups tokens, 64 at most) and the 4-token block

const Fmt = enum { q4, bp3, bp2 };

test "Zen 5 Q4 gemv, Q4 / BP3 / BP2 gemm equal the C bit for bit" {
    if (builtin.cpu.arch != .x86_64 or !kern.x86.zen5) return @import("../testkit.zig").skip("needs an AVX-512 VL+VBMI+VNNI+GFNI+BMI2 build", .{});
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(33);
    const rnd = prng.random();
    const shapes = [_][2]usize{ .{ 1, 128 }, .{ 8, 128 }, .{ 13, 384 }, .{ 37, 512 }, .{ 41, 256 }, .{ 64, 4096 }, .{ 24, 4224 }, .{ 72, 640 }, .{ 17, 128 }, .{ 19, 2560 } };
    for ([_]Fmt{ .q4, .bp3, .bp2 }) |f| for (shapes, 0..) |sh, si| {
        const rows, const cols = sh;
        const ng = cols / 128;
        const nrt = (rows + 7) / 8;
        // production slack: BP3 reads 4 bytes past, Q4 none
        const data = try guarded(u8, switch (f) {
            .q4 => nrt * ng * q4.tile_bytes,
            .bp3 => nrt * ng * bp3.tile_bytes + 4,
            .bp2 => nrt * ng * bp2.tile_bytes,
        });
        const scl = try guarded(u16, nrt * ng * 8);
        rnd.bytes(data);
        for (scl) |*s| s.* = @bitCast(@as(f16, @floatCast((rnd.float(f32) - 0.3) * 0.03)));
        var zer: ?[*]u16 = null;
        if (si == 2) { // zero points: the C path
            const z = try a.alloc(u16, scl.len);
            for (z) |*v| v.* = @bitCast(@as(f16, @floatCast(rnd.float(f32) * 7)));
            zer = z.ptr;
        }
        const m4: q4.Q4Matrix = .{ .rows = rows, .cols = cols, .n_groups = ng, .n_row_tiles = nrt, .nibbles = data.ptr, .scales_f16 = scl.ptr, .zeros_f16 = zer };
        const m3: bp3.Bp3Matrix = .{ .rows = rows, .cols = cols, .n_groups = ng, .n_row_tiles = nrt, .planes = data.ptr, .scales_f16 = scl.ptr, .zeros_f16 = zer };
        const m2: bp2.Bp2Matrix = .{ .rows = rows, .cols = cols, .n_groups = ng, .n_row_tiles = nrt, .ternary = si % 2 == 1, .planes = data.ptr, .scales_f16 = scl.ptr, .zeros_f16 = zer }; // per-64 BP2 ignores ternary
        var ap: [N][*]const i8 = undefined;
        var sp: [N][*]const i32 = undefined;
        var cp: [N][*]const f32 = undefined;
        var want: [N][]f32 = undefined;
        var got: [N][]f32 = undefined;
        var yp: [N][*]f32 = undefined;
        const x = try a.alloc(f32, cols);
        for (0..N) |i| {
            for (x) |*v| v.* = rnd.floatNorm(f32);
            x[(i * 13) % cols] = 40;
            const aq = try a.alignedAlloc(i8, .@"64", cols);
            const sum = try a.alloc(i32, cols / 64);
            const sc = try a.alloc(f32, cols / 64);
            kern.scalar.act(x.ptr, cols, aq.ptr, sum.ptr, sc.ptr);
            ap[i], sp[i], cp[i] = .{ aq.ptr, sum.ptr, sc.ptr };
            want[i] = try a.alloc(f32, rows);
            got[i] = try a.alloc(f32, rows + 1);
            yp[i] = got[i].ptr;
            var o: [72]f32 = undefined;
            if (f == .bp3) {
                bp3.quarry_gemv_bp3_avx512(&m3, ap[i], sp[i], cp[i], want[i].ptr);
                bp3.quarry_gemv_bp3_oracle(&m3, ap[i], sp[i], cp[i], &o);
            } else if (f == .bp2) { // per-64 BP2 ignores zero points
                kern.x86.zinc_gemv_bp2g_avx512(&m2, ap[i], sp[i], cp[i], want[i].ptr);
                xmat.zinc_gemv_bp2g_oracle(&m2, ap[i], sp[i], cp[i], &o);
            } else {
                q4.zinc_gemv_q4_avx512(&m4, ap[i], sp[i], cp[i], want[i].ptr);
                q4.zinc_gemv_q4_oracle(&m4, ap[i], sp[i], cp[i], &o);
                @memset(got[i], std.math.nan(f32));
                kern.x86.zinc_gemv_q4_zen5(&m4, ap[i], sp[i], cp[i], got[i].ptr);
                try t.expectEqualSlices(u32, @ptrCast(want[i]), @ptrCast(got[i][0..rows]));
                try t.expect(std.math.isNan(got[i][rows]));
            }
            try t.expectEqualSlices(u32, @ptrCast(o[0..rows]), @ptrCast(want[i]));
        }
        for (1..N + 1) |n| {
            for (got[0..n]) |g| @memset(g, std.math.nan(f32));
            switch (f) {
                .q4 => kern.x86.zinc_gemm_q4_zen5(&m4, n, &ap, &sp, &cp, &yp),
                .bp3 => kern.x86.zinc_gemm_bp3_zen5(&m3, n, &ap, &sp, &cp, &yp),
                .bp2 => kern.x86.zinc_gemm_bp2_zen5(&m2, n, &ap, &sp, &cp, &yp),
            }
            for (0..n) |i| {
                t.expectEqualSlices(u32, @ptrCast(want[i]), @ptrCast(got[i][0..rows])) catch |e| {
                    std.debug.print("gemm zen5 {t} {d}x{d} n {d} token {d}\n", .{ f, rows, cols, n, i });
                    return e;
                };
                try t.expect(std.math.isNan(got[i][rows]));
            }
        }
    };
}
