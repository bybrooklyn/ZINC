const std = @import("std");
const testing = std.testing;
const Mat = @import("mat.zig").Mat;
const Gpu = @import("gpu.zig").Gpu;
const spec = @import("mv_spec.zig");
const descr = @import("descr.zig");
const sf = @import("../pack/safetensors.zig");

test "int8 mirror kernels are in both PTX builds" {
    // the branch claimed regenerated PTX while these were absent (null launched)
    inline for (.{ @embedFile("../gpu/matvec.ptx"), @embedFile("../gpu/matvec_sm61.ptx") }) |ptx| {
        for ([_][]const u8{ ".entry k_attn_attend8(", ".entry k_i8_rows(", ".entry k_attn_prepq(" }) |name| {
            try testing.expect(std.mem.indexOf(u8, ptx, name) != null);
        }
    }
}

test "the matvec instance list is what the descriptors generate" {
    const mv_gen = @import("mv_gen.zig");
    const text = mv_gen.render(&descr.all);
    try testing.expectEqualStrings(text.slice(), @embedFile("../gpu/mv_spec_instances.inc"));
}

test "every descriptor shape has its kernels in both PTX builds" {
    inline for (.{ @embedFile("../gpu/matvec.ptx"), @embedFile("../gpu/matvec_sm61.ptx") }) |ptx| {
        inline for (descr.all) |d| {
            inline for (comptime d.shapes()) |s| {
                for ([_]spec.Fmt{ .q8q8, .q8g, .bf16, .q6q8 }) |f| {
                    for (spec.choices(f, s.cols)) |t| {
                        inline for ([_][]const u8{ "mvs", "mms" }) |kind| {
                            var buf: [64]u8 = undefined;
                            const name = try std.fmt.bufPrint(&buf, ".entry {s}_{s}_{d}_{d}(", .{ kind, @tagName(f), s.cols, t });
                            try testing.expect(std.mem.indexOf(u8, ptx, name) != null);
                        }
                    }
                }
            }
        }
    }
}

test "every (width, T, RW) matvec is in both PTX builds" {
    inline for (.{ @embedFile("../gpu/matvec.ptx"), @embedFile("../gpu/matvec_sm61.ptx") }) |ptx| {
        inline for (descr.all) |d| inline for (comptime d.widths()) |w| {
            for ([_]spec.Fmt{ .q8q8, .q8g, .bf16, .q6q8 }) |f| for (spec.choices(f, w)) |t| for (spec.rwChoices(f, w, t)) |rw| {
                var buf: [64]u8 = undefined;
                const name = if (rw > 1)
                    try std.fmt.bufPrint(&buf, ".entry mvs_{s}_{d}_{d}_r{d}(", .{ @tagName(f), w, t, rw })
                else
                    try std.fmt.bufPrint(&buf, ".entry mvs_{s}_{d}_{d}(", .{ @tagName(f), w, t });
                try testing.expect(std.mem.indexOf(u8, ptx, name) != null);
            };
        };
    }
}

/// Kernel `name`'s loads in `ptx`: 16-byte ones, and single bytes from shared memory.
fn loads(ptx: []const u8, name: []const u8) ![2]usize {
    var buf: [64]u8 = undefined;
    const at = std.mem.indexOf(u8, ptx, try std.fmt.bufPrint(&buf, ".entry {s}(", .{name})) orelse return error.NoKernel;
    const end = std.mem.indexOfPos(u8, ptx, at, "\n}") orelse return error.NoKernel;
    var n: [2]usize = .{ 0, 0 };
    var lines = std.mem.tokenizeScalar(u8, ptx[at..end], '\n');
    while (lines.next()) |line| {
        var words = std.mem.tokenizeAny(u8, line, " \t");
        const op = words.next() orelse continue;
        if (!std.mem.startsWith(u8, op, "ld.")) continue;
        if (std.mem.indexOf(u8, op, ".v4.") != null) n[0] += 1;
        if (std.mem.startsWith(u8, op, "ld.shared.")) for ([_][]const u8{ ".b8", ".u8", ".s8" }) |s| {
            n[1] += @intFromBool(std.mem.endsWith(u8, op, s));
        };
    }
    return n;
}

test "the sm_61 PTX reads the prefill tiles and the loop's copies 16 bytes at a time" {
    // clang lost int4's alignment on the shared tiles (a byte at a time: GEMMs 4-14x slower)
    // and copied uint4s as 8-byte halves (matvec.cu AL, zu4); nvcc's loads are the yardstick
    for ([_][]const u8{ "mm_q8q8", "k_xpf_gu", "k_xpf_dn", "k_xloop_copy" }) |k| {
        const nv = try loads(@embedFile("../gpu/matvec.ptx"), k);
        const got = try loads(@embedFile("../gpu/matvec_sm61.ptx"), k);
        try testing.expect(nv[0] > 0 and got[0] >= nv[0]);
        try testing.expect(got[1] <= 8); // (k_xpf_gu's bit planes: 3)
    }
}

/// y for every T and RW of a shape against the generic kernel: bit for bit at the default T.
fn check(gpu: *Gpu, a: std.mem.Allocator, rnd: std.Random, fmt: spec.Fmt, rows: usize, cols: usize) !void {
    const raw = try a.alloc(u16, rows * cols);
    for (raw) |*v| v.* = sf.f32ToBf16(rnd.floatNorm(f32));
    const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
    switch (fmt) {
        .q8q8 => try gpu.uploadQ8(m),
        .q8g => try gpu.uploadQ8G(m, 5, true),
        .bf16 => try gpu.upload(m),
        .q6q8 => unreachable, // (q6_dispatch_test)
    }
    const xh = try a.alloc(f32, cols);
    for (xh) |*v| v.* = rnd.floatNorm(f32);
    const x = try gpu.allocF32(cols);
    defer gpu.freeDev(x);
    const y = try gpu.allocF32(rows);
    defer gpu.freeDev(y);
    try gpu.put(x, xh);
    try gpu.quantX(x, cols);
    const want = try a.alloc(f32, rows);
    const got = try a.alloc(f32, rows);
    gpu.spec.off = true;
    try gpu.mvDev(m, x, y);
    try gpu.get(want, y);
    gpu.spec.off = false;
    const tol = 2e-5 * @sqrt(@as(f32, @floatFromInt(cols)));
    const dflt = spec.default(fmt, rows, cols);
    const k: spec.Key = .{ .fmt = fmt, .rows = @intCast(rows), .cols = @intCast(cols) };
    const old = gpu.spec.max_rw;
    defer gpu.spec.max_rw = old;
    for (spec.choices(fmt, cols)) |t| for (spec.rwChoices(fmt, cols, t)) |rw| {
        gpu.spec.max_rw = rw;
        try gpu.spec.tuned.put(gpu.gpa, k, .{ .t = t, .rw = rw });
        gpu.spec.funcs.clearRetainingCapacity();
        try gpu.mvDev(m, x, y);
        try gpu.get(got, y);
        // another order of the same sums: rounding of a sum of cols unit terms
        for (want, got) |w, g| {
            if (t == dflt) try testing.expectEqual(w, g) else try testing.expectApproxEqAbs(w, g, tol + 1e-5 * @abs(w));
        }
    };
    // the multi-row dispatch (mms_): n rows of x through the skinny kernel
    const n = 3;
    const xmh = try a.alloc(f32, n * cols);
    for (xmh, 0..) |*v, i| v.* = if (i < cols) xh[i] else rnd.floatNorm(f32);
    const xm = try gpu.allocF32(n * cols);
    defer gpu.freeDev(xm);
    const ym = try gpu.allocF32(n * rows);
    defer gpu.freeDev(ym);
    try gpu.put(xm, xmh);
    const wantm = try a.alloc(f32, n * rows);
    const gotm = try a.alloc(f32, n * rows);
    gpu.spec.off = true;
    try gpu.mmDev(m, n, xm, ym);
    try gpu.get(wantm, ym);
    gpu.spec.off = false;
    for (spec.choices(fmt, cols)) |t| {
        try gpu.spec.tuned.put(gpu.gpa, k, .{ .t = t }); // (pick looks the one-row key up for multi too)
        gpu.spec.funcs.clearRetainingCapacity();
        try gpu.mmDev(m, n, xm, ym);
        try gpu.get(gotm, ym);
        for (0..n) |r| for (wantm[r * rows ..][0..rows], gotm[r * rows ..][0..rows]) |w, g| {
            if (t == dflt) try testing.expectEqual(w, g) else try testing.expectApproxEqAbs(w, g, tol + 1e-5 * @abs(w));
        };
    }
}

test "specialized matvecs match the generic ones at the model's widths" {
    const gpu = Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    if (@import("../gpu/hal.zig").vulkan()) return error.SkipZigTest; // (mv_spec.cuh: CUDA's only)
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var prng = std.Random.DefaultPrng.init(0x5bec);
    gpu.act8 = true;
    gpu.spec.model = &descr.qwen4_35b_a3b;
    defer gpu.dropSlots();
    inline for (comptime descr.qwen4_35b_a3b.shapes()) |s| {
        for ([_]spec.Fmt{ .q8q8, .q8g, .bf16 }) |f| {
            try check(gpu, arena.allocator(), prng.random(), f, s.rows, s.cols);
        }
    }
}

test "q6q8 takes the T of the int8 matvec: tuned or default, one kernel name" {
    var t: spec.Table = .{};
    defer t.deinit(testing.allocator);
    try t.parse(testing.allocator, "q8q8 2048 4096 128\n");
    t.model = &descr.qwen4_35b_a3b;
    const Ctx = struct {
        fn f(_: @This(), _: [*:0]const u8) !@import("../gpu/hal.zig").Func {
            return null;
        }
    };
    const tuned = (try t.pick(testing.allocator, .{ .fmt = .q6q8, .rows = 2048, .cols = 4096 }, Ctx{}, Ctx.f)).?;
    try testing.expectEqual(@as(u16, 128), tuned.t);
    const dflt = (try t.pick(testing.allocator, .{ .fmt = .q6q8, .rows = 12352, .cols = 2048 }, Ctx{}, Ctx.f)).?;
    try testing.expectEqual(spec.default(.q8q8, 12352, 2048), dflt.t);
    _ = (try t.pick(testing.allocator, .{ .fmt = .q6q8, .rows = 12352, .cols = 2048, .multi = true }, Ctx{}, Ctx.f)).?;
    try testing.expectEqualStrings("mms_q6q8_2048_32", t.names.items[t.names.items.len - 1]);
}
