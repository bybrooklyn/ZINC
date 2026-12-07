const std = @import("std");
const testing = std.testing;
const gl = @import("gptq_layer.zig");
const gptq = @import("gptq.zig");
const bpx = @import("bpx.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const quantize = @import("quantize.zig");
const Mat = @import("mat.zig").Mat;
const mz = @import("model.zig");
const xfile = @import("xfile.zig");
const xwrite = @import("xwrite.zig");
const kld = @import("kld.zig");

test "GPTQ bitplane tiles: H = I gives quantExpert's bytes; codes, scales and kernels round-trip" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(21);
    const rnd = prng.random();
    const rows = 32;
    const d = 256;
    const w = try a.alloc(f32, rows * d);
    defer a.free(w);
    for (w) |*v| v.* = rnd.floatNorm(f32);
    // correlated samples, so GPTQ moves codes away from plain rounding
    const n = 300;
    const x = try a.alloc(f32, n * d);
    defer a.free(x);
    for (0..n) |t| {
        const z = rnd.floatNorm(f32);
        for (0..d) |j| x[t * d + j] = z * @as(f32, @floatFromInt(j % 5)) + rnd.floatNorm(f32);
    }
    const e = try a.alloc(f32, rows * d);
    defer a.free(e);
    const codes = try a.alloc(u8, rows * d);
    defer a.free(codes);
    const scales = try a.alloc(f16, rows * d / 128);
    defer a.free(scales);
    const m: Mat = .{ .enc = .f32, .rows = rows, .cols = d, .data = std.mem.sliceAsBytes(w) };
    inline for ([_]u8{ 3, 4 }) |bits| {
        const fmt: quantize.Options = .{};
        _ = fmt;
        const f: @import("qmat.zig").Format = .{ .bits = bits, .levels = 1 << bits, .group = 128 };
        const tb = if (bits == 3) bp3.tile_bytes else q4.tile_bytes;
        const nbytes = rows / 8 * d / 128 * tb;
        const data = try a.alloc(u8, 2 * nbytes);
        defer a.free(data);
        const sc = try a.alloc(u16, 2 * rows * d / 128);
        defer a.free(sc);
        // identity Hessian, no damping: exactly the existing quantizer
        const h = try a.alloc(f32, d * d + 128 * d + d + rows * 128);
        defer a.free(h);
        @memset(h[0 .. d * d], 0);
        for (0..d) |i| h[i * d + i] = 1;
        const v = h[d * d + 128 * d ..][0..d];
        try gptq.prepare(h[0 .. d * d], d, 0, h[d * d ..][0 .. 128 * d], v);
        _ = gptq.solve(f, rows, d, w, h[0 .. d * d], v, e, h[d * d + 128 * d + d ..], codes, scales);
        gl.packBpx(bits, rows, d, codes, scales, data[0..nbytes], sc[0 .. rows * d / 128]);
        _ = bpx.quantExpert(null, m, 0, rows, bits, null, data[nbytes..], sc[rows * d / 128 ..]);
        try testing.expectEqualSlices(u8, data[nbytes..], data[0..nbytes]);
        try testing.expectEqualSlices(u16, sc[rows * d / 128 ..], sc[0 .. rows * d / 128]);

        // real Hessian: unpack what was packed, then kernel against oracle and float dot
        _ = try gl.quantW(a, .gptq, f, rows, d, w, x, n, null, .{}, e, codes, scales);
        gl.packBpx(bits, rows, d, codes, scales, data[0..nbytes], sc[0 .. rows * d / 128]);
        var got: [d]u8 = undefined;
        const ng = d / 128;
        var y: [rows]f32 = undefined;
        var yo: [rows]f32 = undefined;
        var xa: [d]f32 = undefined;
        for (&xa) |*vv| vv.* = rnd.floatNorm(f32);
        var aq: [d]i8 align(64) = undefined;
        var sum: [ng]i32 = undefined;
        const s = bpx.quantAct(&xa, &aq, &sum);
        if (bits == 3) {
            const bm: bp3.Bp3Matrix = .{ .rows = rows, .cols = d, .n_groups = ng, .n_row_tiles = rows / 8, .planes = data.ptr, .scales_f16 = sc.ptr, .zeros_f16 = null };
            for (0..rows) |r| {
                bpx.bp3Row(&bm, r, &got);
                try testing.expectEqualSlices(u8, codes[r * d ..][0..d], &got);
            }
            bpx.gemvGateUp(&bm, &aq, &sum, s, &y);
            bp3.quarry_gemv_bp3_oracle(&bm, &aq, &sum, s, &yo);
        } else {
            const qm: q4.Q4Matrix = .{ .rows = rows, .cols = d, .n_groups = ng, .n_row_tiles = rows / 8, .nibbles = data.ptr, .scales_f16 = sc.ptr, .zeros_f16 = null };
            for (0..rows) |r| {
                bpx.q4Row(&qm, r, &got);
                try testing.expectEqualSlices(u8, codes[r * d ..][0..d], &got);
            }
            bpx.gemvDown(&qm, &aq, &sum, s, &y);
            q4.qwen4_gemv_q4_oracle(&qm, &aq, &sum, s, &yo);
        }
        for (0..rows) |r| {
            for (0..ng) |g| {
                const want: f16 = @floatCast(2.0 * @as(f32, scales[r * ng + g]));
                try testing.expectEqual(@as(u16, @bitCast(want)), bpx.scaleAt(sc.ptr, r, g, ng));
            }
            var ref: f64 = 0;
            for (0..d) |j| ref += @as(f64, w[r * d + j] - e[r * d + j]) * @as(f64, @as(f32, @floatFromInt(aq[j])) * s);
            try testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), yo[r], 2e-3 * (1 + @abs(yo[r])));
        }
        try testing.expectEqualSlices(f32, &yo, &y);
    }
}

fn meanKl(gpa: std.mem.Allocator, model: *const mz.Model) !f64 {
    var ref = try mz.State.init(gpa, model);
    defer ref.deinit();
    ref.bf16_experts = true;
    var got = try mz.State.init(gpa, model);
    defer got.deinit();
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, mz.testdata.golden, .{});
    defer parsed.deinit();
    const tokens = parsed.value.object.get("tokens").?.array.items;
    var r: kld.Report = .{};
    defer r.deinit(gpa);
    for (tokens[0 .. tokens.len - 1], tokens[1..]) |t, next| {
        const p = (try model.step(&ref, @intCast(t.integer), true)).?;
        const q = (try model.step(&got, @intCast(t.integer), true)).?;
        try r.add(gpa, p, q, @intCast(next.integer));
    }
    return r.mean();
}

test "tiny model: GPTQ experts load and beat imatrix RTN on KL" {
    const gpa = testing.allocator;
    var ckpt = mz.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(mz.testdata.model);
    var model = try mz.Model.init(gpa, &ckpt, mz.testdata.config);
    defer model.deinit();
    const c = &model.cfg;
    // calibration: seeded random ids, never the golden (KL) tokens
    var prng = std.Random.DefaultPrng.init(31);
    const ids = try gpa.alloc(u32, 1024);
    defer gpa.free(ids);
    for (ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(c.vocab_size));
    const window = 256;
    var st = try mz.State.init(gpa, &model);
    defer st.deinit();
    st.bf16_experts = true;

    var cal = try mz.calib.Calib.init(gpa, c.numLayers(), c.num_experts, c.hidden_size, c.moe_inter);
    defer cal.deinit();
    st.calib = &cal;
    var w0: usize = 0;
    while (w0 < ids.len) : (w0 += window) {
        st.reset(&model);
        _ = try model.prefill(&st, ids[w0..][0..window], false, null);
    }
    st.calib = null;

    const fmt: @import("qmat.zig").Format = .{ .bits = 3, .levels = 8 };
    const l = xfile.Layout.forModel(&model, fmt, fmt);
    const rtn = try gpa.alloc(u8, l.fileBytes());
    defer gpa.free(rtn);
    var s1: xwrite.MemSink = .{ .bytes = rtn };
    _ = try xwrite.fill(gpa, null, &model, l, .{}, &cal, false, &s1, null);
    const gq = try gpa.alloc(u8, l.fileBytes());
    defer gpa.free(gq);
    @memset(gq, 0);
    var s2: xwrite.MemSink = .{ .bytes = gq };
    const tot = try gl.fill(gpa, null, &model, &st, ids, .{ .window = window, .chunk = 100 }, .{ .xfile = l }, &s2, null);
    try testing.expect(tot.rtn == 0 and tot.gate_up.rel() > 0 and tot.gate_up.rel() < 0.1);

    _ = try xfile.attach(&model, rtn);
    const kl_rtn = try meanKl(gpa, &model);
    _ = try xfile.attach(&model, gq);
    const kl_gptq = try meanKl(gpa, &model);
    std.debug.print("tiny KL: imatrix RTN {e:.3}, GPTQ {e:.3}\n", .{ kl_rtn, kl_gptq });
    try testing.expect(kl_gptq > 0 and kl_gptq < kl_rtn);
}

test "probe runs on the tiny model and reports every matrix" {
    const gpa = testing.allocator;
    var ckpt = mz.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(mz.testdata.model);
    var model = try mz.Model.init(gpa, &ckpt, mz.testdata.config);
    defer model.deinit();
    var prng = std.Random.DefaultPrng.init(32);
    const ids = try gpa.alloc(u32, 600);
    defer gpa.free(ids);
    for (ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
    var st = try mz.State.init(gpa, &model);
    defer st.deinit();
    st.bf16_experts = true;
    var buf: std.Io.Writer.Allocating = .init(gpa);
    defer buf.deinit();
    try @import("gptq_probe.zig").run(gpa, null, &model, &st, ids, 2, .{ .window = 200, .chunk = 64 }, 4, &.{ 4, 8 }, &buf.writer);
    const s = buf.written();
    try testing.expect(std.mem.indexOf(u8, s, "all held out") != null and std.mem.indexOf(u8, s, "down 8-bit") != null);
}
