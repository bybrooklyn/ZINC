const std = @import("std");
const testing = std.testing;
const mat = @import("mat.zig");
const Mat = mat.Mat;
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const model_zig = @import("model.zig");
const golden = @import("golden_test.zig");
const tiny = @import("testdata.zig");
const safetensors = @import("../pack/safetensors.zig");

fn gpuOrSkip() !*Gpu {
    return Gpu.init(testing.allocator, 0) catch return error.SkipZigTest;
}

test "GPU matvec matches the CPU kernel: every encoding, odd widths, both kernels" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    // buffers must outlive the GPU's record of their addresses
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6b0);
    const rnd = prng.random();

    for ([_]usize{ 1, 15, 16, 17, 64, 131, 2048 }) |cols| {
        for ([_]usize{ 3, 1030 }) |rows| {
            const x = try a.alloc(f32, cols);
            for (x) |*v| v.* = rnd.floatNorm(f32);
            const want = try a.alloc(f32, rows);
            const got = try a.alloc(f32, rows);
            inline for (comptime std.meta.tags(Mat.Enc)) |enc| {
                const raw = try a.alloc(u8, rows * cols * @as(usize, if (enc == .f32) 4 else 2));
                switch (enc) {
                    .bf16 => for (std.mem.bytesAsSlice(u16, raw)) |*v| {
                        v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
                    },
                    .f16 => for (std.mem.bytesAsSlice(f16, raw)) |*v| {
                        v.* = @floatCast(rnd.floatNorm(f32));
                    },
                    .f32 => for (std.mem.bytesAsSlice(f32, raw)) |*v| {
                        v.* = rnd.floatNorm(f32);
                    },
                }
                const m: Mat = .{ .enc = enc, .rows = rows, .cols = cols, .data = raw };
                try gpu.upload(m);
                mat.matvec(m, x, want);
                for ([_]@TypeOf(gpu.kind){ .warp, .block }) |kind| {
                    gpu.kind = kind;
                    @memset(got, std.math.nan(f32));
                    try testing.expect(gpu.matvec(m, x, got));
                    for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4 * @max(1.0, @abs(w)));
                }
                // a row range of a resident matrix runs on the GPU too
                const view = m.rowsView(1, rows - 2);
                try testing.expect(gpu.matvec(view, x, got[0 .. rows - 2]));
                for (want[1 .. rows - 1], got[0 .. rows - 2]) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4 * @max(1.0, @abs(w)));
            }
        }
    }
    try testing.expect(!gpu.failed);
}

test "int8 weights on the GPU stay within rounding of the CPU, views and batches too" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6b2);
    const rnd = prng.random();
    for ([_]usize{ 64, 2048 }) |cols| {
        for ([_]usize{ 3, 1030 }) |rows| {
            const raw = try a.alloc(u16, rows * cols);
            for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
            const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
            try gpu.uploadQ8(m);
            const n = 9;
            const x = try a.alloc(f32, n * cols);
            for (x) |*v| v.* = rnd.floatNorm(f32);
            const want = try a.alloc(f32, n * rows);
            for (0..n) |t| mat.matvec(m, x[t * cols ..][0..cols], want[t * rows ..][0..rows]);
            var norm: f32 = 0;
            for (want) |v| norm = @max(norm, @abs(v));
            const tol = 0.02 * norm;
            const got = try a.alloc(f32, n * rows);
            for ([_]@TypeOf(gpu.kind){ .warp, .block }) |kind| {
                gpu.kind = kind;
                try testing.expect(gpu.matvec(m, x[0..cols], got[0..rows]));
                for (want[0..rows], got[0..rows]) |w, g| try testing.expectApproxEqAbs(w, g, tol);
            }
            gpu.kind = .auto;
            const view = m.rowsView(1, rows - 2);
            try testing.expect(gpu.matvec(view, x[0..cols], got[0 .. rows - 2]));
            for (want[1 .. rows - 1], got[0 .. rows - 2]) |w, g| try testing.expectApproxEqAbs(w, g, tol);
            try testing.expect(gpu.matmat(m, n, x, got));
            for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, tol);
        }
    }
}

test "GPU batched multiply matches matvec per token" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6b1);
    const rnd = prng.random();
    for ([_]usize{ 1, 17, 64, 2048 }) |cols| {
        for ([_]usize{ 3, 1030 }) |rows| {
            for ([_]usize{ 2, 9, 17 }) |n| {
                const x = try a.alloc(f32, n * cols);
                for (x) |*v| v.* = rnd.floatNorm(f32);
                const raw = try a.alloc(u16, rows * cols);
                for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
                const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
                try gpu.upload(m);
                const got = try a.alloc(f32, n * rows);
                @memset(got, std.math.nan(f32));
                try testing.expect(gpu.matmat(m, n, x, got));
                const want = try a.alloc(f32, rows);
                for (0..n) |t| {
                    mat.matvec(m, x[t * cols ..][0..cols], want);
                    for (want, got[t * rows ..][0..rows]) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4 * @max(1.0, @abs(w)));
                }
            }
        }
    }
}

test "tiny Qwen4 with every matrix on the GPU matches the reference" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    var st = try model_zig.State.init(gpa, &model);
    defer st.deinit();

    const s = try offload.upload(gpu, &model, .{ .experts = true, .reserve = 0 });
    try testing.expectEqual(@as(u64, 0), s.skipped_bytes);
    st.gpu = gpu;
    for ([_]@TypeOf(gpu.kind){ .warp, .block }) |kind| {
        gpu.kind = kind;
        st.reset(&model);
        const before = gpu.launches;
        try golden.expectGolden(gpa, &model, &st);
        try testing.expect(gpu.launches > before);

        const ids = [_]u32{ 1, 17, 42 };
        var compact: [ids.len]f32 = undefined;
        const output: model_zig.RestrictedOutput = .{ .ids = &ids, .logits = &compact };
        st.reset(&model);
        const logits = (try model.stepWithOutput(&st, 11, true, output)).?;
        try testing.expectEqual(ids.len, logits.len);
        for (ids, logits) |id, logit| {
            try testing.expectEqual(st.logits[id], logit);
        }
        try testing.expectEqual(@as(u64, 0), gpu.misses);
    }
    try testing.expect(!gpu.failed);
}

test "the tiny model with int8 weights on the GPU stays close to the CPU" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const s = try offload.upload(gpu, &model, .{ .reserve = 0, .q8 = true });
    try testing.expect(s.q8 and s.skipped_bytes == 0);

    var cpu = try model_zig.State.init(gpa, &model);
    defer cpu.deinit();
    var dev = try model_zig.State.init(gpa, &model);
    defer dev.deinit();
    dev.gpu = gpu;
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    var sum: f64 = 0;
    const toks = parsed.value.object.get("tokens").?.array.items;
    for (toks) |t| {
        const a = (try model.step(&cpu, @intCast(t.integer), true)).?;
        const b = (try model.step(&dev, @intCast(t.integer), true)).?;
        sum += model_zig.kld.kl(a, b);
    }
    try testing.expect(sum / @as(f64, @floatFromInt(toks.len)) < 0.01);
    try testing.expect(!gpu.failed); // (the experts stay on the CPU here, so misses are expected)
}

test "decode on the GPU-resident trunk matches the CPU step" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    const s = try offload.upload(gpu, &model, .{ .reserve = 0 });
    try testing.expectEqual(@as(u64, 0), s.skipped_bytes);
    const dev = try model_zig.devstep.Dev.init(gpa, gpu, &model);
    defer dev.deinit();

    var cpu = try model_zig.State.init(gpa, &model);
    defer cpu.deinit();
    var gst = try model_zig.State.init(gpa, &model);
    defer gst.deinit();
    gst.gpu = gpu;
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    const toks = parsed.value.object.get("tokens").?.array.items;
    try dev.push(&gst);
    gst.dev = dev;
    var worst: f32 = 0;
    for (toks) |t| {
        const a = (try model.step(&cpu, @intCast(t.integer), true)).?;
        const b = (try model.step(&gst, @intCast(t.integer), true)).?;
        for (a, b) |x, y| worst = @max(worst, @abs(x - y) / (1 + @abs(x)));
    }
    try testing.expect(worst < 2e-3);
    // after the first token, segments replay as recorded graphs
    if (gpu.graphs_on) try testing.expect(gpu.replays > 0);
    // the GDN state comes back and the CPU carries on from it
    gst.dev = null;
    try dev.pull(&gst);
    const a = (try model.step(&cpu, 7, true)).?;
    const b = (try model.step(&gst, 7, true)).?;
    for (a, b) |x, y| try testing.expectApproxEqAbs(x, y, 2e-3 * (1 + @abs(x)));
    try testing.expect(!gpu.failed);
}

test "prefill with the GDN recurrence on the GPU matches the CPU prefill" {
    const gpa = testing.allocator;
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var model = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer model.deinit();
    _ = try offload.upload(gpu, &model, .{ .reserve = 0 });
    const dev = try model_zig.devstep.Dev.init(gpa, gpu, &model);
    defer dev.deinit();
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, tiny.golden, .{});
    defer parsed.deinit();
    const items = parsed.value.object.get("tokens").?.array.items;
    const toks = try gpa.alloc(u32, items.len);
    defer gpa.free(toks);
    for (items, toks) |v, *t| t.* = @intCast(v.integer);

    var cpu = try model_zig.State.init(gpa, &model);
    defer cpu.deinit();
    var gst = try model_zig.State.init(gpa, &model);
    defer gst.deinit();
    gst.gpu = gpu;
    gst.trunk = dev;
    gst.prefill_chunk = 5; // several chunks, so the state carries across them
    const a = (try model.prefill(&cpu, toks, true, null)).?;
    const b = (try model.prefill(&gst, toks, true, null)).?;
    for (a, b) |x, y| try testing.expectApproxEqAbs(x, y, 2e-3 * (1 + @abs(x)));
    try testing.expect(!gpu.failed);
}

test "int8 weights times int8 activations (dp4a) stay within rounding of the CPU" {
    const gpu = try gpuOrSkip();
    defer gpu.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x6b3);
    const rnd = prng.random();
    gpu.act8 = true;
    for ([_][2]usize{ .{ 3, 256 }, .{ 1030, 2048 }, .{ 64, 8192 } }) |rc| {
        const rows = rc[0];
        const cols = rc[1];
        const raw = try a.alloc(u16, rows * cols);
        for (raw) |*v| v.* = safetensors.f32ToBf16(rnd.floatNorm(f32));
        const m: Mat = .{ .enc = .bf16, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(raw) };
        try gpu.uploadQ8(m);
        const x = try a.alloc(f32, cols);
        for (x) |*v| v.* = rnd.floatNorm(f32);
        const want = try a.alloc(f32, rows);
        mat.matvec(m, x, want);
        var norm: f32 = 0;
        for (want) |v| norm = @max(norm, @abs(v));
        const dx = try gpu.allocF32(cols);
        defer gpu.freeDev(dx);
        const dy = try gpu.allocF32(rows);
        defer gpu.freeDev(dy);
        try gpu.put(dx, x);
        try gpu.quantX(dx, cols);
        try gpu.mvDev(m, dx, dy);
        const got = try a.alloc(f32, rows);
        try gpu.get(got, dy);
        for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 0.03 * norm);
    }
    try testing.expect(!gpu.failed);
}
