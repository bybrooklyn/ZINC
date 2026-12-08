//! Rotated bitplane experts: kernels, files and the tiny model widened to 128.
const std = @import("std");
const testing = std.testing;
const rot = @import("rot.zig");
const bpx = @import("bpx.zig");
const bp3 = @import("../quant/bp3.zig");
const q4 = @import("../quant/q4.zig");
const Mat = @import("mat.zig").Mat;
const mz = @import("model.zig");
const kld = @import("kld.zig");
const gl = @import("gptq_layer.zig");
const safetensors = @import("../pack/safetensors.zig");

/// Gaussian rows with a few columns 12x larger (the outliers rotation is for).
fn heavy(a: std.mem.Allocator, rnd: std.Random, rows: usize, cols: usize) ![]f32 {
    const w = try a.alloc(f32, rows * cols);
    for (w, 0..) |*v, i| v.* = rnd.floatNorm(f32) * @as(f32, if ((i % cols) % 61 == 7) 12 else 1);
    return w;
}

/// Relative error of the kernel output against the float W x, plain and rotated.
fn kernelErr(a: std.mem.Allocator, bits: u8, rows: usize, cols: usize, w: []const f32, x: []const f32, signs: ?[]const f32) !f64 {
    const G = 128;
    const m: Mat = .{ .enc = .f32, .rows = rows, .cols = cols, .data = std.mem.sliceAsBytes(w) };
    const tb: usize = if (bits == 3) bp3.tile_bytes else q4.tile_bytes;
    const data = try a.alignedAlloc(u8, .@"64", rows / 8 * cols / G * tb + 8);
    defer a.free(data);
    const sc = try a.alloc(u16, rows * cols / G);
    defer a.free(sc);
    _ = bpx.quantExpertRot(null, m, 0, rows, bits, null, signs, data, sc);
    const xr = try a.alloc(f32, cols);
    defer a.free(xr);
    @memcpy(xr, x);
    const aq = try a.alignedAlloc(i8, .@"64", cols);
    defer a.free(aq);
    var sum: [128]i32 = undefined;
    var s: [128]f32 = undefined;
    const na = cols / bpx.ag;
    bpx.quantRot(signs, xr, aq, sum[0..na], s[0..na]);
    const y = try a.alloc(f32, rows);
    defer a.free(y);
    if (bits == 3) {
        const bm: bp3.Bp3Matrix = .{ .rows = rows, .cols = cols, .n_groups = cols / G, .n_row_tiles = rows / 8, .planes = data.ptr, .scales_f16 = sc.ptr, .zeros_f16 = null };
        bpx.gemvGateUp(&bm, aq, sum[0..na], s[0..na], y);
    } else {
        const qm: q4.Q4Matrix = .{ .rows = rows, .cols = cols, .n_groups = cols / G, .n_row_tiles = rows / 8, .nibbles = data.ptr, .scales_f16 = sc.ptr, .zeros_f16 = null };
        bpx.gemvDown(&qm, aq, sum[0..na], s[0..na], y);
    }
    var num: f64 = 0;
    var den: f64 = 0;
    for (0..rows) |r| {
        var ref: f64 = 0;
        for (0..cols) |c| ref += @as(f64, w[r * cols + c]) * x[c];
        num += (y[r] - ref) * (y[r] - ref);
        den += ref * ref;
    }
    return @sqrt(num / den);
}

test "rotated experts: kernels give W x within quantization error, lower than plain on outlier columns" {
    const a = testing.allocator;
    var prng = std.Random.DefaultPrng.init(77);
    const rnd = prng.random();
    for ([_][3]usize{ .{ 3, 256, 2048 }, .{ 4, 256, 512 } }) |sh| {
        const bits: u8 = @intCast(sh[0]);
        const rows = sh[1];
        const cols = sh[2];
        const signs = try a.alloc(f32, cols);
        defer a.free(signs);
        rot.fillSigns(rot.seedFor(rot.default_seed, 5, bits - 3), signs);
        for ([_]bool{ false, true }) |outliers| {
            const w = if (outliers) try heavy(a, rnd, rows, cols) else blk: {
                const g = try a.alloc(f32, rows * cols);
                for (g) |*v| v.* = rnd.floatNorm(f32);
                break :blk g;
            };
            defer a.free(w);
            const x = try a.alloc(f32, cols);
            defer a.free(x);
            for (x) |*v| v.* = rnd.floatNorm(f32);
            const plain = try kernelErr(a, bits, rows, cols, w, x, null);
            const rotated = try kernelErr(a, bits, rows, cols, w, x, signs);
            std.debug.print("{d}-bit {d}x{d}{s}: relative output error plain {d:.4}, rotated {d:.4}\n", .{ bits, rows, cols, if (outliers) " outlier columns" else "", plain, rotated });
            const bound: f64 = if (bits == 3) 0.25 else 0.12;
            try testing.expect(rotated < bound);
            if (outliers) try testing.expect(rotated < 0.8 * plain) else try testing.expect(rotated < 1.15 * plain);
        }
    }
}

/// The tiny checkpoint widened to 128 (mount_test's widen), expert weights with outlier
/// columns.
pub fn widen(a: std.mem.Allocator) ![]u8 {
    var ck = mz.Checkpoint.init(testing.allocator);
    defer ck.deinit();
    try ck.addSafetensors(mz.testdata.model);
    var names: std.ArrayList([]const u8) = .empty;
    var it = ck.map.keyIterator();
    while (it.next()) |k| try names.append(a, k.*);
    std.mem.sort([]const u8, names.items, {}, struct {
        fn f(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.f);
    var hdr: std.Io.Writer.Allocating = .init(a);
    var data: std.ArrayList(u8) = .empty;
    var prng = std.Random.DefaultPrng.init(0x407);
    try hdr.writer.writeByte('{');
    for (names.items, 0..) |n, i| {
        const t = ck.get(n).?;
        const ex = std.mem.indexOf(u8, n, ".mlp.experts.") != null;
        const shape = try a.dupe(usize, t.shape);
        for (shape) |*d| d.* = switch (d.*) {
            48 => 128,
            192 => 512,
            20, 40 => if (ex) d.* * 128 / 20 else d.*,
            else => d.*,
        };
        const start = data.items.len;
        if (t.dtype == .i64) try data.appendSlice(a, t.data) else {
            var count: usize = 1;
            for (shape) |d| count *= d;
            const last = shape[shape.len - 1];
            for (0..count) |k| {
                const big = ex and (k % last) % 37 == 5;
                const v = safetensors.f32ToBf16(prng.random().floatNorm(f32) * @as(f32, if (big) 0.8 else 0.1));
                try data.appendSlice(a, std.mem.asBytes(&v));
            }
        }
        if (i > 0) try hdr.writer.writeByte(',');
        try hdr.writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":", .{ n, if (t.dtype == .i64) "I64" else "BF16" });
        try std.json.Stringify.value(shape, .{}, &hdr.writer);
        try hdr.writer.print(",\"data_offsets\":[{d},{d}]}}", .{ start, data.items.len });
    }
    try hdr.writer.writeByte('}');
    const h = hdr.written();
    const out = try a.alloc(u8, 8 + h.len + data.items.len);
    std.mem.writeInt(u64, out[0..8], h.len, .little);
    @memcpy(out[8..][0..h.len], h);
    @memcpy(out[8 + h.len ..], data.items);
    return out;
}

pub fn wideConfig(a: std.mem.Allocator) ![]u8 {
    var cfg = try a.dupe(u8, mz.testdata.config);
    cfg = try std.mem.replaceOwned(u8, a, cfg, "\"hidden_size\": 48", "\"hidden_size\": 128");
    return std.mem.replaceOwned(u8, a, cfg, "\"moe_intermediate_size\": 20", "\"moe_intermediate_size\": 128");
}

const tokens = [_]u32{ 7, 231, 101, 88, 175, 303, 257, 283, 173, 28, 34, 9, 140, 66 };

/// Mean KL of the attached experts against the bf16 experts over `tokens`, step by step;
/// also the KL of a batched prefill's last logits against the last step's.
fn meanKl(gpa: std.mem.Allocator, model: *const mz.Model) ![2]f64 {
    var ref = try mz.State.init(gpa, model);
    defer ref.deinit();
    ref.bf16_experts = true;
    var got = try mz.State.init(gpa, model);
    defer got.deinit();
    var s: f64 = 0;
    var q: []const f32 = &.{};
    for (tokens) |t| {
        const p = (try model.step(&ref, t, true)).?;
        q = (try model.step(&got, t, true)).?;
        s += kld.kl(p, q);
    }
    const last = try gpa.dupe(f32, q);
    defer gpa.free(last);
    var pf = try mz.State.init(gpa, model);
    defer pf.deinit();
    const b = (try model.prefill(&pf, &tokens, true, null)).?;
    return .{ s / tokens.len, kld.kl(last, b) };
}

const Sink = bpx.MemSink;

test "widened tiny model: a rotated bitplane file is close to bf16 and beats the plain one" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg = try wideConfig(a);
    const st = try widen(a);
    var ck = mz.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(st);
    var model = try mz.Model.init(gpa, &ck, cfg);
    defer model.deinit();
    const l = bpx.Layout.forModel(&model);
    try testing.expect(l.ok());
    const plain = try a.alignedAlloc(u8, .@"64", l.fileBytes());
    const old = try a.alignedAlloc(u8, .@"64", l.fileBytes());
    const rotated = try a.alignedAlloc(u8, .@"64", l.fileBytes());
    var s0: Sink = .{ .bytes = plain };
    _ = try bpx.fillRot(gpa, null, &model, null, null, false, &s0, null);
    var s1: Sink = .{ .bytes = old };
    _ = try bpx.fill(gpa, null, &model, null, false, &s1, null);
    var s2: Sink = .{ .bytes = rotated };
    _ = try bpx.fillRot(gpa, null, &model, null, rot.default_seed, false, &s2, null);
    // unrotated files are as before: no new header bytes, the same payload
    try testing.expectEqualSlices(u8, old, plain);
    try testing.expect(std.mem.allEqual(u8, plain[32..4096], 0));
    try testing.expect(!std.mem.eql(u8, plain[4096..], rotated[4096..]));

    try bpx.attach(&model, plain);
    try testing.expect(model.layers[0].moe.bp.?.rot == null);
    const kp = try meanKl(gpa, &model);
    try bpx.attach(&model, rotated);
    try testing.expect(model.layers[0].moe.bp.?.rot != null);
    const kr = try meanKl(gpa, &model);
    std.debug.print("widened tiny KL vs bf16: plain {e:.3}, rotated {e:.3} (prefill vs step: {e:.1}, {e:.1})\n", .{ kp[0], kr[0], kp[1], kr[1] });
    // (random weights with heavy outlier columns: both are far from bf16 at this size)
    try testing.expect(kr[0] < 0.75 * kp[0]);
    // decode and the batched prefill (bpBatch) rotate the same way
    try testing.expect(kr[1] < 1e-3);

    // GPTQ on rotated inputs: also close
    var prng = std.Random.DefaultPrng.init(3);
    const ids = try a.alloc(u32, 512);
    for (ids) |*t| t.* = prng.random().uintLessThan(u32, @intCast(model.cfg.vocab_size));
    var stt = try mz.State.init(gpa, &model);
    defer stt.deinit();
    stt.bf16_experts = true;
    var kg: [2]f64 = undefined;
    for ([_]?u64{ null, rot.default_seed }, 0..) |seed, i| {
        const gq = try a.alignedAlloc(u8, .@"64", l.fileBytes());
        @memset(gq, 0);
        var s3: Sink = .{ .bytes = gq };
        _ = try gl.fill(gpa, null, &model, &stt, ids, .{ .window = 256, .chunk = 128, .rot_seed = seed }, .{ .bpx = l }, &s3, null);
        const h = std.mem.bytesToValue(bpx.Header, gq[0..@sizeOf(bpx.Header)]);
        try testing.expect(h.rot == @intFromBool(seed != null) and h.rot_seed == (seed orelse 0));
        try bpx.attach(&model, gq);
        kg[i] = (try meanKl(gpa, &model))[0];
    }
    std.debug.print("widened tiny KL vs bf16: GPTQ plain {e:.3}, GPTQ rotated {e:.3}\n", .{ kg[0], kg[1] });
    try testing.expect(kg[1] < kg[0] and kg[1] < kr[0]);
    // what zn compile can turn on, rotated: loads, decodes, and stays near GPTQ rotated
    {
        const gq = try a.alignedAlloc(u8, .@"64", l.fileBytes());
        @memset(gq, 0);
        var s4: Sink = .{ .bytes = gq };
        _ = try gl.fill(gpa, null, &model, &stt, ids, .{ .window = 256, .chunk = 128, .rot_seed = rot.default_seed, .refine = 1, .scale_tune = true, .gptaq = true, .cap = 200 }, .{ .bpx = l }, &s4, null);
        try bpx.attach(&model, gq);
        const ko = try meanKl(gpa, &model);
        std.debug.print("widened tiny KL vs bf16: GPTQ rotated + refine, scale tune, gptaq, cap {e:.3} (prefill vs step {e:.1})\n", .{ ko[0], ko[1] });
        try testing.expect(ko[0] < kr[0] and ko[1] < 1e-3);
    }

    // unknown rotation kinds are refused
    std.mem.writeInt(u32, rotated[32..36], 2, .little);
    try testing.expectError(error.BadExpertsFile, bpx.attach(&model, rotated));
}

test "bpSplit: experts' rows across the pool give the one-expert-a-thread outputs bit for bit" {
    const gpa = testing.allocator;
    const moe = @import("moe.zig");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var ck = mz.Checkpoint.init(gpa);
    defer ck.deinit();
    try ck.addSafetensors(try widen(a));
    var model = try mz.Model.init(gpa, &ck, try wideConfig(a));
    defer model.deinit();
    const l = bpx.Layout.forModel(&model);
    const file = try a.alignedAlloc(u8, .@"64", l.fileBytes());
    var s: Sink = .{ .bytes = file };
    _ = try bpx.fillRot(gpa, null, &model, null, rot.default_seed, false, &s, null);
    try bpx.attach(&model, file);
    const c = &model.cfg;
    const H = c.hidden_size;
    const k = c.top_k;
    const pool = try @import("pool.zig").Pool.create(gpa, testing.io, 8);
    defer pool.destroy();
    var st = try mz.State.init(gpa, &model);
    defer st.deinit();
    const n = 3;
    var prng = std.Random.DefaultPrng.init(11);
    const x = try a.alloc(f32, n * H);
    for (x) |*v| v.* = prng.random().floatNorm(f32);
    // 2 experts (4 row parts each), then 3 (2 parts); one expert with a single token (gemv)
    for ([_][n * 3]u32{ .{ 1, 5, 0, 5, 1, 0, 1, 5, 0 }, .{ 1, 5, 2, 5, 1, 2, 6, 5, 2 } }) |sel| {
        var out: [2][]f32 = undefined;
        for (&out, [_]?*@import("pool.zig").Pool{ pool, null }) |*o, p| {
            var b = try moe.Batch.init(a, c, n);
            @memset(b.slot_y, 0);
            for (0..n * k) |i| {
                b.sel[i] = sel[i];
                b.wts[i] = if (i % k == 2) 0 else 0.25 + 0.1 * @as(f32, @floatFromInt(i)); // a hit: weight 0
            }
            st.pool = p;
            o.* = try a.alloc(f32, n * H);
            moe.batchChosen(c, &st, &model.layers[1].moe, 1, &b, n, x, o.*);
        }
        try testing.expectEqualSlices(f32, out[1], out[0]);
    }
    st.pool = null;
}
