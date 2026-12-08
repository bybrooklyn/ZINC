//! `zn bench step rounds` on step_bench's synthetic model: speculative rounds of n = 1..9
//! rows (verify_dev, all kept) against plain steps, the skinny multiplies against the
//! batched ones (ZINC_NO_SKINNY), interleaved, medians: ms a round, its CPU experts, the
//! rest (trunk), scaled to 40 layers, and round(n) / step.
const std = @import("std");
const engine = @import("../engine/model.zig");
const verify_dev = @import("../engine/verify_dev.zig");
const gpu_zig = @import("../engine/gpu.zig");
const Gpu = engine.Gpu;

const max_n = 9;
const reps = 15;

fn ms(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}

fn median(x: []f64) f64 {
    std.mem.sort(f64, x, {}, std.sort.asc(f64));
    return x[x.len / 2];
}

pub fn run(gpa: std.mem.Allocator, model: *const engine.Model, st: *engine.State, d: *engine.devstep.Dev, out: *std.Io.Writer) !void {
    const V = model.cfg.vocab_size;
    const sc = 40 / @as(f64, @floatFromInt(model.layers.len));
    d.greedy_rounds = true; // as greedy decoding: each row's argmax comes back
    defer d.greedy_rounds = false;
    const logits = try gpa.alloc(f32, max_n * V);
    defer gpa.free(logits);
    // [skinny][n] (n = 0: a plain step) wall and CPU-expert ms
    var w: [2][max_n + 1][reps]f64 = undefined;
    var e: [2][max_n + 1][reps]f64 = undefined;
    var toks: [max_n]u32 = undefined;
    for (0..reps + 2) |r| for (0..2) |k| for (0..max_n + 1) |n| {
        gpu_zig.skinny_off = k == 0;
        for (&toks, 0..) |*x, i| x.* = @intCast((r * 131 + n * 17 + i * 7) % V);
        const e0 = st.step_prof.moe;
        const w0 = Gpu.now();
        if (n == 0) {
            _ = try model.step(st, toks[0], true);
        } else {
            try verify_dev.run(model, st, d, toks[0..n], &.{n}, logits, null);
            try verify_dev.keep(model, st, d, 0, toks[0..n], n);
        }
        if (r < 2) continue; // graphs recorded
        w[k][n][r - 2] = ms(Gpu.now() - w0);
        e[k][n][r - 2] = ms(st.step_prof.moe - e0);
    };
    gpu_zig.skinny_off = false;
    try out.print("rounds, 40 layers (x{d:.0}): ms a round = CPU experts + the rest; /step\n", .{sc});
    try out.writeAll("rows |        batched: ms   exp  rest  /step |         skinny: ms   exp  rest  /step\n");
    var m: [2][max_n + 1][2]f64 = undefined;
    for (0..2) |k| for (0..max_n + 1) |n| {
        m[k][n] = .{ median(&w[k][n]) * sc, median(&e[k][n]) * sc };
    };
    for (0..max_n + 1) |n| {
        if (n == 0) try out.writeAll("step |") else try out.print("{d:>4} |", .{n});
        for (0..2) |k| {
            const x = m[k][n];
            try out.print("  {d:>15.2} {d:>5.2} {d:>5.2} {d:>5.2} |", .{ x[0], x[1], x[0] - x[1], x[0] / m[k][0][0] });
        }
        try out.writeAll("\n");
    }
}
