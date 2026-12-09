//! The correction head on the device step and in verify rounds: steps move the logits as host
//! steps do, a round gives the steps' logits with it on (round_x_test's setup).
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const model = @import("model.zig");
const Pool = @import("pool.zig").Pool;
const verify_dev = @import("verify_dev.zig");
const kld = @import("kld.zig");
const dt = @import("determinism_test.zig");

const prompt = [_]u32{ 3, 141, 59, 26, 5, 35, 89, 79 };
const toks = [_]u32{ 17, 250, 99, 4, 61 };

const Path = enum { host, steps, round };

/// toks' logits after the prompt: host steps, device steps or one verify round.
fn run(m: *const model.Model, gpu: *Gpu, pool: *Pool, path: Path) ![]f32 {
    const gpa = testing.allocator;
    const V = m.cfg.vocab_size;
    var st = try model.State.init(gpa, m);
    defer st.deinit();
    st.pool = pool;
    const out = try gpa.alloc(f32, toks.len * V);
    errdefer gpa.free(out);
    if (path != .host) st.gpu = gpu;
    _ = try m.prefill(&st, &prompt, false, null);
    if (path == .host) {
        for (toks, 0..) |t, i| @memcpy(out[i * V ..][0..V], (try m.step(&st, t, true)).?);
        return out;
    }
    const d = try model.devstep.Dev.init(gpa, gpu, m);
    defer d.deinit();
    try testing.expect((d.qd != null) == (m.qch != null));
    try d.push(&st);
    st.dev = d;
    if (path == .steps) {
        for (toks, 0..) |t, i| @memcpy(out[i * V ..][0..V], (try m.step(&st, t, true)).?);
    } else {
        try verify_dev.run(m, &st, d, &toks, &.{toks.len}, out, null);
        try verify_dev.keep(m, &st, d, 0, &toks, toks.len);
    }
    try testing.expectEqual(prompt.len + toks.len, st.pos);
    return out;
}

test "qch on the GPU: device steps and verify rounds move the logits as host steps do" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: dt.Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const pool = try Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    const H = m.cfg.hidden_size;
    const V = m.cfg.vocab_size;
    const r = 4;
    const ab = try gpa.alloc(f32, 2 * r * H);
    defer gpa.free(ab);
    for (ab, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.03 - 0.09;
    var off: [3][]f32 = undefined;
    var on: [3][]f32 = undefined;
    for (std.enums.values(Path), 0..) |p, i| off[i] = try run(m, gpu, pool, p);
    m.qch = .{ .H = H, .r = r, .act = false, .a = ab[0 .. r * H], .b = ab[r * H ..] };
    defer m.qch = null;
    for (std.enums.values(Path), 0..) |p, i| on[i] = try run(m, gpu, pool, p);
    defer for (off, on) |x, y| {
        gpa.free(x);
        gpa.free(y);
    };
    // device steps: the head moves each logit as on the host
    var moved: f32 = 0;
    for (on[0], off[0], on[1], off[1]) |h1, h0, d1, d0| {
        moved = @max(moved, @abs(h1 - h0));
        try testing.expectApproxEqAbs(h1 - h0, d1 - d0, 3e-3 + 0.02 * @abs(h1 - h0));
    }
    try testing.expect(moved > 0.1);
    // a round: the steps' logits, head and all
    for (0..2) |k| {
        const s = if (k == 0) off else on;
        var kl: f64 = 0;
        for (0..toks.len) |i| kl += kld.kl(s[1][i * V ..][0..V], s[2][i * V ..][0..V]);
        std.debug.print("qch on the GPU, a round vs steps, head {s}: mean KL {e:.2}\n", .{ if (k == 0) "off" else "on", kl / toks.len });
        try testing.expect(kl / toks.len < 1e-6);
    }
}
