//! round_x.zig on the wide tiny model (rotated bitplane experts): a round's rows get the
//! logits steps get, with the CPU's experts, resident layers and a cache of two slots.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const model_zig = @import("model.zig");
const devstep = @import("devstep.zig");
const verify_dev = @import("verify_dev.zig");
const xcache = @import("xcache.zig");
const kld = @import("kld.zig");

const prompt = [_]u32{ 3, 141, 59, 26, 5, 35, 89, 79 };
const toks = [_]u32{ 17, 250, 99, 4, 61 };

test "a round serves resident and cached experts from VRAM for every row, as steps do" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var w: @import("determinism_test.zig").Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    const c = &m.cfg;
    const V = c.vocab_size;
    const L = m.layers.len;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const dev = try devstep.Dev.init(gpa, gpu, m);
    defer dev.deinit();
    defer devstep.cpu_route = false;
    const sb = xcache.XCache.slotBytes(c.hidden_size, c.moe_inter);
    const want = try gpa.alloc(f32, 2 * toks.len * V);
    defer gpa.free(want);
    const got = want[toks.len * V ..];
    // CPU experts; every layer resident (routed on the GPU, then on the CPU); two slots
    for (0..4) |pass| {
        if (dev.xc) |x| x.deinit();
        dev.xc = null;
        if (pass > 0) dev.xc = (try xcache.XCache.init(gpa, gpu, L, c.num_experts, c.hidden_size, c.moe_inter, if (pass == 3) 2 * L * sb else 0, c.top_k)).?;
        if (pass == 1 or pass == 2) for (m.layers, 0..) |*l, li| try dev.xc.?.makeResident(li, l.moe.bp.?);
        devstep.cpu_route = pass == 2;
        for (0..2) |k| {
            var st = try model_zig.State.init(gpa, m);
            defer st.deinit();
            st.gpu = gpu;
            _ = try m.prefill(&st, &prompt, false, null);
            try dev.push(&st);
            st.dev = dev;
            if (k == 0) {
                for (toks, 0..) |t, i| @memcpy(want[i * V ..][0..V], (try m.step(&st, t, true)).?);
            } else {
                const used0 = if (dev.vf) |v| v.prof.gpu_uses else 0;
                try verify_dev.run(m, &st, dev, &toks, &.{toks.len}, got, null);
                try verify_dev.keep(m, &st, dev, 0, &toks, toks.len);
                const used = dev.vf.?.prof.gpu_uses - used0;
                if (pass == 0) try testing.expectEqual(0, used) else try testing.expect(used > 0);
            }
            try testing.expectEqual(prompt.len + toks.len, st.pos);
            try dev.pull(&st);
        }
        var kl: f64 = 0;
        for (0..toks.len) |i| kl += kld.kl(want[i * V ..][0..V], got[i * V ..][0..V]);
        kl /= toks.len;
        std.debug.print("round vs steps, pass {d}: mean KL {e:.2}\n", .{ pass, kl });
        try testing.expect(kl < 1e-3);
    }
    try testing.expect(!gpu.failed);
}
