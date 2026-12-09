//! round_x.zig on the wide tiny model: a round's rows get the logits steps get, with the
//! CPU's experts, resident layers and a cache of two slots; rotated bitplane experts, then
//! a mixed-format file (unrotated; Q8 layers stay on the CPU).
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const model_zig = @import("model.zig");
const devstep = @import("devstep.zig");
const verify_dev = @import("verify_dev.zig");
const xcache = @import("xcache.zig");
const bpx = @import("bpx.zig");
const kld = @import("kld.zig");
const Wide = @import("determinism_test.zig").Wide;

const prompt = [_]u32{ 3, 141, 59, 26, 5, 35, 89, 79 };
const toks = [_]u32{ 17, 250, 99, 4, 61 };

test "a round serves resident and cached experts from VRAM for every row, as steps do" {
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    try check(&w.model, "rotated");
}

test "a round on a mixed-format file: unrotated experts, Q8 layers on the CPU" {
    var w: Wide = undefined;
    try w.init();
    defer w.deinit();
    const m = &w.model;
    var l = bpx.Layout.forModel(m);
    const gk = [_]bpx.Kind{ .bp2, .q4, .q8, .bp3, .bp2 };
    const dk = [_]bpx.Kind{ .bp3, .q8, .q4, .bp2, .q4 };
    for (0..l.layers) |li| {
        l.plan.gu[li] = gk[li % 5];
        l.plan.dn[li] = dk[li % 5];
    }
    const bytes = try w.arena.allocator().alignedAlloc(u8, .@"64", l.fileBytes());
    var sink: bpx.MemSink = .{ .bytes = bytes };
    _ = try bpx.fillPlan(testing.allocator, null, m, null, null, &l.plan, false, &sink, null);
    try bpx.attach(m, bytes);
    try check(m, "mixed");
}

fn check(m: *model_zig.Model, name: []const u8) !void {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    const c = &m.cfg;
    const V = c.vocab_size;
    const L = m.layers.len;
    _ = try offload.upload(gpu, m, .{ .reserve = 0 });
    const dev = try devstep.Dev.init(gpa, gpu, m);
    defer dev.deinit();
    defer devstep.cpu_route = false;
    const sb = xcache.XCache.slotBytes(c.hidden_size, c.moe_inter);
    const want = try gpa.alloc(f32, 3 * toks.len * V);
    defer gpa.free(want);
    const got = want[toks.len * V ..][0 .. toks.len * V];
    const cpu = want[2 * toks.len * V ..]; // the round with the CPU's experts
    // CPU experts; resident layers (routed on the GPU, then on the CPU); two slots
    for (0..4) |pass| {
        if (dev.xc) |x| x.deinit();
        dev.xc = null;
        if (pass > 0) dev.xc = (try xcache.XCache.init(gpa, gpu, L, c.num_experts, c.hidden_size, c.moe_inter, if (pass == 3) 2 * L * sb else 0, c.top_k, .{})).?;
        if (pass == 1 or pass == 2) for (m.layers, 0..) |*l, li| if (bpx.cacheable(l.moe.bp.?)) try dev.xc.?.makeResident(li, l.moe.bp.?);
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
        std.debug.print("round vs steps, {s}, pass {d}: mean KL {e:.2}\n", .{ name, pass, kl });
        try testing.expect(kl < 1e-6); // a dropped GPU sum is off by far more
        // the GPU's experts sum as the CPU's: the round is the CPU's bit for bit
        if (pass == 0) @memcpy(cpu, got) else try testing.expectEqualSlices(u32, @ptrCast(cpu), @ptrCast(got));
    }
    try testing.expect(!gpu.failed);
}
