//! batch_dev.zig on the tiny model: batched streams match each stream decoded alone.
const std = @import("std");
const testing = std.testing;
const Gpu = @import("gpu.zig").Gpu;
const offload = @import("offload.zig");
const model_zig = @import("model.zig");
const devstep = @import("devstep.zig");
const BatchDev = @import("batch_dev.zig").BatchDev;
const State = model_zig.State;
const argmax = @import("../tok/sampler.zig").argmax;
const tiny = @import("testdata.zig");

const prompts = [_][]const u32{ &.{ 11, 22, 33, 44, 55 }, &.{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38, 46, 264 }, &.{200}, &.{ 7, 7, 7 } };

/// Each prompt's greedy continuation, decoded alone on Dev.step.
fn alone(gpa: std.mem.Allocator, m: *const model_zig.Model, gpu: *Gpu, dev: *devstep.Dev, p: []const u32, out: []u32) !void {
    var st = try State.init(gpa, m);
    defer st.deinit();
    st.gpu = gpu;
    var tok = argmax((try m.prefill(&st, p, true, null)).?);
    try dev.push(&st);
    for (out) |*o| {
        o.* = tok;
        tok = argmax((try dev.step(m, &st, tok, true, null)).?);
    }
    try dev.pull(&st);
}

test "batched device streams decode as each would alone, through joins and solo steps" {
    const gpa = testing.allocator;
    const gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
    defer gpu.deinit();
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(tiny.model);
    var m = try model_zig.Model.init(gpa, &ckpt, tiny.config);
    defer m.deinit();
    _ = try offload.upload(gpu, &m, .{ .reserve = 0 });
    const dev = try devstep.Dev.init(gpa, gpu, &m);
    defer dev.deinit();
    defer devstep.gpu_attn = false;
    const V = m.cfg.vocab_size;
    const T = 12;
    for ([_]bool{ false, true }) |ga| {
        devstep.gpu_attn = ga;
        var want: [prompts.len][T]u32 = undefined;
        for (prompts, &want) |p, *w| try alone(gpa, &m, gpu, dev, p, w);

        var bd = BatchDev.init(gpa, dev, &m);
        defer bd.deinit();
        var sts: [prompts.len]State = undefined;
        var next: [prompts.len]u32 = undefined;
        var got: [prompts.len][T]u32 = undefined;
        var done: [prompts.len]usize = @splat(0);
        for (&sts, prompts, &next) |*st, p, *nx| {
            st.* = try State.init(gpa, &m);
            st.gpu = gpu;
            nx.* = argmax((try m.prefill(st, p, true, null)).?);
            try bd.attach(st);
        }
        defer for (&sts) |*st| st.deinit();
        const logits = try gpa.alloc(f32, prompts.len * V);
        defer gpa.free(logits);
        // which streams step together, tick by tick: joins, solos, a pair, all
        const plan = [_][]const usize{ &.{ 0, 1 }, &.{ 0, 1 }, &.{0}, &.{0}, &.{ 0, 1, 2 }, &.{1}, &.{ 2, 3 }, &.{ 0, 1, 2, 3 }, &.{ 0, 1, 2, 3 }, &.{3}, &.{ 1, 3 }, &.{ 0, 2 } };
        var rounds: usize = 0;
        while (rounds < 64) : (rounds += 1) {
            var any = false;
            for (plan) |ids| {
                var list: [prompts.len]*State = undefined;
                var toks: [prompts.len]u32 = undefined;
                var which: [prompts.len]usize = undefined;
                var n: usize = 0;
                for (ids) |i| if (done[i] < T) {
                    got[i][done[i]] = next[i];
                    done[i] += 1;
                    if (done[i] == T) continue;
                    list[n] = &sts[i];
                    toks[n] = next[i];
                    which[n] = i;
                    n += 1;
                };
                if (n == 0) continue;
                any = true;
                if (n == 1) {
                    next[which[0]] = argmax((try bd.single(&m, list[0], toks[0], null)).?);
                } else {
                    try bd.step(&m, list[0..n], toks[0..n], logits);
                    for (which[0..n], 0..) |i, t| next[i] = argmax(logits[t * V ..][0..V]);
                }
            }
            if (!any) break;
        }
        for (&want, &got) |w, g| try testing.expectEqualSlices(u32, &w, &g);
        for (&sts) |*st| try bd.detach(st);
        try testing.expect(bd.steps > 0);
        for (&sts, prompts) |st, p| try testing.expectEqual(p.len + T - 1, st.pos);
    }
    try testing.expect(!gpu.failed);
}
