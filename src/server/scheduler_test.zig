//! The scheduler on the tiny model: concurrent requests give each one's sequential reply.
const std = @import("std");
const testing = std.testing;
const engine = @import("../engine/model.zig");
const Session = engine.Session;
const Slots = @import("slots.zig").Slots;
const Scheduler = @import("scheduler.zig").Scheduler;
const sampler = @import("../tok/sampler.zig");
const Gpu = @import("../engine/gpu.zig").Gpu;
const offload = @import("../engine/offload.zig");
const devstep = @import("../engine/devstep.zig");

const Rig = struct {
    ckpt: engine.Checkpoint,
    model: engine.Model,
    gpu: ?*Gpu = null,
    dev: ?*devstep.Dev = null,

    fn init(r: *Rig, gpa: std.mem.Allocator, on_gpu: bool) !void {
        r.* = .{ .ckpt = engine.Checkpoint.init(gpa), .model = undefined };
        try r.ckpt.addSafetensors(engine.testdata.model);
        r.model = try engine.Model.init(gpa, &r.ckpt, engine.testdata.config);
        if (!on_gpu) return;
        r.gpu = Gpu.init(gpa, 0) catch return error.SkipZigTest;
        _ = try offload.upload(r.gpu.?, &r.model, .{ .reserve = 0 });
        r.dev = try devstep.Dev.init(gpa, r.gpu.?, &r.model);
    }

    fn deinit(r: *Rig) void {
        if (r.dev) |d| d.deinit();
        r.model.deinit();
        r.ckpt.deinit();
        if (r.gpu) |g| g.deinit();
    }

    fn settings(r: *Rig) @import("slots.zig").Settings {
        return .{ .max_context = 4096, .gpu = r.gpu, .dev = r.dev, .prefill_chunk = 4 };
    }
};

const Client = struct {
    prompt: []const u32,
    max: usize = 12,
    params: sampler.SampleParams = .{},
    seed: u64 = 1,
    cancel_after: ?usize = null,
    // results
    got: std.ArrayList(u32) = .empty,
    err: ?anyerror = null,
    truncated: bool = false,

    fn onToken(c: *Client, id: u32) !void {
        if (c.cancel_after) |k| if (c.got.items.len == k) return error.ClientDisconnected;
        try c.got.append(testing.allocator, id);
    }

    fn run(c: *Client, s: *Scheduler, m: *const engine.Model) void {
        var f = Session.front(testing.allocator, m, s.runner(), 4096);
        f.prng = .init(c.seed);
        _ = f.generateStream(testing.allocator, c.prompt, c.max, null, c.params, c, onToken) catch |e| {
            c.err = e;
        };
        c.truncated = f.truncated;
    }
};

/// Each client's reply from a fresh session of its own.
fn alone(gpa: std.mem.Allocator, rig: *Rig, c: *const Client) ![]u32 {
    var s = try Session.init(gpa, &rig.model, null);
    defer s.deinit();
    s.st.gpu = rig.gpu;
    s.st.dev = rig.dev;
    s.st.trunk = rig.dev;
    s.st.prefill_chunk = 4;
    s.prng = .init(c.seed);
    return s.generate(gpa, c.prompt, c.max, null, c.params);
}

/// The clients at once: none starts before all are queued.
fn runAll(s: *Scheduler, m: *const engine.Model, cs: []Client) !void {
    var ts: [8]std.Thread = undefined;
    s.hold.store(true, .release);
    for (cs, 0..) |*c, i| ts[i] = try std.Thread.spawn(.{}, Client.run, .{ c, s, m });
    while (s.waiting() < cs.len) std.Thread.yield() catch {};
    s.hold.store(false, .release);
    for (ts[0..cs.len]) |t| t.join();
}

const long = blk: {
    var p: [40]u32 = undefined;
    for (&p, 0..) |*t, i| t.* = @intCast((i * 37 + 5) % 250);
    break :blk p;
};

fn check(on_gpu: bool) !void {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, on_gpu);
    defer rig.deinit();
    defer devstep.gpu_attn = false;
    devstep.gpu_attn = on_gpu;
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 4, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 5 });
    defer s.destroy();
    s.cache.min_len = 8;
    try s.start();

    // four at once, prompts of every length (prefill interleaves with decode), one sampled
    var cs = [_]Client{
        .{ .prompt = long[0..30] },
        .{ .prompt = &.{ 11, 22, 33, 44, 55 }, .max = 20 },
        .{ .prompt = &.{200}, .params = .{ .temperature = 0.8, .top_k = 20 }, .seed = 77 },
        .{ .prompt = &.{ 3, 141, 59, 26, 5, 35, 89, 79, 32, 38, 46, 264 }, .max = 3 },
    };
    defer for (&cs) |*c| c.got.deinit(gpa);
    try runAll(s, &rig.model, &cs);
    for (&cs) |*c| {
        try testing.expectEqual(@as(?anyerror, null), c.err);
        const want = try alone(gpa, &rig, c);
        defer gpa.free(want);
        try testing.expectEqualSlices(u32, want, c.got.items);
    }
    try testing.expect(s.max_batch >= 2);
    if (on_gpu) try testing.expect(s.bd.?.steps > 0);

    // a client that leaves mid-stream; the others go on unchanged
    var cs2 = [_]Client{
        .{ .prompt = &.{ 9, 8, 7 }, .max = 30, .cancel_after = 4 },
        .{ .prompt = &.{ 1, 2, 3, 4 }, .max = 16 },
        .{ .prompt = long[0..25], .max = 30, .cancel_after = 0 },
    };
    defer for (&cs2) |*c| c.got.deinit(gpa);
    try runAll(s, &rig.model, &cs2);
    try testing.expectEqual(@as(?anyerror, error.ClientDisconnected), cs2[0].err);
    try testing.expectEqual(@as(usize, 4), cs2[0].got.items.len);
    try testing.expectEqual(@as(?anyerror, error.ClientDisconnected), cs2[2].err);
    try testing.expectEqual(@as(?anyerror, null), cs2[1].err);
    const want1 = try alone(gpa, &rig, &cs2[1]);
    defer gpa.free(want1);
    try testing.expectEqualSlices(u32, want1, cs2[1].got.items);
    // the slots are free again
    for (slots.busy) |b| try testing.expect(!b);

    // shared prefixes: the second conversation marks where it parts from the first, the
    // third restores that state instead of prefilling it
    var shared: [3][36]u32 = undefined;
    for (&shared, 0..) |*p, i| {
        @memcpy(p[0..30], long[0..30]);
        for (p[30..], 0..) |*t, j| t.* = @intCast(100 + i * 10 + j);
    }
    const hits = s.cache.hits;
    for (&shared) |*p| {
        var one = [_]Client{.{ .prompt = p, .max = 6 }};
        defer one[0].got.deinit(gpa);
        try runAll(s, &rig.model, &one);
        const want = try alone(gpa, &rig, &one[0]);
        defer gpa.free(want);
        try testing.expectEqualSlices(u32, want, one[0].got.items);
    }
    try testing.expect(s.cache.hits > hits);
    try testing.expect(s.cache.held <= s.cache.budget);
}

test "scheduler: concurrent streams match sequential runs, cancel alone, share prefixes (host)" {
    try check(false);
}

test "scheduler: the same on the GPU trunk (batch_dev)" {
    try check(true);
}

test "scheduler: a small prefix budget evicts and stays bounded" {
    const gpa = testing.allocator;
    var rig: Rig = undefined;
    try rig.init(gpa, false);
    defer rig.deinit();
    var slots = try Slots.init(gpa, &rig.model, rig.settings(), 2, std.math.maxInt(usize));
    defer slots.deinit();
    const s = try Scheduler.create(gpa, testing.io, &slots, .{ .chunk = 8, .boundary = 999 });
    defer s.destroy();
    s.cache.min_len = 8;
    try s.start();
    // each prompt's "system block" ends at token 999: a cache entry each
    var ps: [4][24]u32 = undefined;
    for (&ps, 0..) |*p, i| {
        for (p, 0..) |*t, j| t.* = @intCast((i * 31 + j * 7) % 250);
        p[12] = 999 % 256;
    }
    s.opts.boundary = 999 % 256;
    for (&ps, 0..) |*p, i| {
        var one = [_]Client{.{ .prompt = p, .max = 2 }};
        defer one[0].got.deinit(gpa);
        try runAll(s, &rig.model, &one);
        try testing.expectEqual(@as(?anyerror, null), one[0].err);
        if (i == 0) s.cache.budget = s.cache.held * 3 / 2; // room for one
    }
    try testing.expect(s.cache.puts >= 3);
    try testing.expect(s.cache.evictions >= 2);
    try testing.expect(s.cache.held <= s.cache.budget);
    try testing.expectEqual(@as(usize, 1), s.cache.entries.items.len);
}
