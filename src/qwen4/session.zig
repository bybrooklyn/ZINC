const std = @import("std");
const model_zig = @import("model.zig");
const sampler = @import("../tok/sampler.zig");
const Snapshot = @import("snapshot.zig").Snapshot;

/// One conversation's worth of model state, plus the generation loop.
pub const Session = struct {
    model: *const model_zig.Model,
    st: model_zig.State,
    gpa: std.mem.Allocator,
    /// Every token the state has consumed, so a follow-up prompt that extends it skips them.
    history: std.ArrayList(u32) = .empty,
    prng: std.Random.DefaultPrng = .init(0x9042_CAFE),
    output: ?model_zig.RestrictedOutput = null,
    max_context: usize = 32768,
    tokens_generated: u64 = 0,
    prefix_reuses: u64 = 0,
    reused_tokens: usize = 0,
    /// The state at the end of the last prompt, and that prompt: the next request usually
    /// repeats it and adds a reply and a tool result, re-rendered a little differently.
    snap: ?Snapshot = null,
    snap_tokens: std.ArrayList(u32) = .empty,

    pub fn init(gpa: std.mem.Allocator, model: *const model_zig.Model, pool: ?*model_zig.Pool) !Session {
        var st = try model_zig.State.init(gpa, model);
        st.pool = pool;
        st.prefetch = pool != null;
        return .{ .model = model, .st = st, .gpa = gpa };
    }

    pub fn deinit(self: *Session) void {
        if (self.snap) |*sn| sn.deinit();
        self.snap_tokens.deinit(self.gpa);
        self.history.deinit(self.gpa);
        self.st.deinit();
    }

    fn forget(self: *Session) void {
        self.st.reset(self.model);
        self.history.clearRetainingCapacity();
        self.snap_tokens.clearRetainingCapacity(); // the caches it pointed into are gone
        self.reused_tokens = 0;
    }

    fn extends(prefix: []const u32, prompt: []const u32) bool {
        return prefix.len > 0 and prefix.len < prompt.len and std.mem.eql(u32, prefix, prompt[0..prefix.len]);
    }

    /// Feed `prompt`, then sample up to `max_tokens`, calling `on_token` for each.
    /// Stops at `stop_id` or the model's EOS; neither is reported.
    pub fn generateStream(
        self: *Session,
        alloc: std.mem.Allocator,
        prompt: []const u32,
        max_tokens: usize,
        stop_id: ?u32,
        params: sampler.SampleParams,
        ctx: anytype,
        comptime on_token: fn (@TypeOf(ctx), u32) anyerror!void,
    ) !usize {
        if (prompt.len == 0) return error.EmptyPrompt;
        if (prompt.len >= self.max_context) return error.ContextTooLong;
        errdefer self.forget();

        var start: usize = 0;
        if (extends(self.history.items, prompt)) {
            start = self.history.items.len;
        } else if (self.snap != null and extends(self.snap_tokens.items, prompt)) {
            self.snap.?.restore(&self.st);
            start = self.snap_tokens.items.len;
            self.history.clearRetainingCapacity();
            try self.history.appendSlice(self.gpa, self.snap_tokens.items);
        } else self.forget();
        if (start > 0) self.prefix_reuses += 1;
        self.reused_tokens = start;

        var logits = (try self.model.prefill(&self.st, prompt[start..], true, self.output)).?;
        try self.history.appendSlice(self.gpa, prompt[start..]);
        if (self.snap == null) self.snap = try Snapshot.init(self.gpa, &self.st);
        self.snap.?.save(&self.st);
        self.snap_tokens.clearRetainingCapacity();
        try self.snap_tokens.appendSlice(self.gpa, prompt);

        const budget = @min(max_tokens, self.max_context - prompt.len);
        var produced: usize = 0;
        while (produced < budget) {
            const index = try sampler.sample(alloc, logits, params, self.prng.random());
            const next = if (self.output) |o| o.ids[index] else index;
            if (next == self.model.cfg.eos_token_id) break;
            if (stop_id) |s| {
                if (next == s) break;
            }
            try on_token(ctx, next);
            produced += 1;
            self.tokens_generated += 1;
            if (produced == budget) break;
            logits = (try self.model.stepWithOutput(&self.st, next, true, self.output)).?;
            try self.history.append(self.gpa, next);
        }
        return produced;
    }

    pub fn generate(self: *Session, alloc: std.mem.Allocator, prompt: []const u32, max_tokens: usize, stop_id: ?u32, params: sampler.SampleParams) ![]u32 {
        const Ctx = struct {
            alloc: std.mem.Allocator,
            list: std.ArrayList(u32) = .empty,
            fn cb(c: *@This(), id: u32) !void {
                try c.list.append(c.alloc, id);
            }
        };
        var ctx: Ctx = .{ .alloc = alloc };
        errdefer ctx.list.deinit(alloc);
        _ = try self.generateStream(alloc, prompt, max_tokens, stop_id, params, &ctx, Ctx.cb);
        return ctx.list.toOwnedSlice(alloc);
    }
};

const testing = std.testing;
const testdata = @import("testdata.zig");

test "Session: greedy output is the argmax chain, and an extended prompt reuses state" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();
    var s = try Session.init(gpa, &model, null);
    defer s.deinit();

    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    const a = try s.generate(gpa, &prompt, 6, null, .{});
    defer gpa.free(a);
    try testing.expectEqual(@as(usize, 0), s.reused_tokens);

    // reference: feed prompt + a[0..n] from scratch; the argmax after each must be a[n]
    var st = try model_zig.State.init(gpa, &model);
    defer st.deinit();
    var logits: []const f32 = &.{};
    for (prompt) |t| logits = (try model.step(&st, t, true)).?;
    for (a) |want| {
        try testing.expectEqual(want, sampler.argmax(logits));
        logits = (try model.step(&st, want, true)).?;
    }

    // same conversation continued: only the new tokens are fed, and the result is unchanged
    var longer: [5 + 5 + 2]u32 = undefined;
    @memcpy(longer[0..5], &prompt);
    @memcpy(longer[5..10], a[0..5]);
    longer[10] = 7;
    longer[11] = 99;
    const b = try s.generate(gpa, &longer, 4, null, .{});
    defer gpa.free(b);
    try testing.expectEqual(@as(usize, 10), s.reused_tokens);

    var fresh = try Session.init(gpa, &model, null);
    defer fresh.deinit();
    const c = try fresh.generate(gpa, &longer, 4, null, .{});
    defer gpa.free(c);
    try testing.expectEqualSlices(u32, c, b);

    // the next turn repeats the last prompt but renders the reply differently: the state
    // comes back from the snapshot at the end of that prompt, and the answer is unchanged
    var next: [12 + 3]u32 = undefined;
    @memcpy(next[0..12], &longer);
    next[12] = 5;
    next[13] = 6;
    next[14] = 8;
    const d = try s.generate(gpa, &next, 4, null, .{});
    defer gpa.free(d);
    try testing.expectEqual(@as(usize, 12), s.reused_tokens);
    var fresh2 = try Session.init(gpa, &model, null);
    defer fresh2.deinit();
    const e = try fresh2.generate(gpa, &next, 4, null, .{});
    defer gpa.free(e);
    try testing.expectEqualSlices(u32, e, d);

    try testing.expectError(error.ContextTooLong, blk: {
        s.max_context = 8;
        break :blk s.generate(gpa, &longer, 4, null, .{});
    });
}

test "restricted tiny model matches full logits and masked greedy generation" {
    const gpa = testing.allocator;
    var ckpt = model_zig.Checkpoint.init(gpa);
    defer ckpt.deinit();
    try ckpt.addSafetensors(testdata.model);
    var model = try model_zig.Model.init(gpa, &ckpt, testdata.config);
    defer model.deinit();

    const pool = try model_zig.Pool.create(gpa, testing.io, 4);
    defer pool.destroy();
    var session = try Session.init(gpa, &model, pool);
    defer session.deinit();
    var full = try model_zig.State.init(gpa, &model);
    defer full.deinit();

    var ids: [107]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i * 3);
    var compact: [ids.len]f32 = undefined;
    const output: model_zig.RestrictedOutput = .{ .ids = &ids, .logits = &compact };
    session.output = output;

    const prompt = [_]u32{ 11, 22, 33, 44, 55 };
    var logits: []const f32 = undefined;
    for (prompt) |id| {
        logits = (try model.step(&full, id, true)).?;
        _ = try model.stepWithOutput(&session.st, id, true, output);
        for (ids, compact) |row, value| {
            try testing.expectEqual(@as(u32, @bitCast(logits[row])), @as(u32, @bitCast(value)));
        }
    }

    var expected: [6]u32 = undefined;
    for (&expected) |*id| {
        var masked: [320]f32 = @splat(-std.math.inf(f32));
        for (ids) |row| masked[row] = logits[row];
        id.* = sampler.argmax(&masked);
        try testing.expect(id.* != model.cfg.eos_token_id);
        logits = (try model.step(&full, id.*, true)).?;
    }
    const generated = try session.generate(gpa, &prompt, expected.len, null, .{});
    defer gpa.free(generated);
    try testing.expectEqualSlices(u32, &expected, generated);

    const stopped = try session.generate(gpa, &prompt, expected.len, expected[0], .{});
    defer gpa.free(stopped);
    try testing.expectEqual(@as(usize, 0), stopped.len);

    const eos = [_]u32{model.cfg.eos_token_id};
    session.output = .{ .ids = &eos, .logits = compact[0..1] };
    const eos_stopped = try session.generate(gpa, &prompt, expected.len, null, .{});
    defer gpa.free(eos_stopped);
    try testing.expectEqual(@as(usize, 0), eos_stopped.len);

    // A regular step still fills the entire state.logits array.
    session.st.reset(&model);
    full.reset(&model);
    for (prompt) |id| {
        _ = try model.step(&session.st, id, true);
        _ = try model.step(&full, id, true);
    }
    try testing.expectEqualSlices(f32, full.logits, session.st.logits);
}
