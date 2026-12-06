const std = @import("std");
const model_zig = @import("model.zig");
const sampler = @import("../tok/sampler.zig");

/// One conversation's worth of model state, plus the generation loop.
pub const Session = struct {
    model: *const model_zig.Model,
    st: model_zig.State,
    gpa: std.mem.Allocator,
    /// Every token the state has consumed, so a follow-up prompt that extends it skips them.
    history: std.ArrayList(u32) = .empty,
    prng: std.Random.DefaultPrng = .init(0x9042_CAFE),
    max_context: usize = 32768,
    tokens_generated: u64 = 0,
    prefix_reuses: u64 = 0,
    reused_tokens: usize = 0,

    pub fn init(gpa: std.mem.Allocator, model: *const model_zig.Model, pool: ?*model_zig.Pool) !Session {
        var st = try model_zig.State.init(gpa, model);
        st.pool = pool;
        st.prefetch = pool != null;
        return .{ .model = model, .st = st, .gpa = gpa };
    }

    pub fn deinit(self: *Session) void {
        self.history.deinit(self.gpa);
        self.st.deinit();
    }

    fn forget(self: *Session) void {
        self.st.reset(self.model);
        self.history.clearRetainingCapacity();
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
        var consistent = false; // true while state and history agree, so an error need not reset
        errdefer if (!consistent) self.forget();

        const seen = self.history.items;
        var start: usize = 0;
        if (seen.len > 0 and seen.len < prompt.len and std.mem.eql(u32, seen, prompt[0..seen.len])) {
            start = seen.len;
            self.prefix_reuses += 1;
        } else self.forget();
        self.reused_tokens = start;

        var logits: []const f32 = &.{};
        for (prompt[start..], start..) |t, i| {
            if (try self.model.step(&self.st, t, i + 1 == prompt.len)) |l| logits = l;
            try self.history.append(self.gpa, t);
        }

        const budget = @min(max_tokens, self.max_context - prompt.len);
        var produced: usize = 0;
        while (produced < budget) {
            const next = try sampler.sample(alloc, logits, params, self.prng.random());
            if (next == self.model.cfg.eos_token_id) break;
            if (stop_id) |s| {
                if (next == s) break;
            }
            consistent = true;
            try on_token(ctx, next);
            consistent = false;
            produced += 1;
            self.tokens_generated += 1;
            if (produced == budget) break;
            logits = (try self.model.step(&self.st, next, true)).?;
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

    try testing.expectError(error.ContextTooLong, blk: {
        s.max_context = 8;
        break :blk s.generate(gpa, &longer, 4, null, .{});
    });
}
