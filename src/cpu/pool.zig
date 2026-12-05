const std = @import("std");
const barrier = @import("barrier.zig");

extern "c" fn qwen4_pin_thread_cpu(cpu_id: c_int) void;

pub const TaskFn = *const fn (ctx: *anyopaque, worker_id: usize) void;

/// Persistent zero-spawn worker pool synchronized by our 0.20 us sense-reversing SpinBarrier.
/// Eliminates all pthread_create/join overhead across the 40 MoE layers per token.
pub const WorkerPool = struct {
    n_workers: usize,
    bar_start: barrier.SpinBarrier,
    bar_done: barrier.SpinBarrier,
    threads: [16]?std.Thread = @splat(null),
    active_fn: ?TaskFn = null,
    active_ctx: ?*anyopaque = null,
    stop_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    pub fn init(n_workers: usize) WorkerPool {
        const nw: u32 = @intCast(std.math.clamp(n_workers, 1, 16));
        return .{
            .n_workers = nw,
            .bar_start = barrier.SpinBarrier.init(nw),
            .bar_done = barrier.SpinBarrier.init(nw),
        };
    }

    /// Spawn background worker threads (1..n_workers-1); caller acts as worker 0.
    pub fn start(self: *WorkerPool) void {
        if (self.n_workers <= 1) return;
        for (1..self.n_workers) |wid| {
            self.threads[wid] = std.Thread.spawn(.{}, workerLoop, .{ self, wid }) catch null;
        }
    }

    fn workerLoop(self: *WorkerPool, wid: usize) void {
        qwen4_pin_thread_cpu(@intCast(wid));
        var s_start: u32 = 0;
        var s_done: u32 = 0;
        while (true) {
            self.bar_start.wait(&s_start);
            if (self.stop_flag.load(.acquire)) break;
            if (self.active_fn) |f| {
                if (self.active_ctx) |c| f(c, wid);
            }
            self.bar_done.wait(&s_done);
        }
    }

    /// Dispatch `f(ctx, worker_id)` across all `n_workers` threads in parallel (~0.4 us overhead).
    pub fn dispatch(self: *WorkerPool, ctx: *anyopaque, f: TaskFn, s_start: *u32, s_done: *u32) void {
        if (self.n_workers <= 1) {
            f(ctx, 0);
            return;
        }
        self.active_ctx = ctx;
        self.active_fn = f;
        self.bar_start.wait(s_start);
        f(ctx, 0);
        self.bar_done.wait(s_done);
    }

    pub fn deinit(self: *WorkerPool, s_start: *u32) void {
        if (self.n_workers <= 1) return;
        self.stop_flag.store(true, .release);
        self.bar_start.wait(s_start);
        for (1..self.n_workers) |wid| {
            if (self.threads[wid]) |th| th.join();
            self.threads[wid] = null;
        }
    }
};

test "WorkerPool: persistent 4-core zero-spawn parallel dispatch" {
    var pool = WorkerPool.init(4);
    pool.start();
    var s0: u32 = 0;
    var s1: u32 = 0;
    defer pool.deinit(&s0);

    var slots = [_]u32{ 0, 0, 0, 0 };
    const Ctx = struct {
        slots: *[4]u32,
        fn run(raw: *anyopaque, wid: usize) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.slots[wid] += @intCast(wid + 1);
        }
    };
    var ctx = Ctx{ .slots = &slots };
    for (0..10) |_| pool.dispatch(&ctx, Ctx.run, &s0, &s1);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30, 40 }, &slots);
}
