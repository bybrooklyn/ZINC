const std = @import("std");

/// Cache-line-padded sense-reversing spin barrier (docs/11 §7). Zero syscalls in the hot loop.
pub const SpinBarrier = struct {
    n_threads: u32,
    count: std.atomic.Value(u32) align(64),
    sense: std.atomic.Value(u32) align(64),

    pub fn init(n_threads: u32) SpinBarrier {
        return .{
            .n_threads = n_threads,
            .count = std.atomic.Value(u32).init(n_threads),
            .sense = std.atomic.Value(u32).init(0),
        };
    }

    pub inline fn wait(self: *SpinBarrier, local_sense: *u32) void {
        const next = local_sense.* ^ 1;
        local_sense.* = next;
        if (self.count.fetchSub(1, .acq_rel) == 1) {
            self.count.store(self.n_threads, .monotonic);
            self.sense.store(next, .release);
        } else {
            while (self.sense.load(.acquire) != next) {
                std.atomic.spinLoopHint();
            }
        }
    }
};

extern "c" fn qwen4_pin_thread_cpu(cpu_id: c_int) void;
extern "c" fn qwen4_now_sec() f64;

/// Benchmark 8-core barrier latency over 40,000 barriers (= 1,000 tokens x 40 layers).
pub fn runBench(w: *std.Io.Writer, n_threads: u32) !void {
    const nt: usize = @min(@max(n_threads, 1), 16);
    var bar = SpinBarrier.init(@intCast(nt));
    const iters: usize = 40_000;

    const Ctx = struct {
        bar: *SpinBarrier,
        cpu: c_int,
        iters: usize,
        fn entry(self: *@This()) void {
            qwen4_pin_thread_cpu(self.cpu);
            var ls: u32 = 0;
            for (0..500) |_| self.bar.wait(&ls);
            for (0..self.iters) |_| self.bar.wait(&ls);
        }
    };

    var ctxs: [16]Ctx = undefined;
    var threads: [16]std.Thread = undefined;
    for (1..nt) |t| {
        ctxs[t] = .{ .bar = &bar, .cpu = @intCast(t), .iters = iters };
        threads[t] = try std.Thread.spawn(.{}, Ctx.entry, .{&ctxs[t]});
    }

    qwen4_pin_thread_cpu(0);
    var ls: u32 = 0;
    for (0..500) |_| bar.wait(&ls);
    const t0 = qwen4_now_sec();
    for (0..iters) |_| bar.wait(&ls);
    const dt = qwen4_now_sec() - t0;

    for (1..nt) |t| threads[t].join();

    const us_per_bar = (dt * 1e6) / @as(f64, @floatFromInt(iters));
    const ms_per_tok = (us_per_bar * 40.0) / 1000.0;
    try w.print("spin_barrier ({d} physical cores, {d} barriers):\n", .{ nt, iters });
    try w.print("  {d:.3} us/barrier -> {d:.3} ms/token (40 layers)  [budget < 0.15 ms: {s}]\n", .{
        us_per_bar, ms_per_tok, if (ms_per_tok < 0.15) "PASS" else "WARN",
    });
    try w.flush();
}

test "M4: sense-reversing spin barrier deterministic 8-thread reduction" {
    const nt = 8;
    const dim = 256;
    const rounds = 200;
    var bar = SpinBarrier.init(nt);
    var bufs: [nt][dim]f32 align(64) = @splat(@splat(0));
    var merged: [dim]f32 = @splat(0);

    const Worker = struct {
        bar: *SpinBarrier,
        tid: usize,
        bufs: *[nt][dim]f32,
        merged: *[dim]f32,
        fn run(self: *@This()) void {
            var ls: u32 = 0;
            for (0..rounds) |r| {
                for (0..dim) |i| {
                    self.bufs[self.tid][i] = @as(f32, @floatFromInt(self.tid + 1)) * @as(f32, @floatFromInt(r + 1));
                }
                self.bar.wait(&ls);
                if (self.tid == 0) {
                    for (0..dim) |i| {
                        var s: f32 = 0;
                        for (0..nt) |t| s += self.bufs[t][i];
                        self.merged[i] = s;
                    }
                }
                self.bar.wait(&ls);
            }
        }
    };

    var ws: [nt]Worker = undefined;
    var ts: [nt]std.Thread = undefined;
    for (1..nt) |t| {
        ws[t] = .{ .bar = &bar, .tid = t, .bufs = &bufs, .merged = &merged };
        ts[t] = try std.Thread.spawn(.{}, Worker.run, .{&ws[t]});
    }
    ws[0] = .{ .bar = &bar, .tid = 0, .bufs = &bufs, .merged = &merged };
    ws[0].run();
    for (1..nt) |t| ts[t].join();

    // Sum(1..8) * 200 = 36 * 200 = 7200
    for (merged) |v| try std.testing.expectEqual(@as(f32, 7200.0), v);
}
