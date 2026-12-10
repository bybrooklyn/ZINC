//! Warm shells against the real bwrap (skipped when it cannot run here).
const std = @import("std");
const warm = @import("warm.zig");
const sb = @import("sandbox.zig");
const builtin = @import("builtin");
const t = std.testing;

const Ws = struct {
    tmp: t.TmpDir,
    path: []const u8,
    buf: [std.fs.max_path_bytes]u8 = undefined,

    fn init(w: *Ws) !void {
        if (builtin.os.tag != .linux or sb.check(t.allocator, t.io) != null) return error.SkipZigTest;
        w.tmp = t.tmpDir(.{});
        w.path = w.buf[0..try w.tmp.dir.realPath(t.io, &w.buf)];
    }
};

inline fn has(hay: []const u8, needle: []const u8) bool {
    return std.mem.indexOf(u8, hay, needle) != null;
}

test "warm: state persists, cwd follows, python persists too" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();

    var r1 = try pool.run(t.allocator, "c1", w.path, .bash, "cd /usr && export ZINC_X=40 && x=$((ZINC_X+2)) && pwd && echo $x", .{});
    defer r1.deinit(t.allocator);
    try t.expectEqualStrings("/usr\n42\n", r1.stdout);
    try t.expectEqual(@as(i32, 0), r1.exit_code);

    var r2 = try pool.run(t.allocator, "c1", w.path, .bash, "pwd && echo ${x}0$ZINC_X", .{});
    defer r2.deinit(t.allocator);
    try t.expectEqualStrings("/usr\n42040\n", r2.stdout);

    var p1 = try pool.run(t.allocator, "c1", w.path, .python, "n=40\nprint(n)", .{});
    defer p1.deinit(t.allocator);
    try t.expectEqualStrings("40\n", p1.stdout);
    var p2 = try pool.run(t.allocator, "c1", w.path, .python, "print(n+2)", .{});
    defer p2.deinit(t.allocator);
    try t.expectEqualStrings("42\n", p2.stdout);
}

test "warm: exit codes, stderr, files, background jobs do not eat the next call" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();

    var r = try pool.run(t.allocator, "c1", w.path, .bash, "echo out; echo er >&2; exit 3", .{});
    defer r.deinit(t.allocator);
    try t.expectEqualStrings("out\n", r.stdout);
    try t.expectEqualStrings("er\n", r.stderr);
    try t.expectEqual(@as(i32, 3), r.exit_code);

    var f = try pool.run(t.allocator, "c1", w.path, .bash, "echo made > f.txt; (sleep 0.2; echo late >> f.txt) &", .{});
    defer f.deinit(t.allocator);
    try t.expectEqual(@as(i32, 0), f.exit_code);
    try t.expect(f.files.len == 1 and std.mem.eql(u8, f.files[0].name, "f.txt"));

    var n = try pool.run(t.allocator, "c1", w.path, .bash, "echo next", .{});
    defer n.deinit(t.allocator);
    try t.expectEqualStrings("next\n", n.stdout);
}

test "warm: a hung command is killed, the next call works on a fresh shell" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();

    var h = try pool.run(t.allocator, "c1", w.path, .bash, "while :; do :; done", .{ .wall_ms = 1500 });
    defer h.deinit(t.allocator);
    try t.expect(h.timed_out);

    var n = try pool.run(t.allocator, "c1", w.path, .bash, "echo back", .{});
    defer n.deinit(t.allocator);
    try t.expectEqualStrings("back\n", n.stdout);
    try t.expectEqual(@as(i32, 0), n.exit_code);
}

test "warm: limits hold (no network, no host files, quota)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();

    var r = try pool.run(t.allocator, "c1", w.path, .python, "import os, socket\nprint(os.path.exists('/etc/passwd'))\ntry:\n socket.create_connection(('1.1.1.1', 53), timeout=2); print('net')\nexcept OSError:\n print('refused')", .{});
    defer r.deinit(t.allocator);
    try t.expect(has(r.stdout, "False\nrefused\n"));

    const L: warm.Limits = .{ .quota_bytes = 1 << 20 };
    var q = try pool.run(t.allocator, "c1", w.path, .bash, "head -c 2097152 /dev/zero > big; echo wrote", L);
    defer q.deinit(t.allocator);
    try t.expect((try w.tmp.dir.statFile(t.io, "big", .{})).size <= 1 << 20);
}

test "warm: the spare is used and refilled; idle shells are reaped" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();

    pool.prepare("c1", w.path, .{});
    // prepare is async now (the spawner thread): give it a moment, bounded
    for (0..600) |_| {
        const s0 = pool.stats();
        if (s0.live == 1 and s0.spare) break;
        std.Io.sleep(t.io, .fromMilliseconds(10), .awake) catch {};
    }
    var st = pool.stats();
    std.debug.print("warm after prepare: live {d} spare {} spawns {d}\n", .{ st.live, st.spare, st.spawns });
    try t.expectEqual(@as(usize, 1), st.live);
    try t.expect(st.spare);

    var r = try pool.run(t.allocator, "c1", w.path, .bash, "true", .{});
    defer r.deinit(t.allocator);
    st = pool.stats();
    try t.expect(st.spare); // refilled after the turn's first use was prepared

    // a second conversation takes the spare (same workspace bound), then it refills
    pool.prepare("c2", w.path, .{});
    for (0..600) |_| {
        const s0 = pool.stats();
        if (s0.live == 2 and s0.spare) break;
        std.Io.sleep(t.io, .fromMilliseconds(10), .awake) catch {};
    }
    st = pool.stats();
    std.debug.print("warm after prepare c2: live {d} spare {} spawns {d}\n", .{ st.live, st.spare, st.spawns });
    try t.expectEqual(@as(usize, 2), st.live);
    try t.expect(st.spare); // refilled for the next conversation
    try t.expect(st.spawns >= 3);

    pool.reapIdleAt(@as(i64, @intCast(@divTrunc(std.Io.Clock.awake.now(t.io).nanoseconds, std.time.ns_per_ms))) + warm.idle_ms + 1);
    st = pool.stats();
    try t.expectEqual(@as(usize, 0), st.live);
    try t.expect(!st.spare);
}

test "warm: a warm `true` is fast (measured, printed); cold pays the spawn" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();

    var c1 = try pool.run(t.allocator, "c1", w.path, .bash, "true", .{});
    defer c1.deinit(t.allocator);
    const cold_ms = c1.ms;

    var times: [5]u64 = undefined;
    for (&times) |*tm| {
        var r = try pool.run(t.allocator, "c1", w.path, .bash, "true", .{});
        defer r.deinit(t.allocator);
        tm.* = r.ms;
    }
    const less = struct {
        fn f(_: void, x: u64, y: u64) bool {
            return x < y;
        }
    };
    std.sort.block(u64, &times, {}, less.f);
    std.debug.print("warm true: cold {d} ms, warm runs {any} ms\n", .{ cold_ms, times });
    // loose: a loaded box, but a warm pipe round-trip is not a spawn
    try t.expect(times[2] < 1000);
}

test "round timings: the loop measures decode, execute, prefill, next-token" {
    const loop = @import("loop.zig");
    const tool = @import("tool.zig");
    const fixture = @import("../tok/grammar_fixture.zig");
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tok = try fixture.tokenizer(t.allocator);
    defer tok.deinit();
    var reg: tool.Registry = .{ .gpa = t.allocator };
    defer reg.deinit();
    const Sleep = struct {
        fn call(_: *const tool.Tool, c: *tool.Ctx, _: std.json.ObjectMap) anyerror!tool.Result {
            return .{ .text = try c.arena.dupe(u8, "slept"), .summary = "slept" };
        }
    };
    try reg.add(.{ .name = "read_file", .description = "r", .schema = "{}", .call = Sleep.call });
    const lt = @import("loop_test.zig");
    _ = lt;
    const Script = struct {
        tok: *const @import("../tok/bpe.zig").Tokenizer,
        step_n: usize = 0,
        fn step(ctx: *anyopaque, al: std.mem.Allocator, prompt: []const u32, _: loop.Choice, sink: loop.Sink) anyerror!loop.StepOut {
            _ = prompt;
            const s: *@This() = @ptrCast(@alignCast(ctx));
            s.step_n += 1;
            if (s.step_n == 1) {
                const raw = "<tool_call>\n<function=read_file>\n</function>\n</tool_call>";
                _ = sink;
                return .{ .ids = try s.tok.encode(al, raw), .calls = &.{raw} };
            }
            return .{ .ids = try s.tok.encode(al, "done"), .calls = &.{} };
        }
    };
    var script: Script = .{ .tok = &tok };
    const tenv: tool.Env = .{};
    const Ev = struct {
        fn f(_: *anyopaque, _: loop.Event) anyerror!void {}
    };
    var o = try loop.run(t.allocator, .{ .tok = &tok, .gen = .{ .ctx = &script, .step = Script.step }, .reg = &reg, .tenv = &tenv }, .{ .prompt = try tok.encode(a, "hi"), .thinking = false }, .{ .ctx = undefined, .f = Ev.f });
    defer o.deinit();
    std.debug.print("round: decode {d:.2} execute {d:.2} prefill {d:.2} next {d:.2} ms\n", .{ o.round.decode_ms, o.round.execute_ms, o.round.prefill_ms, o.round.next_token_ms });
    try t.expect(o.round.decode_ms >= 0 and o.round.prefill_ms >= 0 and o.round.next_token_ms >= 0);
    try t.expect(o.round.execute_ns > 0);
    // next-token is the step's ttft_ns, not loop wall time (audit #4)
    try t.expect(o.round.next_token_ns == (o.gens[1].ttft_ns orelse 0));
}

test "warm: a shell spawned from a thread that then exits survives (audit #1)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    const Ctx = struct {
        pool: *warm.Pool,
        work: []const u8,
        fn spawnThenExit(c: *@This()) void {
            var r = c.pool.run(t.allocator, "c1", c.work, .bash, "export SURVIVED=1; echo spawned", .{}) catch return;
            defer r.deinit(t.allocator);
        }
    };
    var c: Ctx = .{ .pool = &pool, .work = w.path };
    const th = try std.Thread.spawn(.{}, Ctx.spawnThenExit, .{&c});
    th.join(); // the spawning thread is gone now
    std.Io.sleep(t.io, .fromMilliseconds(200), .awake) catch {};
    var r = try pool.run(t.allocator, "c1", w.path, .bash, "echo val=$SURVIVED", .{});
    defer r.deinit(t.allocator);
    try t.expectEqualStrings("val=1\n", r.stdout);
    try t.expectEqual(@as(i32, 0), r.exit_code);
}

test "warm: a dead shell is retried once, never a bare 127 (audit #1)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    var r1 = try pool.run(t.allocator, "c1", w.path, .bash, "echo first", .{});
    defer r1.deinit(t.allocator);
    // kill the bwrap out from under the pool (simulates PDEATHSIG death)
    pool.mutex.lockUncancelable(t.io);
    const shell = pool.shells.items[0];
    const pid = shell.child.id.?;
    pool.mutex.unlock(t.io);
    _ = std.c.kill(pid, std.posix.SIG.KILL);
    std.Io.sleep(t.io, .fromMilliseconds(100), .awake) catch {};
    var r2 = try pool.run(t.allocator, "c1", w.path, .bash, "echo second", .{});
    defer r2.deinit(t.allocator);
    try t.expectEqualStrings("second\n", r2.stdout);
    try t.expectEqual(@as(i32, 0), r2.exit_code);
}

test "warm: background jobs are killed after the command (audit #3)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    var r = try pool.run(t.allocator, "c1", w.path, .bash, "(sleep 0.6; echo LATE >> late.txt) & echo started", .{});
    defer r.deinit(t.allocator);
    try t.expect(has(r.stdout, "started"));
    // give the background job every chance to (wrongly) write
    std.Io.sleep(t.io, .fromMilliseconds(900), .awake) catch {};
    const late_path = try std.fmt.allocPrint(t.allocator, "{s}/late.txt", .{w.path});
    defer t.allocator.free(late_path);
    const exists = blk: {
        _ = std.Io.Dir.cwd().statFile(t.io, late_path, .{}) catch break :blk false;
        break :blk true;
    };
    try t.expect(!exists);
    var n = try pool.run(t.allocator, "c1", w.path, .bash, "echo next", .{});
    defer n.deinit(t.allocator);
    try t.expectEqualStrings("next\n", n.stdout);
}

test "warm: python cannot read the end marker (audit #3)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    // if the marker leaked via __main__/locals, this would print a forged line
    // and (worse) truncate the real output. It must just print normally.
    var r = try pool.run(t.allocator, "c1", w.path, .python, "import sys\nprint([k for k in dir() if 'marker' in k.lower()])\nprint('real')", .{});
    defer r.deinit(t.allocator);
    try t.expect(has(r.stdout, "real\n"));
    try t.expect(!has(r.stdout, "marker"));
}

test "warm: per-shell scopes are individually stopped (audit #2/#3)" {
    var w: Ws = undefined;
    try w.init();
    defer w.tmp.cleanup();
    var pool = warm.Pool.init(t.allocator, t.io);
    defer pool.deinit();
    var r1 = try pool.run(t.allocator, "c1", w.path, .bash, "true", .{});
    defer r1.deinit(t.allocator);
    var r2 = try pool.run(t.allocator, "c2", w.path, .bash, "true", .{});
    defer r2.deinit(t.allocator);
    pool.mutex.lockUncancelable(t.io);
    const n_units = blk: {
        var n: usize = 0;
        for (pool.shells.items) |s| {
            if (s.unit != null) n += 1;
        }
        break :blk n;
    };
    const units0 = pool.shells.items[0].unit orelse "";
    const units1: []const u8 = if (pool.shells.items.len > 1) pool.shells.items[1].unit orelse "" else "";
    const units: [2][]const u8 = .{ units0, units1 };
    pool.mutex.unlock(t.io);
    if (sb.scoped(t.allocator, t.io)) {
        try t.expectEqual(@as(usize, 2), n_units);
        try t.expect(!std.mem.eql(u8, units[0], units[1]));
    }
    pool.stopScopes();
    // shells are gone with their scopes; the pool still serves (respawns)
    var r3 = try pool.run(t.allocator, "c1", w.path, .bash, "echo back", .{});
    defer r3.deinit(t.allocator);
    try t.expectEqualStrings("back\n", r3.stdout);
}
