//! ZInC's test runner: zig's default (server and terminal modes) plus tiers (tiers.zig) and
//! a line per test in ZINC_TEST_REPORT (status, ms, GPU used, name, skip reason) that
//! report.zig prints after the run. docs/TESTING.md.
const std = @import("std");
const builtin = @import("builtin");
const tiers = @import("tiers.zig");
const testing = std.testing;
const Io = std.Io;

pub const std_options: std.Options = .{ .logFn = log };

var log_err_count: usize = 0;
var stdin_buffer: [4096]u8 = undefined;
var stdout_buffer: [4096]u8 = undefined;
const rio: Io = Io.Threaded.global_single_threaded.io();
const gpa = std.heap.page_allocator;

const Status = enum { pass, fail, skip };

var tier: tiers.Tier = .all;
var require_gpu = false;
var report: c_int = -1; // O_APPEND: a crashed runner's successor adds to it
var last_leaks: usize = 0;

// set by the tests through testkit.zig (weak imports there)
var cur_reason: [256]u8 = undefined;
var cur_reason_len: usize = 0;
var cur_gpu = false;
var cur_refused = false;

/// kind 0: the reason for the coming skip; 1: the test used the GPU; 2: it was refused.
export fn zinc_test_note(kind: u8, ptr: [*]const u8, len: usize) void {
    if (kind == 2) cur_refused = true;
    if (kind != 0) {
        cur_gpu = true;
        return;
    }
    cur_reason_len = @min(len, cur_reason.len);
    @memcpy(cur_reason[0..cur_reason_len], ptr[0..cur_reason_len]);
}

/// False: the GPU is hidden from this test (the unit tier never touches it).
export fn zinc_test_gpu_allowed() bool {
    cur_gpu = true;
    return tier != .unit;
}

fn env(name: [*:0]const u8) []const u8 {
    return std.mem.span(std.c.getenv(name) orelse return "");
}

pub fn main(init: std.process.Init.Minimal) void {
    tier = std.meta.stringToEnum(tiers.Tier, env("ZINC_TEST_TIER")) orelse .all;
    require_gpu = std.mem.eql(u8, env("ZINC_REQUIRE_GPU"), "1");
    if (std.c.getenv("ZINC_TEST_REPORT")) |p|
        report = std.c.open(p, .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true }, @as(std.c.mode_t, 0o644));
    var listen = false;
    var args = init.args.iterate();
    _ = args.skip();
    while (args.next()) |a| {
        if (std.mem.eql(u8, a, "--listen=-")) listen = true else if (std.mem.startsWith(u8, a, "--seed="))
            testing.random_seed = std.fmt.parseUnsigned(u32, a["--seed=".len..], 0) catch @panic("bad --seed");
    }
    if (listen) mainServer(init) catch |e| std.debug.panic("test runner: {t}", .{e}) else mainTerminal(init);
}

fn selected() []u32 {
    var out: std.ArrayList(u32) = .empty;
    for (builtin.test_functions, 0..) |t, i|
        if (tier == .all or tiers.of(t.name) == tier) out.append(gpa, @intCast(i)) catch @panic("oom");
    return out.items;
}

fn runOne(init: std.process.Init.Minimal, idx: u32) Status {
    testing.environ = init.environ;
    testing.allocator_instance = .init(std.heap.page_allocator, .{ .canary = 0xc3a701ba, .check_write_after_free = true });
    testing.io_instance = .init(testing.allocator, .{ .argv0 = .init(init.args), .environ = init.environ });
    testing.log_level = .warn;
    log_err_count = 0;
    cur_reason_len = 0;
    cur_gpu = false;
    cur_refused = false;
    const t = builtin.test_functions[idx];
    const t0 = now();
    var status: Status = .pass;
    var reason: []const u8 = "";
    if (t.func()) |_| {} else |e| switch (e) {
        error.SkipZigTest => {
            status = .skip;
            reason = cur_reason[0..cur_reason_len];
            if (reason.len == 0 and tier == .unit and cur_gpu) reason = "gpu: hidden in the unit tier";
            if (reason.len == 0 and cur_refused) reason = "gpu: no device, or VRAM short";
        },
        error.GpuOom => if (require_gpu) {
            status = .fail;
        } else {
            status = .skip;
            reason = "gpu: VRAM short mid-test (error.GpuOom)";
        },
        else => {
            if (@errorReturnTrace()) |tr| std.debug.dumpErrorReturnTrace(tr);
            status = .fail;
        },
    }
    // a green ZINC_REQUIRE_GPU=1 run means the GPU parts ran: a refused init fails the test
    if (require_gpu and tier != .unit and (cur_refused or (status == .skip and std.mem.startsWith(u8, reason, "gpu")))) {
        std.debug.print("ZINC_REQUIRE_GPU=1: '{s}' did not get the GPU ({s})\n", .{ t.name, if (reason.len > 0) reason else "init refused" });
        status = .fail;
    }
    const ms = (now() - t0) / std.time.ns_per_ms;
    testing.io_instance.deinit();
    last_leaks = testing.allocator_instance.deinit();
    if (last_leaks != 0 or log_err_count != 0) status = .fail;
    if (report >= 0) {
        var b: [1024]u8 = undefined;
        const line = std.fmt.bufPrint(&b, "{t}\t{d}\t{d}\t{s}\t{s}\n", .{ status, ms, @intFromBool(cur_gpu), t.name, reason }) catch "";
        _ = std.c.write(report, line.ptr, line.len);
    }
    return status;
}

fn now() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn mainServer(init: std.process.Init.Minimal) !void {
    var in: Io.File.Reader = .initStreaming(.stdin(), rio, &stdin_buffer);
    var out: Io.File.Writer = .initStreaming(.stdout(), rio, &stdout_buffer);
    var server: std.zig.Server = .{ .in = &in.interface, .out = &out.interface };
    try server.serveStringMessage(.zig_version, builtin.zig_version_string);
    const sel = selected();
    while (true) {
        const hdr = try server.receiveMessage();
        switch (hdr.tag) {
            .exit => return std.process.exit(0),
            .query_test_metadata => {
                if (report >= 0) _ = std.c.ftruncate(report, 0);
                var bytes: std.ArrayList(u8) = .empty;
                try bytes.append(gpa, 0);
                const names = try gpa.alloc(u32, sel.len);
                const panics = try gpa.alloc(u32, sel.len);
                for (sel, names, panics) |i, *n, *p| {
                    n.* = @intCast(bytes.items.len);
                    try bytes.appendSlice(gpa, builtin.test_functions[i].name);
                    try bytes.append(gpa, 0);
                    p.* = 0;
                }
                try server.serveTestMetadata(.{ .names = names, .expected_panic_msgs = panics, .string_bytes = bytes.items });
            },
            .run_test => {
                const i = try server.receiveBody_u32();
                try server.serveStringMessage(.test_started, &.{});
                const st = runOne(init, sel[i]);
                const Flags = std.zig.Server.Message.TestResults.Flags;
                try server.serveTestResults(.{ .index = i, .flags = .{
                    .status = switch (st) {
                        .pass => .pass,
                        .fail => .fail,
                        .skip => .skip,
                    },
                    .fuzz = false,
                    .log_err_count = std.math.lossyCast(@FieldType(Flags, "log_err_count"), log_err_count),
                    .leak_count = std.math.lossyCast(@FieldType(Flags, "leak_count"), last_leaks),
                } });
            },
            else => std.debug.panic("test runner: unsupported message {d}", .{@backingInt(hdr.tag)}),
        }
    }
}

fn mainTerminal(init: std.process.Init.Minimal) void {
    var fails: usize = 0;
    for (selected()) |i| if (runOne(init, i) == .fail) {
        fails += 1;
        std.debug.print("FAIL {s}\n", .{builtin.test_functions[i].name});
    };
    if (fails != 0) std.process.exit(1);
}

pub fn log(comptime level: std.log.Level, comptime scope: @EnumLiteral(), comptime format: []const u8, args: anytype) void {
    if (@backingInt(level) <= @backingInt(std.log.Level.err)) log_err_count +|= 1;
    if (@backingInt(level) <= @backingInt(testing.log_level))
        std.debug.print("[" ++ @tagName(scope) ++ "] (" ++ @tagName(level) ++ "): " ++ format ++ "\n", args);
}

/// Not a fuzzing build: run the corpus and the empty input, as zig's runner does.
pub fn fuzz(
    context: anytype,
    comptime testOne: fn (context: @TypeOf(context), *testing.Smith) anyerror!void,
    options: testing.FuzzInputOptions,
) anyerror!void {
    if (builtin.fuzz) @compileError("fuzzing needs zig's own test runner");
    for (options.corpus) |input| {
        var s: testing.Smith = .{ .in = input };
        try testOne(context, &s);
    }
    var s: testing.Smith = .{ .in = "" };
    try testOne(context, &s);
}
