//! Test helpers that talk to the test runner (tools/test_runner): skip reasons, the GPU
//! tier, ZINC_REQUIRE_GPU. Outside that runner the hooks are absent and these just skip.
const std = @import("std");

const Note = fn (kind: u8, ptr: [*]const u8, len: usize) callconv(.c) void;
const Allowed = fn () callconv(.c) bool;

fn note(kind: u8, s: []const u8) void {
    const f = @extern(?*const Note, .{ .name = "zinc_test_note", .linkage = .weak }) orelse return;
    f(kind, s.ptr, s.len);
}

/// Skips the running test; the runner's summary prints the reason.
pub fn skip(comptime fmt: []const u8, args: anytype) error{SkipZigTest} {
    var buf: [256]u8 = undefined;
    note(0, std.fmt.bufPrint(&buf, fmt, args) catch buf[0..]);
    return error.SkipZigTest;
}

pub fn requireGpu() bool {
    const v = std.c.getenv("ZINC_REQUIRE_GPU") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// A GPU test cannot run (no device, VRAM short): skip, or fail under ZINC_REQUIRE_GPU=1.
pub fn noGpu(comptime fmt: []const u8, args: anytype) error{ SkipZigTest, GpuRequired } {
    if (requireGpu()) {
        std.debug.print("ZINC_REQUIRE_GPU=1: " ++ fmt ++ "\n", args);
        return error.GpuRequired;
    }
    return skip("gpu: " ++ fmt, args);
}

/// The hal asks before initialising CUDA in a test: false in the unit tier.
pub fn gpuAllowed() bool {
    const f = @extern(?*const Allowed, .{ .name = "zinc_test_gpu_allowed", .linkage = .weak }) orelse return true;
    return f();
}

/// The hal could not give a test the GPU (no device, VRAM short): under ZINC_REQUIRE_GPU=1
/// the runner fails that test, even one that carried on without it.
pub fn gpuRefused() void {
    note(2, "");
}

/// Free VRAM on the current device is at least `mib` MiB, else noGpu (other processes hold it).
pub fn needVram(mib: u64) !void {
    const m = @import("gpu/hal.zig").Backend.memInfo() orelse return noGpu("no memory info", .{});
    if (m.free < mib << 20) return noGpu("VRAM short: {d} MiB free, the test needs {d}", .{ m.free >> 20, mib });
}

/// The budget every GPU test may use (ZINC_TEST_VRAM_MIB, default 1024): with less free the
/// hal's init fails, so the test skips with the reason instead of failing mid-way.
pub fn vramOk() bool {
    const v = std.c.getenv("ZINC_TEST_VRAM_MIB");
    const mib = if (v) |x| std.fmt.parseInt(u64, std.mem.span(x), 10) catch 1024 else 1024;
    needVram(mib) catch return false;
    return true;
}
