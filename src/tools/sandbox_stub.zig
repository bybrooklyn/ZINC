//! Stand-in for src/tools/sandbox.zig (written in parallel), same signature: run_code
//! reports that the sandbox is not built yet. builtins.zig switches with one import.
const std = @import("std");

pub const Limits = struct { cpu_s: u32 = 30, mem_mb: u32 = 1024, wall_s: u32 = 60 };
pub const Options = struct { workspace: []const u8, language: []const u8, code: []const u8, limits: Limits = .{} };
pub const Result = struct { stdout: []const u8, stderr: []const u8, exit_code: i32, files: []const []const u8 = &.{}, ms: u64 = 0 };

pub fn run(alloc: std.mem.Allocator, io: std.Io, o: Options) !Result {
    _ = alloc;
    _ = io;
    _ = o;
    return error.SandboxUnavailable;
}
