//! Shared CLI plumbing: a named-flag usage error, and stdout/stderr writers that
//! stream (see `streaming`).
const std = @import("std");
const config = @import("../config.zig");

/// `zn <cmd>: unknown flag '<flag>'\n<usage>` (usage as-is, one line or more), exit code.
pub fn badFlag(out: *std.Io.Writer, cmd: []const u8, flag: []const u8, usage: []const u8) !u8 {
    if (flag.len > 0) try out.print("zn {s}: unknown flag '{s}'\n", .{ cmd, flag });
    try out.writeAll(usage);
    try out.flush();
    return @backingInt(config.ExitCode.usage);
}

/// The error for a `?Opts` parse that failed: name the first dash arg (the usual
/// `-n` [value] typo); with none, just the usage. Callers pass one or more lines.
pub fn badFlagFromArgs(out: *std.Io.Writer, cmd: []const u8, args: []const []const u8, usage: []const u8) !u8 {
    for (args) |a| if (std.mem.startsWith(u8, a, "-") and a.len > 1) return badFlag(out, cmd, a, usage);
    try out.writeAll(usage);
    try out.flush();
    return @backingInt(config.ExitCode.usage);
}

/// Like badFlagFromArgs, but names the first dash arg no known flag matches
/// (for `?Opts` parsers, where the failure may be a bad value of a known flag).
pub fn badFlagFromArgsKnown(out: *std.Io.Writer, cmd: []const u8, args: []const []const u8, usage: []const u8, known: []const []const u8) !u8 {
    outer: for (args) |a| {
        if (!std.mem.startsWith(u8, a, "-") or a.len <= 1) continue;
        for (known) |k| if (std.mem.eql(u8, a, k)) continue :outer;
        return badFlag(out, cmd, a, usage);
    }
    try out.writeAll(usage);
    try out.flush();
    return @backingInt(config.ExitCode.usage);
}

/// stdout/stderr as streaming writers. The default File.Writer is positional:
/// it pwrites at its own offset 0, so with `> log 2>&1` (one shared file
/// offset) stdout overwrites stderr's earlier lines. Streaming appends at the
/// shared offset instead, on POSIX and Windows alike.
pub fn streaming_stdout(io: std.Io, buf: []u8) std.Io.File.Writer {
    return std.Io.File.stdout().writerStreaming(io, buf);
}

pub fn streaming_stderr(io: std.Io, buf: []u8) std.Io.File.Writer {
    return std.Io.File.stderr().writerStreaming(io, buf);
}

test "streaming stdout and stderr sharing one file keep every line, in order" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // no dup2/shared offset here
    const testing = std.testing;
    const io = testing.io;
    const c = @import("../sys/pc.zig").c;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/{s}/merged.log", .{ testing.TmpDir.parent_dir_path, tmp.sub_path }, 0);
    defer testing.allocator.free(path);
    const fd = c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(c.mode_t, 0o644));
    try testing.expect(fd >= 0);
    defer _ = c.close(fd);
    const saved_out = c.dup(1);
    const saved_err = c.dup(2);
    defer {
        _ = c.dup2(saved_out, 1);
        _ = c.dup2(saved_err, 2);
        _ = c.close(saved_out);
        _ = c.close(saved_err);
    }
    try testing.expect(c.dup2(fd, 1) >= 0);
    try testing.expect(c.dup2(fd, 2) >= 0); // one open file description, like `> log 2>&1`
    var obuf: [64]u8 = undefined;
    var ebuf: [64]u8 = undefined;
    var ow = streaming_stdout(io, &obuf);
    var ew = streaming_stderr(io, &ebuf);
    try ew.interface.writeAll("stderr first\n");
    try ew.interface.flush();
    try ow.interface.writeAll("stdout second\n");
    try ow.interface.flush();
    try ew.interface.writeAll("stderr third\n");
    try ew.interface.flush();
    try testing.expect(c.dup2(saved_out, 1) >= 0);
    try testing.expect(c.dup2(saved_err, 2) >= 0);
    const got = try tmp.dir.readFileAlloc(io, "merged.log", testing.allocator, .limited(1 << 16));
    defer testing.allocator.free(got);
    try testing.expectEqualStrings("stderr first\nstdout second\nstderr third\n", got);
}
