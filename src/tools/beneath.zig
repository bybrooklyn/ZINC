//! Files under a directory, never outside it (openat2 RESOLVE_BENEATH). std's
//! `resolve_beneath` is ignored on Linux, so a symlink could lead anywhere.
const std = @import("std");
const linux = std.os.linux;
const File = std.Io.File;

const How = extern struct { flags: u64, mode: u64, resolve: u64 };
const no_magiclinks = 0x02;
const beneath = 0x08;

fn open2(dir: linux.fd_t, rel: []const u8, flags: linux.O, mode: u64) !linux.fd_t {
    var buf: [std.fs.max_path_bytes:0]u8 = undefined;
    if (rel.len >= buf.len) return error.NameTooLong;
    @memcpy(buf[0..rel.len], rel);
    buf[rel.len] = 0;
    var f = flags;
    f.CLOEXEC = true;
    const how: How = .{ .flags = @as(u32, @bitCast(f)), .mode = mode, .resolve = beneath | no_magiclinks };
    const r = linux.syscall4(.openat2, @as(usize, @bitCast(@as(isize, dir))), @intFromPtr(&buf), @intFromPtr(&how), @sizeOf(How));
    return switch (linux.errno(r)) {
        .SUCCESS => @intCast(r),
        .NOENT => error.FileNotFound,
        .XDEV, .LOOP, .ACCES, .PERM => error.AccessDenied,
        .ISDIR => error.IsDir,
        .NOTDIR => error.NotDir,
        .NXIO => error.NotAFile,
        else => error.Unexpected,
    };
}

/// A regular file only: a FIFO would hang the reader.
fn regular(io: std.Io, fd: linux.fd_t) !File {
    const f: File = .{ .handle = fd, .flags = .{ .nonblocking = false } };
    errdefer f.close(io);
    if ((try f.stat(io)).kind != .file) return error.NotAFile;
    return f;
}

pub fn openRead(io: std.Io, dir: std.Io.Dir, rel: []const u8) !File {
    return regular(io, try open2(dir.handle, rel, .{ .ACCMODE = .RDONLY, .NONBLOCK = true }, 0));
}

/// Create (or truncate) `rel`, making its parent directories, all beneath `dir`.
pub fn create(io: std.Io, dir: std.Io.Dir, rel: []const u8) !File {
    var i: usize = 0;
    while (std.mem.indexOfScalarPos(u8, rel, i, '/')) |s| : (i = s + 1) {
        if (s == i) continue;
        const parent = if (i == 0) dir.handle else try open2(dir.handle, rel[0 .. i - 1], .{ .DIRECTORY = true, .PATH = true }, 0);
        defer if (i != 0) {
            _ = linux.close(parent);
        };
        var nb: [256:0]u8 = undefined;
        if (s - i >= nb.len) return error.NameTooLong;
        @memcpy(nb[0 .. s - i], rel[i..s]);
        nb[s - i] = 0;
        switch (linux.errno(linux.mkdirat(parent, &nb, 0o755))) {
            .SUCCESS, .EXIST => {},
            else => return error.AccessDenied,
        }
    }
    return regular(io, try open2(dir.handle, rel, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .NONBLOCK = true }, 0o644));
}

test "symlinks out of the directory and FIFOs are refused" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "w/in");
    var w = try tmp.dir.openDir(io, "w", .{});
    defer w.close(io);
    try tmp.dir.writeFile(io, .{ .sub_path = "secret", .data = "s" });
    try w.symLink(io, "../secret", "out", .{});
    try w.symLink(io, "..", "up", .{});
    try w.symLink(io, "in", "alias", .{});
    try std.testing.expectError(error.AccessDenied, openRead(io, w, "out"));
    try std.testing.expectError(error.AccessDenied, create(io, w, "out"));
    try std.testing.expectError(error.AccessDenied, create(io, w, "up/x/y"));
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "x", .{}));
    const f = try create(io, w, "alias/a/b.txt"); // a link that stays inside is fine
    f.close(io);
    try w.access(io, "in/a/b.txt", .{});
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(linux.mknodat(w.handle, "fifo", linux.S.IFIFO | 0o644, 0)));
    try std.testing.expectError(error.NotAFile, openRead(io, w, "fifo"));
}
