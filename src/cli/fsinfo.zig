//! Filesystem facts for doctor and setup: type, free space, the btrfs no-compress flag.
const std = @import("std");
const linux = std.os.linux;
const os = @import("../sys/os.zig");

pub const btrfs_magic: u64 = 0x9123683E;
const fs_ioc_getflags: u32 = 0x80086601;
const fs_ioc_setflags: u32 = 0x40086602;
const fs_nocomp_fl: c_int = 0x400; // chattr +m
const fs_compr_fl: c_int = 0x4; // chattr +c

/// The whole file; works for procfs files, which stat as empty.
pub fn readAll(io: std.Io, a: std.mem.Allocator, path: []const u8, limit: usize) ?[]u8 {
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    defer f.close(io);
    var list: std.ArrayList(u8) = .empty;
    while (list.items.len < limit) {
        list.ensureUnusedCapacity(a, 64 << 10) catch return null;
        const n = f.readPositional(io, &.{list.unusedCapacitySlice()}, list.items.len) catch return null;
        if (n == 0) break;
        list.items.len += n;
    }
    return list.items;
}

pub const Stat = struct { magic: u64, free: u64 };

fn z(buf: []u8, path: []const u8) ?[*:0]const u8 {
    if (path.len >= buf.len) return null;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    return buf[0..path.len :0];
}

/// statfs: f_type is word 0, f_bsize word 1, f_bavail word 4 (64-bit Linux).
pub fn stat(path: []const u8) ?Stat {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const p = z(&buf, path) orelse return null;
    if (!os.linux) return if (std.c.access(p, 0) != 0) null else .{ .magic = 0, .free = os.freeBytes(p) };
    var st: [16]u64 = @splat(0);
    if (linux.errno(linux.syscall2(.statfs, @intFromPtr(p), @intFromPtr(&st))) != .SUCCESS) return null;
    return .{ .magic = st[0], .free = st[4] * st[1] };
}

/// The nearest existing ancestor of `path` (statfs needs a real path).
pub fn existing(path: []const u8) []const u8 {
    var p = path;
    while (p.len > 1) {
        if (stat(p) != null) return p;
        p = std.fs.path.dirname(p) orelse return "/";
    }
    return "/";
}

pub const Flags = struct { nocomp: bool, compr: bool };

fn openDir(path: []const u8) ?i32 {
    if (!os.linux) return null;
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const p = z(&buf, path) orelse return null;
    const fd = linux.open(p, .{ .ACCMODE = .RDONLY, .DIRECTORY = true }, 0);
    if (linux.errno(fd) != .SUCCESS) return null;
    return @intCast(fd);
}

pub fn flags(path: []const u8) ?Flags {
    const fd = openDir(path) orelse return null;
    defer _ = linux.close(fd);
    var f: c_long = 0;
    if (linux.errno(linux.ioctl(fd, fs_ioc_getflags, @intFromPtr(&f))) != .SUCCESS) return null;
    const v: c_int = @truncate(f);
    return .{ .nocomp = v & fs_nocomp_fl != 0, .compr = v & fs_compr_fl != 0 };
}

/// `chattr +m` on a directory: files created in it afterwards are not compressed.
pub fn setNoCompress(path: []const u8) bool {
    const fd = openDir(path) orelse return false;
    defer _ = linux.close(fd);
    var f: c_long = 0;
    if (linux.errno(linux.ioctl(fd, fs_ioc_getflags, @intFromPtr(&f))) != .SUCCESS) return false;
    var v: c_int = @truncate(f);
    v = (v | fs_nocomp_fl) & ~fs_compr_fl;
    f = v;
    return linux.errno(linux.ioctl(fd, fs_ioc_setflags, @intFromPtr(&f))) == .SUCCESS;
}

test "chattr +m on btrfs" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = buf[0..try tmp.dir.realPath(io, &buf)];
    if ((stat(path) orelse return error.SkipZigTest).magic != btrfs_magic) return error.SkipZigTest;
    try std.testing.expect(setNoCompress(path));
    try std.testing.expect(flags(path).?.nocomp);
}

test "statfs and flags on the temp dir" {
    const st = stat("/tmp") orelse return error.SkipZigTest;
    try std.testing.expect(st.free > 0);
    if (os.linux) try std.testing.expect(st.magic != 0);
    try std.testing.expectEqualStrings("/tmp", existing("/tmp/zinc-no-such-dir/x"));
}
