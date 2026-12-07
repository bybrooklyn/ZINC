//! The model files mapped read-only, each with a file descriptor kept, so bytes read once
//! can give their pages back: unmapped here (MADV_DONTNEED; the file still holds them)
//! and dropped from the page cache (POSIX_FADV_DONTNEED). Mapped file pages are what the
//! kernel keeps longest; a 19 GB PLE table read at random would otherwise fill the page
//! cache and push a mapped experts file out.
const std = @import("std");

const Map = struct { lo: usize, hi: usize, off: usize, fd: c_int };
const max = 256;
var maps: [max]Map = undefined;
var n: usize = 0;
var lock: std.atomic.Value(u32) = .init(0);

fn acquire() void {
    while (lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
}
fn release() void {
    lock.store(0, .release);
}

/// m maps fd from byte `off` of the file; fd is duplicated (the caller may close its own).
pub fn add(m: []const u8, fd: c_int, off: usize) void {
    if (@import("builtin").os.tag != .linux) return;
    const d = std.c.dup(fd);
    if (d < 0) return;
    acquire();
    defer release();
    if (n == max) {
        _ = std.c.close(d);
        return;
    }
    maps[n] = .{ .lo = @intFromPtr(m.ptr), .hi = @intFromPtr(m.ptr) + m.len, .off = off, .fd = d };
    n += 1;
}

/// m is about to be unmapped.
pub fn remove(m: []const u8) void {
    acquire();
    defer release();
    for (maps[0..n], 0..) |x, i| if (x.lo == @intFromPtr(m.ptr)) {
        _ = std.c.close(x.fd);
        maps[i] = maps[n - 1];
        n -= 1;
        return;
    };
}

/// Give back the whole pages under b if b lies in a registered mapping (else nothing).
pub fn drop(b: []const u8) void {
    if (@import("builtin").os.tag != .linux or b.len == 0) return;
    const page = std.heap.pageSize();
    const lo = @intFromPtr(b.ptr) & ~(page - 1);
    const hi = std.mem.alignForward(usize, @intFromPtr(b.ptr) + b.len, page);
    acquire();
    defer release();
    for (maps[0..n]) |x| if (lo >= x.lo and hi <= std.mem.alignForward(usize, x.hi, page)) {
        std.posix.madvise(@ptrFromInt(lo), hi - lo, std.posix.MADV.DONTNEED) catch return;
        _ = posix_fadvise(x.fd, @intCast(x.off + lo - x.lo), @intCast(hi - lo), 4); // DONTNEED
        return;
    };
}

extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;
