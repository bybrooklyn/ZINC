//! Writes a PLE table extract (ple_file.zig): 8 threads take 16 MB chunks of rows, the
//! written pages and the read checkpoint pages are dropped as they go, so RAM stays small.
//! On btrfs the file is marked not to compress (FS_NOCOMP_FL, `chattr +m`).
const std = @import("std");
const shutdown = @import("../sys/shutdown.zig");
const linux = std.os.linux;
const ple = @import("ple.zig");
const pf = @import("ple_file.zig");
const Mat = @import("mat.zig").Mat;
const rowq = @import("../quant/rowq.zig");

const chunk_bytes = 16 << 20;
const n_threads = 8;

// <linux/fs.h>
const FS_IOC_GETFLAGS: u32 = 0x80086601;
const FS_IOC_SETFLAGS: u32 = 0x40086602;
const FS_NOCOMP_FL: c_int = 0x400;

/// Ask the filesystem not to compress fd's data (a new, empty file or a directory, whose
/// new files inherit it). False where there is no such flag.
pub fn noCompress(fd: std.posix.fd_t) bool {
    var flags: c_int = 0;
    if (linux.errno(linux.ioctl(fd, FS_IOC_GETFLAGS, @intFromPtr(&flags))) != .SUCCESS) return false;
    flags |= FS_NOCOMP_FL;
    return linux.errno(linux.ioctl(fd, FS_IOC_SETFLAGS, @intFromPtr(&flags))) == .SUCCESS;
}

/// Free bytes for unprivileged users on the filesystem holding `dir`.
pub fn freeBytes(dir: [*:0]const u8) ?u64 {
    var buf: [15]u64 = undefined; // struct statfs (x86_64/aarch64): bsize at 1, bavail at 4
    if (linux.errno(linux.syscall2(.statfs, @intFromPtr(dir), @intFromPtr(&buf))) != .SUCCESS) return null;
    return buf[1] * buf[4];
}

/// Bytes of an extract of p's first `rows` rows.
pub fn fileBytes(p: *const ple.Ple, codec: ?rowq.Codec, rows: usize) u64 {
    return pf.header_size + rows * pf.rowBytes(p, codec);
}

const Job = struct {
    p: *const ple.Ple,
    codec: ?rowq.Codec,
    fd: std.posix.fd_t,
    rows: usize,
    per_chunk: usize,
    next: std.atomic.Value(usize) = .init(0),
    done: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(bool) = .init(false),

    fn run(j: *Job) void {
        const rb = pf.rowBytes(j.p, j.codec);
        const buf = std.heap.page_allocator.alloc(u8, j.per_chunk * rb) catch return j.fail();
        defer std.heap.page_allocator.free(buf);
        var x: [ple.max_row_bytes]f32 = undefined;
        while (!j.failed.load(.monotonic) and !shutdown.requested()) {
            const first = j.next.fetchAdd(1, .monotonic) * j.per_chunk;
            if (first >= j.rows) return;
            const n = @min(j.per_chunk, j.rows - first);
            const out = buf[0 .. n * rb];
            for (0..n) |i| {
                const src = ple.rowBytes(j.p, first + i);
                const dst = out[i * rb ..][0..rb];
                if (j.codec) |c| {
                    const xs = x[0..j.p.row_dim];
                    (Mat{ .enc = j.p.shards[0].enc, .rows = 1, .cols = j.p.row_dim, .data = src }).row(0, xs);
                    rowq.encodeRow(c, xs, dst);
                } else @memcpy(dst, src);
            }
            const off = pf.header_size + first * rb;
            writeAll(j.fd, out, off) catch return j.fail();
            // drop the written pages and the checkpoint pages just read
            _ = linux.syscall4(.sync_file_range, @bitCast(@as(isize, j.fd)), off, out.len, 7);
            _ = linux.fadvise(j.fd, @intCast(off), @intCast(out.len), linux.POSIX_FADV.DONTNEED);
            pageOut(j.p, first, n);
            _ = j.done.fetchAdd(n, .monotonic);
        }
    }

    fn fail(j: *Job) void {
        j.failed.store(true, .monotonic);
    }
};

fn writeAll(fd: std.posix.fd_t, bytes: []const u8, at: usize) !void {
    var off: usize = 0;
    while (off < bytes.len) {
        const r = linux.pwrite(fd, bytes[off..].ptr, bytes.len - off, @intCast(at + off));
        if (linux.errno(r) != .SUCCESS or r == 0) return error.WriteFailed;
        off += r;
    }
}

fn pageOut(p: *const ple.Ple, first: usize, n: usize) void {
    const page = std.heap.pageSize();
    var r = first;
    while (r < first + n) { // a shard at a time: shards need not be adjacent
        const s = r / p.rows_per_shard;
        const k = @min(first + n, (s + 1) * p.rows_per_shard) - r;
        const b = p.shards[s].rowsView(r % p.rows_per_shard, k).data;
        const lo = std.mem.alignForward(usize, @intFromPtr(b.ptr), page);
        const hi = std.mem.alignBackward(usize, @intFromPtr(b.ptr) + b.len, page);
        if (hi > lo) _ = linux.madvise(@ptrFromInt(lo), hi - lo, linux.MADV.PAGEOUT);
        r += k;
    }
}

/// Write the first `rows` rows of p (BF16 shards) to `fd` (an empty file), with the
/// header. `progress` is called now and then with the rows done.
pub fn write(p: *const ple.Ple, codec: ?rowq.Codec, fd: std.posix.fd_t, rows: usize, progress: ?*const fn (usize) void) !void {
    if (p.shards.len == 0 or p.tables.len != 0) return error.NoBf16Table;
    if (p.row_dim > ple.max_row_bytes) return error.RowTooWide;
    var hb: [pf.header_size]u8 = @splat(0);
    const h = pf.header(p, codec);
    @memcpy(hb[0..@sizeOf(pf.Header)], std.mem.asBytes(&h));
    try writeAll(fd, &hb, 0);
    var j: Job = .{ .p = p, .codec = codec, .fd = fd, .rows = rows, .per_chunk = @max(1, chunk_bytes / pf.rowBytes(p, codec)) };
    var ts: [n_threads]?std.Thread = @splat(null);
    for (&ts) |*t| t.* = std.Thread.spawn(.{}, Job.run, .{&j}) catch null;
    if (ts[0] == null) j.run();
    var last: usize = 0;
    while (progress != null and j.done.load(.monotonic) < rows and !j.failed.load(.monotonic) and !shutdown.requested()) {
        const d = j.done.load(.monotonic);
        if (d - last >= 4 << 20) {
            progress.?(d);
            last = d;
        }
        std.Thread.yield() catch {};
        _ = linux.nanosleep(&.{ .sec = 0, .nsec = 200 * std.time.ns_per_ms }, null);
    }
    for (ts) |t| if (t) |th| th.join();
    try shutdown.check(); // Ctrl+C: the caller drops the partial file
    if (j.failed.load(.monotonic)) return error.WriteFailed;
    if (linux.errno(linux.fdatasync(fd)) != .SUCCESS) return error.WriteFailed;
}
