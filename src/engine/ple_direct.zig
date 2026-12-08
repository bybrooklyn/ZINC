//! PLE rows read from the extract with direct I/O (sys/dio.zig) instead of through its
//! mapping, so the table's pages never sit in the page cache: RAM holds the row cache and
//! the BF16 hot rows only. The read-ahead and warmer threads block in pread (queue depth =
//! threads). A row straddles two pages with odds (row_bytes-1)/4096 (3% for q8g32's 136
//! bytes): it reads both, cheaper than a new padded file format. ZINC_PLE_IO=mmap: off.
const std = @import("std");
const dio = @import("../sys/dio.zig");
const pf = @import("ple_file.zig");

pub const Direct = struct {
    f: dio.File,
    body: u64, // file offset of row 0
    row_bytes: usize,
    rows: u64,
    keep: dio.KeepAlive,
    reads: std.atomic.Value(u64) = .init(0),
    fails: std.atomic.Value(u64) = .init(0),

    /// Direct reads of the extract at `path` (ple_file.use checked it).
    pub fn open(path: [*:0]const u8) !*Direct {
        const f = try dio.File.open(path);
        errdefer f.close();
        var hb: [pf.header_size]u8 align(dio.page) = undefined;
        if (try f.readPages(0, &hb) != hb.len) return error.Mismatch;
        const h = pf.read(&hb) orelse return error.Mismatch;
        if (f.size < h.fileBytes() or h.row_bytes > dio.page or h.pending != 0) return error.Mismatch;
        const d = try std.heap.page_allocator.create(Direct);
        d.* = .{ .f = f, .body = pf.header_size, .row_bytes = h.row_bytes, .rows = h.rows(), .keep = .{ .f = f, .period_ms = 200 } };
        d.keep.start();
        return d;
    }

    pub fn close(d: *Direct) void {
        d.keep.stop();
        d.f.close();
        std.heap.page_allocator.destroy(d);
    }

    threadlocal var tmp: [2 * dio.page]u8 align(dio.page) = undefined;

    /// Row r's stored bytes into out (row_bytes); false on a read error (use the mapping).
    pub fn fetch(d: *Direct, r: usize, out: []u8) bool {
        std.debug.assert(out.len == d.row_bytes and r < d.rows);
        const ok = d.f.readAt(d.body + @as(u64, r) * d.row_bytes, out, &tmp);
        _ = (if (ok) &d.reads else &d.fails).fetchAdd(1, .monotonic);
        d.keep.touch();
        return ok;
    }
};

/// Whether to read PLE rows directly (ZINC_PLE_IO unset or "direct"; "mmap": no).
pub fn wanted() bool {
    const v = std.c.getenv("ZINC_PLE_IO") orelse return true;
    return !std.mem.eql(u8, std.mem.span(v), "mmap");
}
