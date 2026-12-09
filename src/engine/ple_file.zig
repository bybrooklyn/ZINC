//! An uncompressed copy of the PLE n-gram table (`zn ple-extract`): a 4 KiB header, then
//! every shard's rows in order, as BF16 or in a row codec, then the hot rows' BF16 side
//! rows (rowq.markHot). The checkpoint's copy sits on zstd-compressed btrfs, where each
//! missed row decompresses up to 128 KB.
const std = @import("std");
const ple = @import("ple.zig");
const Mat = @import("mat.zig").Mat;
const rowq = @import("../quant/rowq.zig");

pub const header_size = 4096;

pub const Header = extern struct {
    magic: [4]u8 = "ZPLE".*,
    version: u32 = 1,
    codec: u32, // 0: the shards' own encoding (enc), else rowq.Codec + 1
    enc: u32,
    fingerprint: u64,
    n_shards: u64,
    rows_per_shard: u64,
    row_dim: u64,
    row_bytes: u64,
    // zero in files from before these
    n_hot: u64 = 0,
    hot_hash: u64 = 0, // ple_hot.hash of the hot ids
    pending: u64 = 0, // while written: 1 + rows done (resume there); 0 when complete

    /// The same rows in the same encoding (hot rows and progress aside).
    pub fn sameRows(a: Header, b: Header) bool {
        var x = a;
        var y = b;
        x.n_hot = 0;
        x.hot_hash = 0;
        x.pending = 0;
        y.n_hot = 0;
        y.hot_hash = 0;
        y.pending = 0;
        return std.meta.eql(x, y);
    }

    pub fn rows(h: Header) u64 {
        return h.n_shards * h.rows_per_shard;
    }

    /// Bytes of the whole file.
    pub fn fileBytes(h: Header) u64 {
        return header_size + h.rows() * h.row_bytes + h.n_hot * 2 * h.row_dim;
    }

    pub fn hotOffset(h: Header) u64 {
        return header_size + h.rows() * h.row_bytes;
    }

    pub fn codecOf(h: Header) ?rowq.Codec {
        if (h.codec == 0) return null;
        return std.enums.fromInt(rowq.Codec, h.codec - 1);
    }
};

pub fn read(bytes: []const u8) ?Header {
    if (bytes.len < @sizeOf(Header)) return null;
    const h = std.mem.bytesToValue(Header, bytes[0..@sizeOf(Header)]);
    return if (std.mem.eql(u8, &h.magic, "ZPLE") and h.version == 1) h else null;
}

pub fn codecId(codec: ?rowq.Codec) u32 {
    return if (codec) |c| @as(u32, @backingInt(c)) + 1 else 0;
}

pub fn codecName(codec: ?rowq.Codec) []const u8 {
    return if (codec) |c| @tagName(c) else "bf16";
}

pub fn rowBytes(p: *const ple.Ple, codec: ?rowq.Codec) usize {
    return if (codec) |c| c.rowBytes(p.row_dim) else p.shards[0].rowBytes();
}

/// The checkpoint's table: its shape, hash parameters and 16 rows spread over it.
pub fn fingerprint(p: *const ple.Ple) u64 {
    var h = std.hash.Wyhash.init(0x504c45);
    const n = p.shards.len * p.rows_per_shard;
    for ([_]u64{ p.shards.len, p.rows_per_shard, p.row_dim, @backingInt(p.shards[0].enc) }) |v| h.update(std.mem.asBytes(&v));
    for ([_][]const u64{ p.mult, p.sizes, p.offs }) |s| h.update(std.mem.sliceAsBytes(s));
    for (0..16) |i| h.update(ple.rowBytes(p, (n - 1) / 15 * i));
    return h.final();
}

pub fn header(p: *const ple.Ple, codec: ?rowq.Codec) Header {
    return .{
        .codec = codecId(codec),
        .enc = @backingInt(p.shards[0].enc),
        .fingerprint = fingerprint(p),
        .n_shards = p.shards.len,
        .rows_per_shard = p.rows_per_shard,
        .row_dim = p.row_dim,
        .row_bytes = rowBytes(p, codec),
    };
}

/// `dir`/ple-<fingerprint>.<codec>
pub fn path(a: std.mem.Allocator, dir: []const u8, fp: u64, codec: ?rowq.Codec) ![]u8 {
    return std.fmt.allocPrint(a, "{s}/ple-{x:0>16}.{s}", .{ dir, fp, codecName(codec) });
}

/// Point p (BF16 shards from the checkpoint) at `bytes`, a mapped extract of it with
/// header `want` (hot rows aside). Arrays come from `a`. error.Mismatch if the file is
/// for other rows or unfinished.
pub fn use(a: std.mem.Allocator, p: *ple.Ple, bytes: []const u8, want: Header) !void {
    if (bytes.len < header_size) return error.Mismatch;
    const h = read(bytes) orelse return error.Mismatch;
    if (!h.sameRows(want) or h.pending != 0) return error.Mismatch;
    // n_hot is not in sameRows: bound it by the file before fileBytes multiplies it
    if (h.row_dim != 0 and h.n_hot > bytes.len / (2 * h.row_dim)) return error.Mismatch;
    if (bytes.len != h.fileBytes()) return error.Mismatch;
    const per = h.rows_per_shard * h.row_bytes;
    const body = bytes[header_size..];
    if (h.codec == 0) {
        if (h.n_hot != 0) return error.Mismatch;
        const shards = try a.alloc(Mat, h.n_shards);
        for (shards, 0..) |*m, s| {
            m.* = .{ .enc = p.shards[0].enc, .rows = h.rows_per_shard, .cols = h.row_dim, .data = body[s * per ..][0..per] };
            m.randomAccess();
            @import("filemap.zig").droppable(m.data);
        }
        p.shards = shards;
        return;
    }
    const codec = h.codecOf() orelse return error.Mismatch;
    const hot = bytes[h.hotOffset()..];
    const ts = try a.alloc(rowq.Table, h.n_shards);
    for (ts, 0..) |*t, s| {
        t.* = rowq.Table.init(codec, h.rows_per_shard, h.row_dim, body[s * per ..][0..per]) catch return error.Mismatch;
        t.hot = hot;
        t.hot_id = h.hot_hash;
        t.randomAccess();
        @import("filemap.zig").droppable(t.data);
    }
    p.tables = ts;
    p.shards = &.{};
    p.recode = null;
}

test "ple_file: a forged n_hot that wraps the size check is Mismatch" {
    // 64 rows of 64 bytes: the file is past the 4 KiB header, so use gets to the size check
    const want: Header = .{ .codec = 1, .enc = 0, .fingerprint = 1, .n_shards = 1, .rows_per_shard = 64, .row_dim = 256, .row_bytes = 64 };
    var h = want;
    h.n_hot = (1 << 55) - 1; // n_hot * 2 * row_dim wraps to -512 in u64
    // header + rows, less the 512 bytes the wrapped n_hot term would take off
    const len = header_size + want.rows() * want.row_bytes - 512;
    const buf = try std.testing.allocator.alloc(u8, len);
    defer std.testing.allocator.free(buf);
    @memset(buf, 0);
    @memcpy(buf[0..@sizeOf(Header)], std.mem.asBytes(&h));
    var p: ple.Ple = undefined;
    try std.testing.expectError(error.Mismatch, use(std.testing.allocator, &p, buf, want));
}
