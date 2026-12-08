//! A zip read from memory (DOCX, uploaded archives), and inflate for it and PDF streams.
const std = @import("std");
const flate = std.compress.flate;

pub fn inflate(a: std.mem.Allocator, data: []const u8, container: flate.Container, limit: usize) ![]u8 {
    var in: std.Io.Reader = .fixed(data);
    // not from `a`: an arena kept each stream's 64 KiB window (2000 tiny streams: 128 MiB)
    const win = try std.heap.page_allocator.alloc(u8, flate.max_window_len);
    defer std.heap.page_allocator.free(win);
    var d: flate.Decompress = .init(&in, container, win);
    return d.reader.allocRemaining(a, .limited(limit)) catch |e| switch (e) {
        error.OutOfMemory => e,
        error.StreamTooLong => error.TooLarge,
        else => error.BadCompressedData,
    };
}

pub const Entry = struct { name: []const u8, method: u16, csize: usize, size: usize, offset: usize };

pub const Zip = struct {
    data: []const u8,
    entries: []Entry,

    /// The central directory of `data` (entries point into it).
    pub fn open(a: std.mem.Allocator, data: []const u8) !Zip {
        if (data.len < 22) return error.NotZip;
        var e = data.len - 22;
        while (!std.mem.eql(u8, data[e..][0..4], "PK\x05\x06")) {
            if (e == 0 or data.len - e > 22 + 65535) return error.NotZip;
            e -= 1;
        }
        const count = rd16(data, e + 10);
        var at: usize = rd32(data, e + 16);
        const list = try a.alloc(Entry, count);
        for (list) |*x| {
            if (at + 46 > data.len or !std.mem.eql(u8, data[at..][0..4], "PK\x01\x02")) return error.NotZip;
            const n = rd16(data, at + 28);
            if (at + 46 + n > data.len) return error.NotZip;
            x.* = .{ .method = rd16(data, at + 10), .csize = rd32(data, at + 20), .size = rd32(data, at + 24), .offset = rd32(data, at + 42), .name = data[at + 46 ..][0..n] };
            at += 46 + n + rd16(data, at + 30) + rd16(data, at + 32);
        }
        return .{ .data = data, .entries = list };
    }

    pub fn find(z: Zip, name: []const u8) ?Entry {
        for (z.entries) |x| if (std.mem.eql(u8, x.name, name)) return x;
        return null;
    }

    /// An entry's bytes, at most `limit` of them.
    pub fn read(z: Zip, a: std.mem.Allocator, x: Entry, limit: usize) ![]const u8 {
        const h = x.offset;
        if (h + 30 > z.data.len or !std.mem.eql(u8, z.data[h..][0..4], "PK\x03\x04")) return error.NotZip;
        const start = h + 30 + rd16(z.data, h + 26) + rd16(z.data, h + 28);
        if (start + x.csize > z.data.len) return error.NotZip;
        const raw = z.data[start..][0..x.csize];
        return switch (x.method) {
            0 => if (raw.len > limit) error.TooLarge else raw,
            8 => inflate(a, raw, .raw, limit),
            else => error.UnsupportedCompression,
        };
    }
};

fn rd16(d: []const u8, i: usize) u16 {
    return std.mem.readInt(u16, d[i..][0..2], .little);
}

fn rd32(d: []const u8, i: usize) u32 {
    return std.mem.readInt(u32, d[i..][0..4], .little);
}

test "a stored and a deflated entry read back" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const z = try Zip.open(a, @embedFile("testdata/two.zip"));
    try std.testing.expectEqual(@as(usize, 2), z.entries.len);
    try std.testing.expectEqualStrings("hello\n", try z.read(a, z.find("a.txt").?, 100));
    const b = try z.read(a, z.find("dir/b.txt").?, 10_000);
    try std.testing.expectEqual(@as(usize, 2000), b.len);
    try std.testing.expectError(error.TooLarge, z.read(a, z.find("dir/b.txt").?, 100));
}

test "inflate keeps no window in the caller's arena" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    for (0..200) |_| try std.testing.expectEqualStrings("a", try inflate(arena.allocator(), "\x78\x9c\x4b\x04\x00\x00\x62\x00\x62", .zlib, 10));
    try std.testing.expect(arena.queryCapacity() < 1 << 20); // was 200 x 64 KiB
}
