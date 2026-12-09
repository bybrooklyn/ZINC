//! The chat UI compiled into zn (build.zig: -Dui, tools/uipack.zig).
const std = @import("std");
const static_ui = @import("static_ui.zig");

pub const Entry = struct {
    path: []const u8,
    /// gzip stream when `gzipped`, else the file itself
    bytes: []const u8,
    /// size of the file uncompressed
    size: usize,
    gzipped: bool,
    mime: []const u8,
};

pub const Bundle = struct {
    entries: []const Entry,

    /// Bundles come from uipack, so `entries` is sorted by path.
    pub fn get(b: *const Bundle, path: []const u8) ?*const Entry {
        const i = std.sort.binarySearch(Entry, b.entries, path, order) orelse return null;
        return &b.entries[i];
    }

    pub fn resolve(b: *const Bundle, relative: []const u8) ?*const Entry {
        return b.get(relative) orelse if (static_ui.spaRoute(relative)) b.get("index.html") else null;
    }
};

fn order(path: []const u8, e: Entry) std.math.Order {
    return std.mem.order(u8, path, e.path);
}

pub fn fromFiles(comptime files: anytype) Bundle {
    const list = comptime blk: {
        @setEvalBranchQuota(100_000);
        var out: [files.len]Entry = undefined;
        for (files, 0..) |f, i| out[i] = .{ .path = f[0], .bytes = f[1], .size = f[2], .gzipped = f[3], .mime = static_ui.mimeType(f[0]) };
        break :blk out;
    };
    return .{ .entries = &list };
}

/// The bundle built into this binary; empty when built with -Dui=off or without one.
pub const embedded = fromFiles(@import("ui_bundle").files);

/// Accept-Encoding lists gzip (or *) without q=0.
pub fn acceptsGzip(req: []const u8) bool {
    const head = req[0 .. std.mem.indexOf(u8, req, "\r\n\r\n") orelse req.len];
    var lines = std.mem.splitSequence(u8, head, "\r\n");
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        if (!std.ascii.eqlIgnoreCase(std.mem.trim(u8, line[0..colon], " "), "accept-encoding")) continue;
        var codings = std.mem.splitScalar(u8, line[colon + 1 ..], ',');
        while (codings.next()) |raw| {
            var parts = std.mem.splitScalar(u8, raw, ';');
            const name = std.mem.trim(u8, parts.first(), " \t");
            if (!std.ascii.eqlIgnoreCase(name, "gzip") and !std.mem.eql(u8, name, "*")) continue;
            const q = std.mem.trim(u8, parts.rest(), " \t");
            if (std.mem.startsWith(u8, q, "q=") and (std.fmt.parseFloat(f32, q[2..]) catch 1) == 0) return false;
            return true;
        }
    }
    return false;
}

/// Streams a gzipped entry out uncompressed, for clients without gzip.
pub const Inflater = struct {
    in: std.Io.Reader,
    d: std.compress.flate.Decompress,
    window: [std.compress.flate.max_window_len]u8,

    pub fn init(z: *Inflater, gz: []const u8) void {
        z.in = .fixed(gz);
        z.d = .init(&z.in, .gzip, &z.window);
    }

    /// 0 at the end
    pub fn read(z: *Inflater, buf: []u8) !usize {
        return z.d.reader.readSliceShort(buf);
    }
};

fn inflateAll(e: *const Entry, alloc: std.mem.Allocator) ![]u8 {
    const z = try alloc.create(Inflater);
    defer alloc.destroy(z);
    z.init(e.bytes);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var buf: [1000]u8 = undefined; // small, to cross chunk edges
    while (true) {
        const n = try z.read(&buf);
        if (n == 0) return out.toOwnedSlice(alloc);
        try out.appendSlice(alloc, buf[0..n]);
    }
}

pub const test_bundle = fromFiles(@import("ui_test_bundle").files);

test "embedded lookup: path, type, SPA fallback, gzip round trip" {
    const b = &test_bundle;
    const index = b.get("index.html").?;
    try std.testing.expectEqualStrings("text/html; charset=utf-8", index.mime);
    try std.testing.expectEqualStrings("text/javascript; charset=utf-8", b.get("_app/immutable/app.abc123.js").?.mime);
    try std.testing.expectEqualStrings("text/plain; charset=utf-8", b.get("licenses/llama-ui.txt").?.mime);
    try std.testing.expect(b.get("missing.js") == null);
    try std.testing.expect(b.resolve("chat/abc") == index);
    try std.testing.expect(b.resolve("chat/abc/") == index);
    try std.testing.expect(b.resolve("_app/missing") == null);
    try std.testing.expect(b.resolve("x.css") == null);
    try std.testing.expect(b.get(".commit") == null);

    const raw = @embedFile("../testdata/ui/_app/immutable/app.abc123.js");
    const app = b.get("_app/immutable/app.abc123.js").?;
    try std.testing.expect(app.gzipped and app.bytes.len < raw.len);
    const back = try inflateAll(app, std.testing.allocator);
    defer std.testing.allocator.free(back);
    try std.testing.expectEqualStrings(raw, back);
    try std.testing.expectEqual(raw.len, app.size);

    // uipack roots the index like static_ui does for a directory
    const html = if (index.gzipped) try inflateAll(index, std.testing.allocator) else try std.testing.allocator.dupe(u8, index.bytes);
    defer std.testing.allocator.free(html);
    try std.testing.expect(std.mem.indexOf(u8, html, "<base href=\"/\">") != null);
    try std.testing.expectEqual(html.len, index.size);
}

test acceptsGzip {
    try std.testing.expect(acceptsGzip("GET / HTTP/1.1\r\nAccept-Encoding: gzip, deflate, br\r\n\r\n"));
    try std.testing.expect(acceptsGzip("GET / HTTP/1.1\r\naccept-encoding: br;q=1, *;q=0.5\r\n\r\n"));
    try std.testing.expect(!acceptsGzip("GET / HTTP/1.1\r\nAccept-Encoding: gzip;q=0\r\n\r\n"));
    try std.testing.expect(!acceptsGzip("GET / HTTP/1.1\r\nAccept-Encoding: br\r\n\r\n"));
    try std.testing.expect(!acceptsGzip("GET / HTTP/1.1\r\nHost: x\r\n\r\ngzip"));
}

/// The startup line saying which web UI `zn serve` serves; the fallback one reads as a warning.
pub fn announce(w: *std.Io.Writer, files: usize, dir: ?[]const u8, commit: []const u8) !void {
    if (dir) |d| return w.print("zn serve: web UI from {s}\n", .{d});
    if (files > 0) return w.print("zn serve: web UI: built in (commit {s}, {d} files)\n", .{ commit, files });
    try w.writeAll("zn serve: web UI: fallback page, rebuild with -Dui=on\n");
}

test "announce names the UI that is served" {
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try announce(&aw.writer, 285, null, "abc123");
    try announce(&aw.writer, 285, "/x/ui", "abc123");
    try announce(&aw.writer, 0, null, "abc123");
    try std.testing.expectEqualStrings("zn serve: web UI: built in (commit abc123, 285 files)\nzn serve: web UI from /x/ui\nzn serve: web UI: fallback page, rebuild with -Dui=on\n", aw.written());
}
