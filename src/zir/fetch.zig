//! HTTPS downloads for `zn pull` (std.http.Client, the platform's TLS roots): small files
//! whole, shards resumed into a partial file with HTTP Range and hashed as they stream.
//! Redirects are followed by hand so Range goes to every hop; HF_TOKEN goes only to
//! huggingface.co itself, never to the CDN it redirects to.
const std = @import("std");
const diag = @import("../engine/diag.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Options = struct {
    /// A generic client name: never anyone's identity.
    user_agent: []const u8 = "zinc-zir/1",
    token: ?[]const u8 = null,
    max_redirects: usize = 8,
};

pub const Client = struct {
    http: std.http.Client,
    o: Options,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, o: Options) Client {
        return .{ .http = .{ .allocator = gpa, .io = io }, .o = o };
    }
    pub fn deinit(c: *Client) void {
        c.http.deinit();
    }
};

const Resp = struct { req: std.http.Client.Request, resp: std.http.Client.Response, status: u16 };

fn hfHost(uri: std.Uri) bool {
    const h = uri.host orelse return false;
    var buf: [256]u8 = undefined;
    const s = h.toRaw(&buf) catch return false;
    return std.ascii.eqlIgnoreCase(s, "huggingface.co");
}

/// GET with redirects; `range_from` > 0 asks for the rest from there. The caller deinits req.
fn open(c: *Client, arena: std.mem.Allocator, url: []const u8, range_from: u64, out: *Resp) !void {
    var cur = url;
    var hops: usize = 0;
    while (true) : (hops += 1) {
        const uri = std.Uri.parse(cur) catch return error.BadUrl;
        if (!std.mem.eql(u8, uri.scheme, "http") and !std.mem.eql(u8, uri.scheme, "https")) return error.UnsupportedScheme;
        var hb: [2][]const u8 = undefined;
        var extra: [2]std.http.Header = undefined;
        var n: usize = 0;
        if (range_from > 0) {
            hb[0] = try std.fmt.allocPrint(arena, "bytes={d}-", .{range_from});
            extra[n] = .{ .name = "Range", .value = hb[0] };
            n += 1;
        }
        const auth: std.http.Client.Request.Headers.Value = if (c.o.token != null and hfHost(uri)) .{ .override = try std.fmt.allocPrint(arena, "Bearer {s}", .{c.o.token.?}) } else .omit;
        out.req = try c.http.request(.GET, uri, .{
            .redirect_behavior = .unhandled,
            .keep_alive = false,
            .headers = .{ .user_agent = .{ .override = c.o.user_agent }, .accept_encoding = .omit, .authorization = auth },
            .extra_headers = extra[0..n],
        });
        errdefer out.req.deinit();
        setTimeout(&out.req);
        try out.req.sendBodiless();
        out.resp = try out.req.receiveHead(&.{});
        out.status = @backingInt(out.resp.head.status);
        if (out.status >= 300 and out.status < 400) if (out.resp.head.location) |loc| {
            if (hops >= c.o.max_redirects) return error.TooManyRedirects;
            cur = try join(arena, cur, loc);
            out.req.deinit();
            continue;
        };
        return;
    }
}

/// A redirect's Location against the URL it came from.
pub fn join(arena: std.mem.Allocator, base: []const u8, loc: []const u8) ![]const u8 {
    if (std.mem.startsWith(u8, loc, "http://") or std.mem.startsWith(u8, loc, "https://")) return arena.dupe(u8, loc);
    const after = (std.mem.indexOf(u8, base, "://") orelse return error.BadUrl) + 3;
    if (std.mem.startsWith(u8, loc, "//")) return std.fmt.allocPrint(arena, "{s}{s}", .{ base[0 .. after - 2], loc });
    const root_end = std.mem.indexOfScalarPos(u8, base, after, '/') orelse base.len;
    if (std.mem.startsWith(u8, loc, "/")) return std.fmt.allocPrint(arena, "{s}{s}", .{ base[0..root_end], loc });
    const path = std.mem.sliceTo(base, '?');
    const i = std.mem.lastIndexOfScalar(u8, path, '/') orelse return error.BadUrl;
    if (i < root_end) return std.fmt.allocPrint(arena, "{s}/{s}", .{ base[0..root_end], loc });
    return std.fmt.allocPrint(arena, "{s}{s}", .{ path[0 .. i + 1], loc });
}

/// A small file whole (manifest, signature, variants); null on 404.
pub fn small(c: *Client, arena: std.mem.Allocator, url: []const u8, max: usize) !?[]u8 {
    var r: Resp = undefined;
    try open(c, arena, url, 0, &r);
    defer r.req.deinit();
    if (r.status == 404) return null;
    if (r.status != 200) return httpFail(url, r.status);
    var tb: [64]u8 = undefined;
    const rd = r.resp.reader(&tb);
    var body: std.ArrayList(u8) = .empty;
    while (true) {
        try body.ensureUnusedCapacity(arena, 16 << 10);
        const room = body.unusedCapacitySlice();
        const n = rd.readSliceShort(room) catch return r.resp.bodyErr() orelse error.ReadFailed;
        if (n == 0) break;
        body.items.len += n;
        if (body.items.len > max) return error.TooLarge;
    }
    return body.items;
}

/// 4xx (but 408 and 429) is the request's fault: HttpStatus, not worth a retry. 5xx, 408 and
/// 429 are the server's: HttpBusy.
fn httpFail(url: []const u8, status: u16) error{ HttpStatus, HttpBusy } {
    diag.set("{s}: HTTP {d}", .{ url, status });
    return if (status >= 500 or status == 408 or status == 429) error.HttpBusy else error.HttpStatus;
}

/// A stalled connection fails after this instead of hanging (the caller retries, resuming).
pub const stall_s = 60;

fn setTimeout(req: *std.http.Client.Request) void {
    const conn = req.connection orelse return;
    const fd = conn.stream_reader.stream.socket.handle;
    var tv: std.c.timeval = .{ .sec = stall_s, .usec = 0 };
    _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &tv, @sizeOf(std.c.timeval));
}

/// Bytes of a part file that are already there; they are hashed into `sha`.
pub fn hashPrefix(io: std.Io, f: std.Io.File, n: u64, sha: *Sha256, buf: []u8) !void {
    var off: u64 = 0;
    while (off < n) {
        const want: usize = @intCast(@min(buf.len, n - off));
        if (try f.readPositionalAll(io, buf[0..want], off) != want) return error.ShortRead;
        sha.update(buf[0..want]);
        off += want;
    }
}

/// Continue `f` (holding `have` bytes, already in `sha`) up to `total` bytes from `url`.
/// `done` grows by each chunk written (and shrinks if the server restarts from zero).
pub fn resumeInto(c: *Client, arena: std.mem.Allocator, io: std.Io, url: []const u8, f: std.Io.File, have_in: u64, total: u64, sha: *Sha256, done: *std.atomic.Value(u64), buf: []u8) !void {
    var have = have_in;
    if (have >= total) return;
    var r: Resp = undefined;
    try open(c, arena, url, have, &r);
    defer r.req.deinit();
    switch (r.status) {
        206 => if (contentRangeStart(r.resp.head) != have) return error.BadRange,
        200 => if (have > 0) { // no ranges here: start over
            _ = done.fetchSub(have, .monotonic);
            have = 0;
            sha.* = .init(.{});
        },
        else => return httpFail(url, r.status),
    }
    try f.setLength(io, have);
    var tb: [64]u8 = undefined;
    const rd = r.resp.reader(&tb);
    while (have < total) {
        const want: usize = @intCast(@min(buf.len, total - have));
        const n = rd.readSliceShort(buf[0..want]) catch return r.resp.bodyErr() orelse error.ReadFailed;
        if (n == 0) return error.ShortBody; // the connection ended early: resumable
        try f.writePositionalAll(io, buf[0..n], have);
        sha.update(buf[0..n]);
        have += n;
        _ = done.fetchAdd(n, .monotonic);
    }
}

fn contentRangeStart(h: std.http.Client.Response.Head) ?u64 {
    var it = h.iterateHeaders();
    while (it.next()) |x| {
        if (!std.ascii.eqlIgnoreCase(x.name, "content-range")) continue;
        const v = std.mem.trim(u8, x.value, " ");
        if (!std.mem.startsWith(u8, v, "bytes ")) return null;
        const dash = std.mem.indexOfScalar(u8, v, '-') orelse return null;
        return std.fmt.parseInt(u64, v[6..dash], 10) catch null;
    }
    return null;
}

test "the token goes to huggingface.co only" {
    try std.testing.expect(hfHost(try std.Uri.parse("https://huggingface.co/o/n/resolve/main/x")));
    try std.testing.expect(hfHost(try std.Uri.parse("https://HuggingFace.co/x")));
    for ([_][]const u8{ "https://cdn-lfs.huggingface.co/x", "https://cas-bridge.xethub.hf.co/x", "https://huggingface.co.evil.com/x", "http://127.0.0.1:1/x" }) |u|
        try std.testing.expect(!hfHost(try std.Uri.parse(u)));
}

test "redirect locations resolve against the URL" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const b = "https://huggingface.co/o/r/resolve/main/shards/ab";
    try std.testing.expectEqualStrings("https://cdn.x/y", try join(a, b, "https://cdn.x/y"));
    try std.testing.expectEqualStrings("https://huggingface.co/api/x", try join(a, b, "/api/x"));
    try std.testing.expectEqualStrings("https://huggingface.co/o/r/resolve/main/shards/cd", try join(a, b, "cd"));
    try std.testing.expectEqualStrings("https://cdn.y/z", try join(a, b, "//cdn.y/z"));
}
