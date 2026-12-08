//! A turn's sources: one [n] per page across its searches and fetches, keyed by canonical URL.
const std = @import("std");

pub const Source = struct {
    n: usize = 0,
    title: []const u8,
    url: []const u8, // exactly as shown to the model (fetch_url's allow list matches it)
    domain: []const u8 = "",
    date: []const u8 = "", // published, YYYY-MM-DD when known
};

pub const Cites = struct {
    base: usize = 1,
    list: std.ArrayList(Source) = .empty,
    keys: std.ArrayList([]const u8) = .empty,
    /// The turn's searches (normalized) and the numbers each showed.
    searches: std.ArrayList(Search) = .empty,

    pub const Search = struct { query: []const u8, ns: []const usize };

    /// `s` numbered: the page's earlier entry (title and date filled in if missing), else a new one.
    pub fn add(c: *Cites, a: std.mem.Allocator, s: Source) !Source {
        const k = try key(a, s.url);
        for (c.keys.items, c.list.items) |x, *e| if (std.mem.eql(u8, x, k)) {
            if (e.title.len == 0 or std.mem.eql(u8, e.title, e.url)) e.title = s.title;
            if (e.date.len == 0) e.date = s.date;
            return e.*;
        };
        var n = s;
        n.n = c.next();
        if (n.domain.len == 0) n.domain = domain(s.url);
        try c.list.append(a, n);
        try c.keys.append(a, k);
        return n;
    }

    /// A source a tool numbered itself (from first_source): kept unless its page is known.
    pub fn note(c: *Cites, a: std.mem.Allocator, s: Source) !void {
        const k = try key(a, s.url);
        for (c.keys.items) |x| if (std.mem.eql(u8, x, k)) return;
        try c.list.append(a, s);
        try c.keys.append(a, k);
    }

    pub fn next(c: *const Cites) usize {
        var n = c.base;
        for (c.list.items) |s| n = @max(n, s.n + 1);
        return n;
    }

    /// The numbers an identical earlier search showed.
    pub fn repeated(c: *const Cites, query: []const u8) ?[]const usize {
        var b: [512]u8 = undefined;
        const q = norm(&b, query);
        for (c.searches.items) |s| if (std.mem.eql(u8, s.query, q)) return s.ns;
        return null;
    }

    pub fn searched(c: *Cites, a: std.mem.Allocator, query: []const u8, ns: []const usize) !void {
        var b: [512]u8 = undefined;
        try c.searches.append(a, .{ .query = try a.dupe(u8, norm(&b, query)), .ns = try a.dupe(usize, ns) });
    }

    /// The last search's query: what fetch_url looks for when not told.
    pub fn lastQuery(c: *const Cites) []const u8 {
        return if (c.searches.items.len > 0) c.searches.items[c.searches.items.len - 1].query else "";
    }
};

/// Lower case, single spaces.
fn norm(buf: []u8, s: []const u8) []const u8 {
    var n: usize = 0;
    var it = std.mem.tokenizeAny(u8, s, " \t\r\n");
    while (it.next()) |w| {
        if (n + w.len + 1 > buf.len) break;
        if (n > 0) {
            buf[n] = ' ';
            n += 1;
        }
        for (w, buf[n..][0..w.len]) |ch, *o| o.* = std.ascii.toLower(ch);
        n += w.len;
    }
    return buf[0..n];
}

/// The host without "www.".
pub fn domain(url: []const u8) []const u8 {
    const after = if (std.mem.indexOf(u8, url, "://")) |i| url[i + 3 ..] else url;
    const end = std.mem.indexOfAny(u8, after, "/?#") orelse after.len;
    var h = after[0..end];
    if (std.mem.lastIndexOfScalar(u8, h, '@')) |at| h = h[at + 1 ..];
    if (h.len > 0 and h[0] == '[') {
        if (std.mem.indexOfScalar(u8, h, ']')) |e| h = h[0 .. e + 1];
    } else if (std.mem.indexOfScalar(u8, h, ':')) |c| h = h[0..c];
    return if (std.ascii.startsWithIgnoreCase(h, "www.")) h[4..] else h;
}

const tracking = [_][]const u8{ "utm_", "fbclid", "gclid", "mc_cid", "mc_eid", "ref", "ref_src", "spm" };

/// The dedupe key: no scheme, lower-case host without www., no fragment, no tracking
/// parameters, no trailing slash, arXiv /pdf/ and versions folded into /abs/.
pub fn key(a: std.mem.Allocator, url: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    const d = domain(url);
    const after = if (std.mem.indexOf(u8, url, "://")) |i| url[i + 3 ..] else url;
    const hend = std.mem.indexOfAny(u8, after, "/?#") orelse after.len;
    var hp = after[0..hend]; // host and port
    if (std.mem.lastIndexOfScalar(u8, hp, '@')) |at| hp = hp[at + 1 ..];
    if (std.ascii.startsWithIgnoreCase(hp, "www.")) hp = hp[4..];
    for (hp) |ch| try out.append(a, std.ascii.toLower(ch));
    const rest = after[hend..];
    const no_frag = rest[0 .. std.mem.indexOfScalar(u8, rest, '#') orelse rest.len];
    const qi = std.mem.indexOfScalar(u8, no_frag, '?') orelse no_frag.len;
    var path = std.mem.trimEnd(u8, no_frag[0..qi], "/");
    if (std.ascii.eqlIgnoreCase(d, "arxiv.org")) path = try arxiv(a, path);
    try out.appendSlice(a, path);
    var sep: u8 = '?';
    var it = std.mem.splitScalar(u8, if (qi < no_frag.len) no_frag[qi + 1 ..] else "", '&');
    while (it.next()) |p| {
        if (p.len == 0) continue;
        const name = p[0 .. std.mem.indexOfScalar(u8, p, '=') orelse p.len];
        const drop = for (tracking) |t| (if (if (t[t.len - 1] == '_') std.mem.startsWith(u8, name, t) else std.mem.eql(u8, name, t)) break true) else false;
        if (drop) continue;
        try out.append(a, sep);
        try out.appendSlice(a, p);
        sep = '&';
    }
    return out.items;
}

/// /pdf/2612.11711v2 and /html/2612.11711v1 -> /abs/2612.11711
fn arxiv(a: std.mem.Allocator, path: []const u8) ![]const u8 {
    for ([_][]const u8{ "/abs/", "/pdf/", "/html/" }) |p| if (std.mem.startsWith(u8, path, p)) {
        var id = path[p.len..];
        if (std.mem.endsWith(u8, id, ".pdf")) id = id[0 .. id.len - 4];
        if (std.mem.lastIndexOfScalar(u8, id, 'v')) |v| if (v > 0 and v + 1 < id.len and std.ascii.isDigit(id[v - 1]) and allDigits(id[v + 1 ..])) {
            id = id[0..v];
        };
        return std.fmt.allocPrint(a, "/abs/{s}", .{id});
    };
    return path;
}

fn allDigits(s: []const u8) bool {
    for (s) |ch| if (!std.ascii.isDigit(ch)) return false;
    return s.len > 0;
}

test "one number per page across calls; tracking and arXiv versions folded" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c: Cites = .{};
    const x = try c.add(a, .{ .title = "A", .url = "https://www.Example.com/post/?utm_source=x#top" });
    const y = try c.add(a, .{ .title = "B", .url = "http://example.com/post" });
    const z = try c.add(a, .{ .title = "P", .url = "https://arxiv.org/pdf/2612.11711v2" });
    const w = try c.add(a, .{ .title = "P2", .url = "https://arxiv.org/abs/2612.11711", .date = "2026-12-07" });
    try std.testing.expectEqual(@as(usize, 1), x.n);
    try std.testing.expectEqual(@as(usize, 1), y.n);
    try std.testing.expectEqualStrings("https://www.Example.com/post/?utm_source=x#top", y.url); // the first URL stays
    try std.testing.expectEqualStrings("Example.com", x.domain);
    try std.testing.expectEqual(@as(usize, 2), z.n);
    try std.testing.expectEqual(@as(usize, 2), w.n);
    try std.testing.expectEqualStrings("2026-12-07", c.list.items[1].date);
    try std.testing.expectEqual(@as(usize, 3), c.next());
    try std.testing.expectEqualStrings("example.com/a?id=3", try key(a, "https://example.com/a/?id=3&utm_medium=m&ref=hn"));
    try c.searched(a, "Newest  LLM research", &.{ 1, 2 });
    try std.testing.expectEqual(@as(usize, 2), c.repeated("newest llm RESEARCH").?.len);
    try std.testing.expect(c.repeated("other") == null);
    try std.testing.expectEqualStrings("newest llm research", c.lastQuery());
    try std.testing.expectEqualStrings("host.org", domain("https://user@host.org:8080/x"));
}
