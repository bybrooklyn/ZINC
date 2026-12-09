//! web_search's engines in turn: the owner's backend (search.json) first, then DuckDuckGo's
//! html and lite pages, public SearXNG instances, Wikipedia. Each host is paced and rests
//! after a refusal (pacer.zig); a refusal moves on at once instead of retrying the same host.
//! The idea is ddgs's (many engines, the next when one fails), as Unsloth Studio uses it.
const std = @import("std");
const web = @import("web.zig");
const ddg = @import("ddg.zig");
const engines = @import("engines.zig");
const pacer = @import("pacer.zig");
const pub_sx = @import("searx_public.zig");
const Found = engines.Found;
const Recency = engines.Recency;
const Hit = ddg.Hit;

/// Gaps between two requests to one host, in ms (Options.pace_ms overrides all).
const gap = struct {
    const duck = 2000;
    const public = 10_000;
    const wiki = 1000;
};
/// An honest name for hosts we borrow from.
const public_agent = "Zinc/1.0 (local assistant; at most one search per instance every 10 s)";

const Run = struct {
    a: std.mem.Allocator,
    io: std.Io,
    o: web.Options,
    p: *pacer.Pacer,
    notes: std.ArrayList(u8) = .empty,

    fn note(r: *Run, comptime f: []const u8, args: anytype) void {
        if (r.notes.items.len > 0) r.notes.appendSlice(r.a, "; ") catch {};
        r.notes.print(r.a, f, args) catch {};
    }

    fn gapOf(r: *Run, ms: u64) u64 {
        return r.o.pace_ms orelse ms;
    }

    /// GET `url` as engine `what` on its paced turn: the page, or null (resting, refused,
    /// unreachable; noted, and a refusal rests the host).
    fn ask(r: *Run, what: []const u8, url: []const u8, o: web.Options, ms: u64) ?web.Page {
        const key = std.fmt.allocPrint(r.a, "{s} {s}", .{ what, host(url) }) catch return null;
        if (!r.p.turn(r.io, key, r.gapOf(ms))) {
            r.note("{s} resting", .{what});
            return null;
        }
        const page = web.get(r.a, r.io, url, o) catch |e| {
            r.note("{s} failed ({s})", .{ what, @errorName(e) });
            return null;
        };
        if (ddg.refused(page.status, page.body) or page.status == 403 or page.status == 503 or bot(page.body)) {
            r.note("{s} refused (rests {d} s)", .{ what, @divTrunc(r.p.refused(r.io, key), 1000) });
            return null;
        }
        if (page.status != 200) {
            r.note("{s}: HTTP {d}", .{ what, page.status });
            return null;
        }
        r.p.answered(r.io, key);
        return page;
    }
};

/// A bot check or captcha served as a 200 (an HTML page's head; JSON never is one).
fn bot(body: []const u8) bool {
    const head = std.mem.trimStart(u8, body[0..@min(body.len, 4096)], " \t\r\n");
    if (head.len == 0 or head[0] != '<') return false;
    for ([_][]const u8{ "<title>Captcha", "<title>Making sure you", "<title>Security check", "<title>Just a moment", "challenge-form" }) |m|
        if (std.mem.indexOf(u8, head, m) != null) return true;
    return false;
}

fn host(url: []const u8) []const u8 {
    const after = if (std.mem.indexOf(u8, url, "://")) |i| url[i + 3 ..] else url;
    return after[0 .. std.mem.indexOfAny(u8, after, "/?#") orelse after.len];
}

/// The first engine that answers. Nothing answering: no hits, status 503, the notes say why.
pub fn search(a: std.mem.Allocator, io: std.Io, cfg: engines.Config, o: web.Options, query: []const u8, recency: ?Recency) !Found {
    var r: Run = .{ .a = a, .io = io, .o = o, .p = o.pacer orelse &pacer.global };
    if (cfg.backend != .ddg) {
        if (engines.other(a, io, cfg, o, query, recency)) |hs| return .{ .hits = hs, .engine = engines.name(cfg.backend) } else |e| r.note("{s} failed ({s})", .{ engines.name(cfg.backend), @errorName(e) });
    }
    const df: ?u8 = if (recency) |x| @tagName(x)[0] else null; // d w m y
    if (r.ask("DuckDuckGo", try ddg.searchUrl(a, o.search_url, query, df), o, gap.duck)) |p|
        return done(&r, try ddg.parse(a, p.body, 30), "DuckDuckGo");
    if (r.ask("DuckDuckGo lite", try ddg.searchUrl(a, o.lite_url, query, df), o, gap.duck)) |p|
        return done(&r, try ddg.parseLite(a, p.body, 30), "DuckDuckGo lite");
    if (cfg.public and cfg.cache.len > 0) if (try public(&r, cfg.cache, query, recency)) |f| return f;
    var wo = o;
    wo.accept = "application/json";
    if (r.ask("Wikipedia", try ddg.searchUrl(a, o.wiki_url, query, null), wo, gap.wiki)) |p|
        return done(&r, parseWiki(a, p.body) catch &.{}, "Wikipedia");
    return .{ .hits = &.{}, .engine = "", .status = 503, .note = r.notes.items };
}

fn done(r: *Run, hits: []Hit, engine: []const u8) !Found {
    const note = if (r.notes.items.len > 0) try std.fmt.allocPrint(r.a, "{s}; these are from {s}", .{ r.notes.items, engine }) else "";
    return .{ .hits = hits, .engine = engine, .note = note };
}

/// Two public instances at most, each on its own 10 s turn; one that refuses rests a day.
fn public(r: *Run, cache_path: []const u8, query: []const u8, recency: ?Recency) !?Found {
    const a = r.a;
    const t = pub_sx.now();
    var c = pub_sx.load(a, r.io, cache_path);
    if (pub_sx.stale(c, t)) c = try refresh(r, cache_path, c, t);
    var seed: [8]u8 = undefined;
    r.io.random(&seed);
    var so = r.o;
    so.user_agent = public_agent;
    so.accept = "application/json";
    so.max_redirects = 0;
    so.timeout_ms = @min(so.timeout_ms, 8000);
    for (try pub_sx.pick(a, c, t, std.mem.readInt(u64, &seed, .little), 2)) |inst| {
        var u: std.ArrayList(u8) = .empty;
        try u.print(a, "{s}/search?format=json&q=", .{inst});
        try ddg.encode(a, &u, query);
        if (recency) |x| try u.print(a, "&time_range={s}", .{@tagName(x)});
        // JSON with hits: an answer; JSON without: the next; a refusal or a page: a day off
        const hits = if (r.ask("SearXNG", u.items, so, gap.public)) |p| engines.parseSearxng(a, p.body) catch null else null;
        if (hits) |h| {
            if (h.len > 0) return try done(r, h, host(inst));
            continue;
        }
        pub_sx.mark(&c, inst, t);
        pub_sx.save(a, r.io, cache_path, c);
    }
    return null;
}

/// searx.space's list, at most once a day (a failed fetch is retried in an hour).
fn refresh(r: *Run, path: []const u8, old: pub_sx.Cache, t: i64) !pub_sx.Cache {
    var c = old;
    c.fetched = t - pub_sx.day_s + 3600;
    var lo = r.o;
    lo.accept = "application/json";
    if (r.ask("searx.space", r.o.public_list_url, lo, 60_000)) |p| if (pub_sx.filter(r.a, p.body)) |list| {
        for (list) |*i| for (old.instances) |b| if (std.mem.eql(u8, b.url, i.url)) {
            i.bad_until = b.bad_until;
        };
        c = .{ .fetched = t, .instances = list };
    } else |_| {};
    pub_sx.save(r.a, r.io, path, c);
    return c;
}

/// Wikipedia's opensearch: ["q", [titles], [descriptions], [urls]].
pub fn parseWiki(a: std.mem.Allocator, body: []const u8) ![]Hit {
    const v = try std.json.parseFromSliceLeaky(std.json.Value, a, body, .{});
    if (v != .array or v.array.items.len < 4) return &.{};
    const t = v.array.items[1];
    const d = v.array.items[2];
    const u = v.array.items[3];
    if (t != .array or u != .array) return &.{};
    var out: std.ArrayList(Hit) = .empty;
    for (t.array.items, 0..) |x, i| {
        if (x != .string or i >= u.array.items.len or u.array.items[i] != .string) continue;
        const desc = if (d == .array and i < d.array.items.len and d.array.items[i] == .string) d.array.items[i].string else "";
        try out.append(a, .{ .title = x.string, .url = u.array.items[i].string, .snippet = desc });
    }
    return out.items;
}

test "Wikipedia's opensearch reply" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const h = try parseWiki(arena.allocator(),
        \\["zig programming language",["Zig (programming language)","ZPL programming language"],["",""],["https://en.wikipedia.org/wiki/Zig_(programming_language)","https://en.wikipedia.org/wiki/ZPL_programming_language"]]
    );
    try std.testing.expectEqual(@as(usize, 2), h.len);
    try std.testing.expectEqualStrings("https://en.wikipedia.org/wiki/Zig_(programming_language)", h[0].url);
    try std.testing.expect(bot("<html><head><title>Captcha</title>"));
    try std.testing.expect(!bot("<html><head><title>Results</title>"));
    try std.testing.expectEqualStrings("a.org:8080", host("https://a.org:8080/x?q=1"));
}

test {
    _ = @import("chain_test.zig");
}
