//! DuckDuckGo's HTML results page (no key): titles, real URLs, snippets.
const std = @import("std");
const html = @import("html.zig");

pub const Hit = struct { title: []const u8, url: []const u8, snippet: []const u8 };

pub fn searchUrl(a: std.mem.Allocator, base: []const u8, query: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, base);
    for (query) |c| {
        if (std.ascii.isAlphanumeric(c) or c == '-' or c == '_' or c == '.') try out.append(a, c) else if (c == ' ') try out.append(a, '+') else try out.print(a, "%{X:0>2}", .{c});
    }
    return out.items;
}

/// Tags out, entities decoded, spaces collapsed.
fn plain(a: std.mem.Allocator, s: []const u8) ![]const u8 {
    var t: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (std.mem.indexOfScalarPos(u8, s, i, '<')) |lt| {
        try t.appendSlice(a, s[i..lt]);
        i = (std.mem.indexOfScalarPos(u8, s, lt, '>') orelse s.len - 1) + 1;
    }
    try t.appendSlice(a, s[i..]);
    var d: std.ArrayList(u8) = .empty;
    try html.entities(a, t.items, &d);
    var out: std.ArrayList(u8) = .empty;
    var it = std.mem.tokenizeAny(u8, d.items, " \t\r\n");
    while (it.next()) |w| {
        if (out.items.len > 0) try out.append(a, ' ');
        try out.appendSlice(a, w);
    }
    return out.items;
}

/// The uddg= target of a //duckduckgo.com/l/ link, else the href itself.
fn target(a: std.mem.Allocator, href_raw: []const u8) ![]const u8 {
    var hb: std.ArrayList(u8) = .empty;
    try html.entities(a, href_raw, &hb);
    const href = hb.items;
    const at = std.mem.indexOf(u8, href, "uddg=") orelse return href;
    const v = std.mem.sliceTo(href[at + 5 ..], '&');
    const buf = try a.dupe(u8, v);
    return std.Uri.percentDecodeInPlace(buf);
}

fn attr(tag: []const u8, name: []const u8) ?[]const u8 {
    var key: [16]u8 = undefined;
    const k = std.fmt.bufPrint(&key, "{s}=\"", .{name}) catch return null;
    const at = std.mem.indexOf(u8, tag, k) orelse return null;
    return std.mem.sliceTo(tag[at + k.len ..], '"');
}

pub fn parse(a: std.mem.Allocator, page: []const u8, max: usize) ![]Hit {
    var out: std.ArrayList(Hit) = .empty;
    var i: usize = 0;
    while (out.items.len < max) {
        const at = std.mem.indexOfPos(u8, page, i, "class=\"result__a\"") orelse break;
        const open = std.mem.lastIndexOfScalar(u8, page[0..at], '<') orelse break;
        const gt = std.mem.indexOfScalarPos(u8, page, at, '>') orelse break;
        const end = std.mem.indexOfPos(u8, page, gt, "</a>") orelse break;
        i = end;
        const url = try target(a, attr(page[open..gt], "href") orelse continue);
        if (std.mem.indexOf(u8, url, "duckduckgo.com/y.js") != null or !std.mem.startsWith(u8, url, "http")) continue; // ads
        const next = std.mem.indexOfPos(u8, page, end, "class=\"result__a\"") orelse page.len;
        var snippet: []const u8 = "";
        if (std.mem.indexOfPos(u8, page[0..next], end, "class=\"result__snippet\"")) |s| {
            // no '>' or "</a>" (a cut or hostile page): no snippet, not a reversed slice
            if (std.mem.indexOfScalarPos(u8, page, s, '>')) |sg| if (std.mem.indexOfPos(u8, page, sg, "</a>")) |se| {
                snippet = try plain(a, page[sg + 1 .. se]);
            };
        }
        try out.append(a, .{ .title = try plain(a, page[gt + 1 .. end]), .url = url, .snippet = snippet });
    }
    return out.items;
}

test "results from a captured page" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hits = try parse(a, @embedFile("testdata/ddg.html"), 10);
    try std.testing.expectEqual(@as(usize, 3), hits.len);
    try std.testing.expectEqualStrings("https://ziglang.org/", hits[0].url);
    try std.testing.expectEqualStrings("Home \u{26a1} Zig Programming Language", hits[0].title);
    try std.testing.expectEqualStrings("https://en.wikipedia.org/wiki/Zig_(programming_language)", hits[1].url);
    try std.testing.expect(std.mem.startsWith(u8, hits[1].snippet, "Zig is a general-purpose system programming language"));
    try std.testing.expectEqualStrings("Download & Documentation \u{26a1} Zig Programming Language", hits[2].title);
    try std.testing.expect(std.mem.indexOf(u8, hits[2].snippet, "If you're automating") != null);
    try std.testing.expectEqualStrings("https://h/?q=a+b%26c", try searchUrl(a, "https://h/?q=", "a b&c"));
    // a snippet without its closing tag, or without '>'
    for ([_][]const u8{ "<a class=\"result__a\" href=\"http://x\">t</a> class=\"result__snippet\">x", "<a class=\"result__a\" href=\"http://x\">t</a> class=\"result__snippet\"" }) |page| {
        const h = try parse(a, page, 10);
        try std.testing.expectEqual(@as(usize, 1), h.len);
        try std.testing.expectEqualStrings("", h[0].snippet);
    }
}
