//! Request stop sequences: text is released only once it cannot be the start of a stop
//! string, and generation ends at the first match (the stop string itself is not sent).
const std = @import("std");
const Tokenizer = @import("../tok/bpe.zig").Tokenizer;

pub const max_stops = 8;

pub const Error = error{TooManyStops};

pub const StopFilter = struct {
    stops: []const []const u8,
    held: std.ArrayList(u8) = .empty,
    hit: ?[]const u8 = null, // the stop string that matched

    pub fn deinit(f: *StopFilter, a: std.mem.Allocator) void {
        f.held.deinit(a);
    }

    /// Feed generated text; returns what is safe to send now (valid until the next call).
    pub fn push(f: *StopFilter, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u8)) !void {
        out.clearRetainingCapacity();
        if (f.hit != null) return;
        try f.held.appendSlice(a, text);
        const h = f.held.items;
        // the earliest complete stop string ends it
        var cut: ?usize = null;
        for (f.stops) |s| {
            if (s.len == 0) continue;
            if (std.mem.indexOf(u8, h, s)) |i| {
                if (cut == null or i < cut.?) {
                    cut = i;
                    f.hit = s;
                }
            }
        }
        if (cut) |i| {
            try out.appendSlice(a, h[0..i]);
            f.held.clearRetainingCapacity();
            return;
        }
        // keep the longest tail that is the start of some stop string
        var keep: usize = 0;
        for (f.stops) |s| {
            var n = @min(s.len -| 1, h.len);
            while (n > keep) : (n -= 1) {
                if (std.mem.eql(u8, h[h.len - n ..], s[0..n])) {
                    keep = n;
                    break;
                }
            }
        }
        try out.appendSlice(a, h[0 .. h.len - keep]);
        std.mem.copyForwards(u8, f.held.items[0..keep], h[h.len - keep ..]);
        f.held.shrinkRetainingCapacity(keep);
    }

    /// What is still held when generation ends without a match.
    pub fn rest(f: *const StopFilter) []const u8 {
        return if (f.hit != null) "" else f.held.items;
    }
};

/// A stream's stop strings watched token by token, as the client's StopFilter sees them
/// (the scheduler's own copy: it ends the stream at the match, before feeding past it).
pub const Watch = struct {
    tok: ?*const Tokenizer = null,
    filt: StopFilter = .{ .stops = &.{} },
    text: std.ArrayList(u8) = .empty,
    safe: std.ArrayList(u8) = .empty,

    /// Whether id's text completes a stop string (each id once, in order).
    pub fn hit(w: *Watch, a: std.mem.Allocator, id: u32) !bool {
        const tok = w.tok orelse return false;
        if (w.filt.stops.len == 0 or w.filt.hit != null) return w.filt.hit != null;
        w.text.clearRetainingCapacity();
        try tok.appendDecodedToken(a, &w.text, id);
        try w.filt.push(a, w.text.items, &w.safe);
        return w.filt.hit != null;
    }

    pub fn deinit(w: *Watch, a: std.mem.Allocator) void {
        w.filt.deinit(a);
        w.text.deinit(a);
        w.safe.deinit(a);
    }
};

/// The stop strings of a request: OpenAI `stop` (string or array) or Anthropic
/// `stop_sequences`, capped together at `max_stops`. A further non-empty string is
/// `error.TooManyStops`, never a silent drop (the 9th would never be enforced).
pub fn parse(root: std.json.ObjectMap, buf: *[max_stops][]const u8) Error![]const []const u8 {
    var n: usize = 0;
    for ([_][]const u8{ "stop", "stop_sequences" }) |key| {
        const v = root.get(key) orelse continue;
        switch (v) {
            .string => |s| if (s.len > 0) {
                if (n == max_stops) return error.TooManyStops;
                buf[n] = s;
                n += 1;
            },
            .array => |arr| for (arr.items) |item| {
                if (item == .string and item.string.len > 0) {
                    if (n == max_stops) return error.TooManyStops;
                    buf[n] = item.string;
                    n += 1;
                }
            },
            else => {},
        }
    }
    return buf[0..n];
}

test "parse: the 9th non-empty stop string is an error, never silently dropped" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var buf: [max_stops][]const u8 = undefined;
    const mk = struct {
        fn obj(al: std.mem.Allocator, key: []const u8, n: usize) !std.json.ObjectMap {
            var arr = std.json.Array.init(al);
            for (0..n) |i| try arr.append(.{ .string = try std.fmt.allocPrint(al, "s{d}", .{i}) });
            var o: std.json.ObjectMap = .empty;
            try o.put(al, key, .{ .array = arr });
            return o;
        }
    };
    // 8 strings, on either key: all kept, in order
    var o8 = try mk.obj(a, "stop", 8);
    const got8 = try parse(o8, &buf);
    try std.testing.expectEqual(@as(usize, 8), got8.len);
    for (got8, 0..) |s, i| try std.testing.expectEqualStrings(try std.fmt.allocPrint(a, "s{d}", .{i}), s);
    _ = &o8;
    var o8a = try mk.obj(a, "stop_sequences", 8);
    try std.testing.expectEqual(@as(usize, 8), (try parse(o8a, &buf)).len);
    _ = &o8a;
    // 9 on either key: TooManyStops
    var o9 = try mk.obj(a, "stop", 9);
    try std.testing.expectError(error.TooManyStops, parse(o9, &buf));
    _ = &o9;
    var o9a = try mk.obj(a, "stop_sequences", 9);
    try std.testing.expectError(error.TooManyStops, parse(o9a, &buf));
    _ = &o9a;
    // the cap is across both keys together: 5 + 4 non-empty is a 9th string
    const both = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"],\"stop_sequences\":[\"f\",\"g\",\"h\",\"i\"]}", .{});
    try std.testing.expectError(error.TooManyStops, parse(both.object, &buf));
    const both8 = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\"],\"stop_sequences\":[\"f\",\"g\",\"h\"]}", .{});
    try std.testing.expectEqual(@as(usize, 8), (try parse(both8.object, &buf)).len);
    // empty strings do not count towards the cap, and are not kept
    const empty = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"stop\":[\"\",\"a\",\"\",\"b\",\"\",\"c\",\"\",\"d\",\"\",\"e\",\"\",\"f\",\"\",\"g\",\"\",\"h\",\"\"]}", .{});
    try std.testing.expectEqual(@as(usize, 8), (try parse(empty.object, &buf)).len);
    // a lone string is fine
    const one = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"stop_sequences\":\"END\"}", .{});
    const got1 = try parse(one.object, &buf);
    try std.testing.expectEqual(@as(usize, 1), got1.len);
    try std.testing.expectEqualStrings("END", got1[0]);
}

test "stop strings are held back across chunks and cut at the first match" {
    const a = std.testing.allocator;
    var f: StopFilter = .{ .stops = &.{ "END", "\n\nUser:" } };
    defer f.deinit(a);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var sent: std.ArrayList(u8) = .empty;
    defer sent.deinit(a);
    for ([_][]const u8{ "hello E", "N", "x and \n", "\nUs", "er: more" }) |chunk| {
        try f.push(a, chunk, &out);
        try sent.appendSlice(a, out.items);
    }
    try std.testing.expectEqualStrings("hello ENx and ", sent.items);
    try std.testing.expectEqualStrings("\n\nUser:", f.hit.?);
    // no match: everything comes out, the held tail at the end
    var g: StopFilter = .{ .stops = &.{"STOP"} };
    defer g.deinit(a);
    sent.clearRetainingCapacity();
    for ([_][]const u8{ "abc ST", "x" }) |chunk| {
        try g.push(a, chunk, &out);
        try sent.appendSlice(a, out.items);
    }
    try sent.appendSlice(a, g.rest());
    try std.testing.expectEqualStrings("abc STx", sent.items);
}
