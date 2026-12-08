//! Request stop sequences: text is released only once it cannot be the start of a stop
//! string, and generation ends at the first match (the stop string itself is not sent).
const std = @import("std");
const Tokenizer = @import("../tok/bpe.zig").Tokenizer;

pub const max_stops = 8;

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

/// The stop strings of a request: OpenAI `stop` (string or array) or Anthropic `stop_sequences`.
pub fn parse(root: std.json.ObjectMap, buf: *[max_stops][]const u8) []const []const u8 {
    var n: usize = 0;
    for ([_][]const u8{ "stop", "stop_sequences" }) |key| {
        const v = root.get(key) orelse continue;
        switch (v) {
            .string => |s| if (n < max_stops and s.len > 0) {
                buf[n] = s;
                n += 1;
            },
            .array => |arr| for (arr.items) |item| {
                if (item == .string and item.string.len > 0 and n < max_stops) {
                    buf[n] = item.string;
                    n += 1;
                }
            },
            else => {},
        }
    }
    return buf[0..n];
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
