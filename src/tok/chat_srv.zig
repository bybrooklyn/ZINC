//! Anthropic server-tool blocks (web search, web fetch) in a request's history, as the
//! call and the tool turn the model saw. Our results carry that text in
//! `encrypted_content` (`zinc:` + base64), so it comes back verbatim.
const std = @import("std");
const Value = std.json.Value;
const Obj = std.json.ObjectMap;

pub const tag = "zinc:";
const b64 = std.base64.standard;

/// The opaque `encrypted_content` for a result the model saw as `text`.
pub fn seal(a: std.mem.Allocator, text: []const u8) ![]const u8 {
    const out = try a.alloc(u8, tag.len + b64.Encoder.calcSize(text.len));
    @memcpy(out[0..tag.len], tag);
    _ = b64.Encoder.encode(out[tag.len..], text);
    return out;
}

fn unseal(a: std.mem.Allocator, s: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, s, tag)) return null;
    const body = s[tag.len..];
    const n = b64.Decoder.calcSizeForSlice(body) catch return null;
    const out = a.alloc(u8, n) catch return null;
    b64.Decoder.decode(out, body) catch return null;
    return out;
}

/// The name the model knows a client-facing server tool by, and back.
pub fn modelName(name: []const u8) []const u8 {
    return if (std.mem.eql(u8, name, "web_fetch")) "fetch_url" else name;
}
pub fn clientName(name: []const u8) []const u8 {
    return if (std.mem.eql(u8, name, "fetch_url")) "web_fetch" else name;
}

/// web_search_tool_result / web_fetch_tool_result blocks.
pub fn isResult(kind: []const u8) bool {
    return std.mem.eql(u8, kind, "web_search_tool_result") or std.mem.eql(u8, kind, "web_fetch_tool_result");
}

fn str(o: Obj, key: []const u8) ?[]const u8 {
    const v = o.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

/// The text of a result block: ours as sealed, else titles and URLs (or the fetched text).
pub fn resultText(a: std.mem.Allocator, b: Obj) ![]const u8 {
    const c = b.get("content") orelse return "";
    var out: std.ArrayList(u8) = .empty;
    switch (c) {
        .array => |items| for (items.items, 1..) |it, n| {
            if (it != .object) continue;
            if (n == 1) if (unseal(a, str(it.object, "encrypted_content") orelse "")) |t| return t;
            try out.print(a, "[{d}] {s}\n{s}\n\n", .{ n, str(it.object, "title") orelse "", str(it.object, "url") orelse "" });
        },
        .object => |o| {
            if (str(o, "error_code")) |e| return std.fmt.allocPrint(a, "error: {s}", .{e});
            const doc = o.get("content") orelse return str(o, "url") orelse "";
            const src = if (doc == .object) doc.object.get("source") orelse return "" else return "";
            if (src == .object and std.mem.eql(u8, str(src.object, "type") orelse "", "text")) return str(src.object, "data") orelse "";
            return std.fmt.allocPrint(a, "[a document from {s}]", .{str(o, "url") orelse "?"});
        },
        else => {},
    }
    return out.items;
}

test "a sealed result comes back as the text; others as titles and URLs" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sealed = try seal(a, "[1] Zig\nhttps://ziglang.org/\nfast\n\n");
    const mine = try std.fmt.allocPrint(a, "{{\"content\":[{{\"type\":\"web_search_result\",\"url\":\"u\",\"title\":\"t\",\"encrypted_content\":\"{s}\"}}]}}", .{sealed});
    const v = try std.json.parseFromSliceLeaky(Value, a, mine, .{});
    try std.testing.expectEqualStrings("[1] Zig\nhttps://ziglang.org/\nfast\n\n", try resultText(a, v.object));
    const theirs = try std.json.parseFromSliceLeaky(Value, a, "{\"content\":[{\"url\":\"https://a\",\"title\":\"A\",\"encrypted_content\":\"Eqg\"}]}", .{});
    try std.testing.expectEqualStrings("[1] A\nhttps://a\n\n", try resultText(a, theirs.object));
    const err = try std.json.parseFromSliceLeaky(Value, a, "{\"content\":{\"type\":\"web_search_tool_result_error\",\"error_code\":\"max_uses_exceeded\"}}", .{});
    try std.testing.expectEqualStrings("error: max_uses_exceeded", try resultText(a, err.object));
    const fetch = try std.json.parseFromSliceLeaky(Value, a, "{\"content\":{\"type\":\"web_fetch_result\",\"url\":\"u\",\"content\":{\"type\":\"document\",\"source\":{\"type\":\"text\",\"data\":\"page\"}}}}", .{});
    try std.testing.expectEqualStrings("page", try resultText(a, fetch.object));
}
