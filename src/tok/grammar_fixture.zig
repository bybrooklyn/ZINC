//! A tokenizer for the tiny model's 320 rows that can spell JSON and tool calls: printable
//! ASCII and "\n" as single tokens, some words built up by merges, the chat specials. Id 7
//! is the tiny model's EOS, so it is <|endoftext|>.
const std = @import("std");
const bpe = @import("bpe.zig");
const pyjson = @import("pyjson.zig");

const words = [_][]const u8{ "function", "parameter", "path", "read_file", "limit", "true", "false", "null", "name", "ok" };
const specials = [_][]const u8{ "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>" };

pub fn tokenizer(gpa: std.mem.Allocator) !bpe.Tokenizer {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var vocab: std.ArrayList([]const u8) = .empty;
    for (0x20..0x7f) |c| try vocab.append(a, try a.dupe(u8, &.{@intCast(c)}));
    try vocab.append(a, "\n");
    try vocab.insert(a, 7, "<|endoftext|>");
    var merges: std.ArrayList(u8) = .empty;
    for (words) |w| for (2..w.len + 1) |k| {
        if (!has(vocab.items, w[0..k])) try vocab.append(a, w[0..k]);
        if (merges.items.len > 0) try merges.append(a, ',');
        try pyjson.string(a, &merges, try std.fmt.allocPrint(a, "{s} {s}", .{ w[0 .. k - 1], w[k - 1 .. k] }));
    };
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"added_tokens\":[{\"id\":7,\"content\":\"<|endoftext|>\",\"special\":true}");
    for (specials, 0..) |s, i| try out.print(a, ",{{\"id\":{d},\"content\":\"{s}\",\"special\":true}}", .{ vocab.items.len + i, s });
    try out.appendSlice(a, "],\"model\":{\"type\":\"BPE\",\"vocab\":{");
    for (vocab.items, 0..) |t, i| {
        if (i > 0) try out.append(a, ',');
        try pyjson.string(a, &out, if (i == 7) "<|endoftext|>" else t);
        try out.print(a, ":{d}", .{i});
    }
    for (specials, 0..) |s, i| try out.print(a, ",\"{s}\":{d}", .{ s, vocab.items.len + i });
    try out.appendSlice(a, "},\"merges\":[");
    try out.appendSlice(a, merges.items);
    try out.appendSlice(a, "]}}");
    std.debug.assert(vocab.items.len + specials.len <= 320);
    return bpe.Tokenizer.loadHuggingFaceJson(gpa, out.items);
}

fn has(list: []const []const u8, s: []const u8) bool {
    for (list) |x| if (std.mem.eql(u8, x, s)) return true;
    return false;
}

test "the fixture spells a tool call and round-trips it" {
    var tok = try tokenizer(std.testing.allocator);
    defer tok.deinit();
    const text = "<tool_call>\n<function=read_file>\n<parameter=path>\nnull\n</parameter>\n</function>\n</tool_call><|im_end|>";
    const ids = try tok.encode(std.testing.allocator, text);
    defer std.testing.allocator.free(ids);
    const back = try tok.decode(std.testing.allocator, ids);
    defer std.testing.allocator.free(back);
    try std.testing.expectEqualStrings(text, back);
    try std.testing.expect(ids.len < text.len - 30); // words and specials are single tokens
    for (ids) |id| try std.testing.expect(id < 320 and id != 7);
}
