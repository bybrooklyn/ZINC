const std = @import("std");
const bpe = @import("../tok/bpe.zig");

/// `zn tokenize --tokenizer FILE --text FILE`: the token ids, one line of JSON, for
/// comparing with the reference `tokenizers` library.
pub fn run(io: std.Io, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var tok_path: ?[]const u8 = null;
    var text_path: ?[]const u8 = null;
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        if (std.mem.eql(u8, args[i], "--tokenizer")) tok_path = args[i + 1] else if (std.mem.eql(u8, args[i], "--text")) text_path = args[i + 1] else return badFlag(out, args[i]);
    }
    if (i != args.len) return badFlag(out, args[i]);
    if (tok_path == null or text_path == null) return usage(out);
    const cwd = std.Io.Dir.cwd();
    const tj = try cwd.readFileAlloc(io, tok_path.?, arena, .limited(256 << 20));
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tj);
    const text = try cwd.readFileAlloc(io, text_path.?, arena, .limited(64 << 20));
    const ids = try tok.encode(arena, text);
    try out.writeAll("[");
    for (ids, 0..) |id, k| try out.print("{s}{d}", .{ if (k == 0) "" else ",", id });
    try out.writeAll("]\n");
    try out.flush();
    return 0;
}

fn usage(out: *std.Io.Writer) !u8 {
    try out.writeAll("usage: zn tokenize --tokenizer tokenizer.json --text FILE\n");
    try out.flush();
    return 1;
}

fn badFlag(out: *std.Io.Writer, flag: []const u8) !u8 {
    return @import("cli_io.zig").badFlag(out, "tokenize", flag, "usage: zn tokenize --tokenizer tokenizer.json --text FILE\n");
}

test "tokenize: an unknown flag names the flag, shows usage, exits nonzero" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try std.testing.expectEqual(@as(u8, 1), try run(std.testing.io, std.testing.allocator, &.{"--bogus"}, &out.writer));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "zn tokenize: unknown flag '--bogus'\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "usage: zn tokenize ") != null);
}
