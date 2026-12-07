const std = @import("std");
const bpe = @import("../tok/bpe.zig");

/// `zinc tokenize --tokenizer FILE --text FILE`: the token ids, one line of JSON, for
/// comparing with the reference `tokenizers` library.
pub fn run(io: std.Io, arena: std.mem.Allocator, args: []const []const u8, out: *std.Io.Writer) !u8 {
    var tok_path: ?[]const u8 = null;
    var text_path: ?[]const u8 = null;
    var i: usize = 0;
    while (i + 1 < args.len) : (i += 2) {
        if (std.mem.eql(u8, args[i], "--tokenizer")) tok_path = args[i + 1] else if (std.mem.eql(u8, args[i], "--text")) text_path = args[i + 1] else return usage(out);
    }
    if (i != args.len or tok_path == null or text_path == null) return usage(out);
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
    try out.writeAll("usage: zinc tokenize --tokenizer tokenizer.json --text FILE\n");
    try out.flush();
    return 1;
}
