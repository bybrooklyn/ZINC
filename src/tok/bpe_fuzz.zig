const std = @import("std");
const fuzz = @import("../fuzz.zig");
const bpe = @import("bpe.zig");

const tok_seeds = [_][]const u8{
    \\{"added_tokens":[{"id":7,"content":"<|im_end|>","special":true}],
    \\ "model":{"type":"BPE","vocab":{"h":0,"i":1,"Ġ":2,"g":3,"o":4,"Ċ":5,"Ġgo":6},
    \\ "merges":["Ġ g","Ġg o"]}}
    ,
    \\{"added_tokens":[{"id":1,"content":"<x>"},{"id":2,"content":"c"},{"id":4,"content":"<y>"}],
    \\ "model":{"vocab":{"a":0,"b":1,"c":2,"d":3,"e":3},"merges":["a b"]}}
};

fn loadOne(_: void, a: std.mem.Allocator, in: []const u8) !void {
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(a, in);
    defer tok.deinit();
    const ids = try tok.encode(a, "hi go\n<|im_end|> abc");
    defer a.free(ids);
    const text = try tok.decode(a, ids);
    a.free(text);
}

test "tokenizer.json of the wrong shape or with wild ids is an error, not a panic" {
    const bad = [_][]const u8{
        "{}",                                                       "{\"model\":[]}",
        "{\"model\":{\"vocab\":[]}}",                               "{\"model\":{\"vocab\":{\"a\":-1}}}",
        "{\"model\":{\"vocab\":{\"a\":\"0\"}}}",                    "{\"model\":{\"vocab\":{\"a\":9223372036854775807}}}",
        "{\"model\":{\"vocab\":{\"a\":4194304}}}",                  "{\"model\":{\"vocab\":{},\"merges\":{}}}",
        "{\"model\":{\"vocab\":{},\"merges\":[1]}}",                "{\"model\":{\"vocab\":{}},\"added_tokens\":[1]}",
        "{\"model\":{\"vocab\":{}},\"added_tokens\":[{\"id\":1}]}", "{\"model\":{\"vocab\":{}},\"added_tokens\":[{\"content\":\"x\"}]}",
    };
    for (bad) |j| try std.testing.expectError(error.InvalidTokenizerJson, bpe.Tokenizer.loadHuggingFaceJson(std.testing.allocator, j));
}

test "fuzz: tokenizer.json loading" {
    try fuzz.run("tokenizer_json", &tok_seeds, .{ .json = true }, {}, loadOne);
}

fn encodeOne(tok: *const bpe.Tokenizer, a: std.mem.Allocator, in: []const u8) !void {
    const ids = try tok.encode(a, in);
    defer a.free(ids);
    const text = try tok.decode(a, ids);
    defer a.free(text);
    const ascii = try tok.encodeAscii(a, in);
    a.free(ascii);
}

test "fuzz: BPE encode and decode" {
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(std.testing.allocator, tok_seeds[0]);
    defer tok.deinit();
    const seeds = [_][]const u8{ "hi go\n<|im_end|>", "h\xffi <|im_end|><|im_end", "\u{1F600} go go go", "" };
    try fuzz.run("bpe_encode", &seeds, .{}, &tok, encodeOne);
}
