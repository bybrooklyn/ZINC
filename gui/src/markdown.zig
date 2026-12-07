const std = @import("std");

pub const Block = struct {
    kind: enum { paragraph, heading, bullet, numbered, code },
    text: []const u8,
    marker: []const u8 = "",
};

pub const Blocks = struct {
    rest: []const u8,

    fn line(text: []const u8) []const u8 {
        return text[0 .. std.mem.indexOfScalar(u8, text, '\n') orelse text.len];
    }

    fn classify(raw: []const u8) Block {
        const text = std.mem.trim(u8, raw, " \t\r");
        const hashes = text.len - std.mem.trimStart(u8, text, "#").len;
        if (hashes > 0 and hashes <= 6 and hashes < text.len and text[hashes] == ' ') {
            return .{ .kind = .heading, .text = text[hashes + 1 ..], .marker = text[0..hashes] };
        }
        if (text.len >= 2 and text[1] == ' ' and std.mem.indexOfScalar(u8, "-*+", text[0]) != null) {
            return .{ .kind = .bullet, .text = text[2..] };
        }
        const digits = text.len - std.mem.trimStart(u8, text, "0123456789").len;
        if (digits > 0 and digits + 2 <= text.len and std.mem.eql(u8, text[digits..][0..2], ". ")) {
            return .{ .kind = .numbered, .text = text[digits + 2 ..], .marker = text[0 .. digits + 1] };
        }
        if (std.mem.startsWith(u8, text, "```")) return .{ .kind = .code, .text = "" };
        return .{ .kind = .paragraph, .text = text };
    }

    fn consume(self: *Blocks) []const u8 {
        const raw = line(self.rest);
        self.rest = self.rest[@min(raw.len + 1, self.rest.len)..];
        return raw;
    }

    pub fn next(self: *Blocks) ?Block {
        while (self.rest.len != 0) {
            const start = self.rest;
            var block = classify(self.consume());
            switch (block.kind) {
                .code => {
                    const code = self.rest;
                    const opening = std.mem.trimStart(u8, line(start), " \t");
                    const fence_len = opening.len - std.mem.trimStart(u8, opening, "`").len;
                    while (self.rest.len != 0) {
                        const remaining = self.rest;
                        const raw = std.mem.trim(u8, self.consume(), " \t\r");
                        if (raw.len >= fence_len and std.mem.trim(u8, raw, "`").len == 0) {
                            block.text = code[0 .. code.len - remaining.len];
                            return block;
                        }
                    }
                    block.text = code;
                },
                .paragraph => {
                    if (block.text.len == 0) continue;
                    while (self.rest.len != 0) {
                        const next_line = classify(line(self.rest));
                        if (next_line.kind != .paragraph or next_line.text.len == 0) break;
                        _ = self.consume();
                    }
                    block.text = std.mem.trim(u8, start[0 .. start.len - self.rest.len], " \t\r\n");
                },
                else => {},
            }
            return block;
        }
        return null;
    }
};

pub const Inline = struct {
    kind: enum { text, bold, code },
    text: []const u8,
};

pub const Inlines = struct {
    rest: []const u8,

    pub fn next(self: *Inlines) ?Inline {
        if (self.rest.len == 0) return null;
        const text = self.rest;
        for (text, 0..) |byte, index| {
            const suffix = text[index..];
            const delim = if (byte == '`') "`" else if (std.mem.startsWith(u8, suffix, "**")) "**" else if (std.mem.startsWith(u8, suffix, "__")) "__" else continue;
            const body = suffix[delim.len..];
            const end = std.mem.indexOf(u8, body, delim) orelse continue;
            if (end == 0) continue;
            if (index != 0) {
                self.rest = suffix;
                return .{ .kind = .text, .text = text[0..index] };
            }
            self.rest = body[end + delim.len ..];
            return .{ .kind = if (byte == '`') .code else .bold, .text = body[0..end] };
        }
        self.rest = "";
        return .{ .kind = .text, .text = text };
    }
};

test "markdown blocks preserve paragraphs, headings, list markers and code" {
    var blocks: Blocks = .{ .rest = "\n## Heading\r\n\nFirst line\nsecond line\n\n- Item\n12. Next\n```zig\n  const n = 1;\n```\n" };
    try std.testing.expectEqualDeep(Block{ .kind = .heading, .text = "Heading", .marker = "##" }, blocks.next().?);
    try std.testing.expectEqualStrings("First line\nsecond line", blocks.next().?.text);
    try std.testing.expectEqualDeep(Block{ .kind = .bullet, .text = "Item" }, blocks.next().?);
    try std.testing.expectEqualDeep(Block{ .kind = .numbered, .text = "Next", .marker = "12." }, blocks.next().?);
    try std.testing.expectEqualDeep(Block{ .kind = .code, .text = "  const n = 1;\n" }, blocks.next().?);
    try std.testing.expectEqual(null, blocks.next());
    blocks.rest = "````\n```\n";
    try std.testing.expectEqualStrings("```\n", blocks.next().?.text);
}

test "inline markdown styles and unfinished markers" {
    var items: Inlines = .{ .rest = "Use **bold** and `a**b` or __strong__. **open" };
    for ([_]Inline{
        .{ .kind = .text, .text = "Use " },
        .{ .kind = .bold, .text = "bold" },
        .{ .kind = .text, .text = " and " },
        .{ .kind = .code, .text = "a**b" },
        .{ .kind = .text, .text = " or " },
        .{ .kind = .bold, .text = "strong" },
        .{ .kind = .text, .text = ". **open" },
    }) |expected| try std.testing.expectEqualDeep(expected, items.next().?);
    try std.testing.expectEqual(null, items.next());
}
