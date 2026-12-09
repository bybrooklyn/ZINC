//! Offline coherence check: N prompts against a running `zn serve`, reporting the
//! repetition rate (repeated 4-gram spans), restatement rate (same paragraph 3+
//! times) and mean length, so sampling defaults can be A/B'd on the real model.
//! Run: zig build run-coherence -- <port> [prompts-file] [settings-json]
//! e.g. zig build run-coherence -- 8080 "" '{"presence_penalty":1.5}'
const std = @import("std");
const hc = @import("../src/cli/hclient.zig");
const guard = @import("../src/tok/repeat_guard.zig");

const default_prompts = [_][]const u8{
    "Explain how photosynthesis works.",
    "Write a short paragraph about the history of the bicycle.",
    "Describe how a refrigerator cools food.",
    "Give three tips for better sleep.",
    "Summarize why the sky is blue.",
};

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = init.minimal.args;
    var port: u16 = 8080;
    var prompts_file: ?[]const u8 = null;
    var settings: []const u8 = "{}";
    if (args.len > 1) port = std.fmt.parseInt(u16, args[1], 10) catch 8080;
    if (args.len > 2 and args[2].len > 0) prompts_file = args[2];
    if (args.len > 3) settings = args[3];

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    var prompts: std.ArrayList([]const u8) = .empty;
    if (prompts_file) |path| {
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
        var it = std.mem.splitScalar(u8, raw, '\n');
        while (it.next()) |line| {
            const t = std.mem.trim(u8, line, " \t\r");
            if (t.len > 0) try prompts.append(a, t);
        }
    } else for (default_prompts) |p| try prompts.append(a, p);

    var rep = 0;
    var restate = 0;
    var total_len: usize = 0;
    for (prompts.items) |prompt| {
        var req_arena = std.heap.ArenaAllocator.init(a);
        defer req_arena.deinit();
        const ra = req_arena.allocator();
        const body = try std.fmt.allocPrint(ra, "{{\"stream\":false,\"max_tokens\":512,{s},\"messages\":[{{\"role\":\"user\",\"content\":\"{s}\"}}]}}", .{ if (settings.len > 2) settings[1 .. settings.len - 1] else "", prompt });
        const resp = hc.fetch(ra, "POST", port, "/v1/chat/completions", null, body, 120) catch continue;
        const text = contentOf(resp.body);
        total_len += text.len;
        if (repeated4(text)) rep += 1;
        if (guard.restatedParagraph(text)) restate += 1;
        std.debug.print("{d} bytes, rep4={} restated={}\n", .{ text.len, repeated4(text), guard.restatedParagraph(text) });
    }
    const n = @max(prompts.items.len, 1);
    std.debug.print("coherence: {d} prompts, repetition rate {d:.2}, restatement rate {d:.2}, mean length {d} bytes\n", .{
        prompts.items.len,
        @as(f64, @floatFromInt(rep)) / @as(f64, @floatFromInt(n)),
        @as(f64, @floatFromInt(restate)) / @as(f64, @floatFromInt(n)),
        total_len / n,
    });
}

fn repeated4(text: []const u8) bool {
    if (text.len < 16) return false;
    var seen = std.AutoHashMapUnmanaged(u64, void).empty;
    defer seen.deinit(std.heap.page_allocator);
    var i: usize = 0;
    while (i + 4 <= text.len) : (i += 1) {
        const h = std.hash.Wyhash.hash(0, text[i..][0..4]);
        if (seen.get(h)) |_| return true;
        seen.put(std.heap.page_allocator, h, {}) catch return false;
    }
    return false;
}

fn contentOf(body: []const u8) []const u8 {
    const v = std.json.parseFromSliceLeaky(std.json.Value, std.heap.page_allocator, body, .{}) catch return "";
    if (v != .object) return "";
    const ch = v.object.get("choices") orelse return "";
    if (ch != .array or ch.array.items.len == 0) return "";
    const m = ch.array.items[0].object.get("message") orelse return "";
    if (m != .object) return "";
    const c = m.object.get("content") orelse return "";
    return if (c == .string) c.string else "";
}

test "repeated4-gram detection" {
    try std.testing.expect(repeated4("abcd abcd abcd"));
    try std.testing.expect(!repeated4("abcdefghijklmnop"));
}
