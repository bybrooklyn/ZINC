//! Friendly message text for known failures (the caller keeps the OpenAI/Anthropic
//! envelope, status and code). One line, with the fix. ctx budgets are filled by
//! the helpers that know prompt/limit; the plain ones need no numbers.
//! Harness-only wording (/clear, /undo, zn chat) lives in the `.harness` arms;
//! API turns (.api) never mention zn chat (item 6).
const std = @import("std");
const turn_mode = @import("turn_mode.zig");

pub const no_model = "no model loaded yet: start one with `zn serve --model <checkpoint dir>` (or `zn setup` to download the model)";

/// The no-model 503 body (handleRequest): the friendly text, envelope kept.
pub fn noModelBody(alloc: std.mem.Allocator) ![]u8 {
    return std.fmt.allocPrint(alloc, "{{\"error\":{{\"type\":\"model_not_loaded\",\"message\":\"{s}\"}}}}", .{no_model});
}

pub const oom = "not enough memory for this request: free some RAM (close other apps), or start the server with --lite (a smaller footprint)";

/// KV did not fit, with the fit count when known.
pub fn kvRefused(out: *std.Io.Writer, fits: ?usize, mode: turn_mode.Mode) !void {
    const harness = mode == .harness;
    if (fits) |n| {
        if (harness) try out.print("the KV cache for this conversation does not fit in free RAM (about {d} tokens fit): free some RAM, /undo or /clear, or restart the server with --kv-nvfp4-after to allow 4-bit KV sooner\n", .{n}) else try out.print("the KV cache for this conversation does not fit in free RAM (about {d} tokens fit): free some RAM, start a new conversation, or restart the server with --kv-nvfp4-after to allow 4-bit KV sooner\n", .{n});
    } else {
        if (harness) try out.writeAll("the KV cache for this conversation does not fit in free RAM: free some RAM, /undo or /clear, or restart the server with --kv-nvfp4-after to allow 4-bit KV sooner\n") else try out.writeAll("the KV cache for this conversation does not fit in free RAM: free some RAM, start a new conversation, or restart the server with --kv-nvfp4-after to allow 4-bit KV sooner\n");
    }
}

/// The context the conversation needs vs the limit.
pub fn tooLong(out: *std.Io.Writer, need: usize, limit: usize, mode: turn_mode.Mode) !void {
    if (mode == .harness) {
        try out.print("this conversation needs about {d} tokens but the limit is {d}: shorten it (/undo or /clear in zn chat) or restart the server with a larger --ctx\n", .{ need, limit });
    } else {
        try out.print("this conversation is longer than the context limit: shorten it (a new conversation) or restart the server with a larger --ctx\n", .{});
    }
}

/// Static too-long text for callers that know only the mode (no token counts).
pub fn tooLongText(mode: turn_mode.Mode) []const u8 {
    return if (mode == .harness)
        "this conversation is longer than the context limit: shorten it (/undo or /clear in zn chat) or restart the server with a larger --ctx"
    else
        "this conversation is longer than the context limit: shorten it (a new conversation) or restart the server with a larger --ctx";
}

/// Static KV-refusal text for `buf` (fit count when known; mode-aware wording).
pub fn kvRefusedText(fit: ?usize, mode: turn_mode.Mode, buf: []u8) []const u8 {
    var w = std.Io.Writer.fixed(buf);
    kvRefused(&w, fit, mode) catch return "context too large for available memory";
    return std.mem.trimEnd(u8, w.buffered(), "\n");
}

pub const gpu_fallback = "the GPU is unavailable, so this runs on the CPU (much slower): run `zn doctor` to see the driver/VRAM problem and its fix";

test "each friendly message names its fix; API wording never mentions zn chat" {
    try std.testing.expect(std.mem.indexOf(u8, no_model, "zn serve --model") != null);
    try std.testing.expect(std.mem.indexOf(u8, oom, "--lite") != null);
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try kvRefused(&aw.writer, 4096, .api);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "4096 tokens fit") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "zn chat") == null and std.mem.indexOf(u8, aw.written(), "/undo") == null);
    aw.clearRetainingCapacity();
    try kvRefused(&aw.writer, 4096, .harness);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "/undo") != null);
    aw.clearRetainingCapacity();
    try tooLong(&aw.writer, 9000, 8192, .api);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "zn chat") == null and std.mem.indexOf(u8, aw.written(), "/undo") == null);
    aw.clearRetainingCapacity();
    try tooLong(&aw.writer, 9000, 8192, .harness);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "9000") != null and std.mem.indexOf(u8, aw.written(), "--ctx") != null and std.mem.indexOf(u8, aw.written(), "/undo") != null);
    try std.testing.expect(std.mem.indexOf(u8, gpu_fallback, "zn doctor") != null);
}
