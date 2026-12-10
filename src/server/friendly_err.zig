//! Friendly message text for known failures (the caller keeps the OpenAI/Anthropic
//! envelope, status and code). One line, with the fix. ctx budgets are filled by the
//! helpers that know prompt/limit; the plain ones need no numbers.
const std = @import("std");

/// "no model loaded yet: start one with `zn serve --model <checkpoint dir>`"
pub const no_model = "no model loaded yet: start one with `zn serve --model <checkpoint dir>` (or `zn setup` to download the model)";

/// OOM: "not enough memory for this request: free RAM (close other apps) or ask for fewer tokens, or restart the server with --lite"
pub const oom = "not enough memory for this request: free some RAM (close other apps), or start the server with --lite (a smaller footprint)";

/// KV did not fit, with the fit count when known: "KV cache does not fit in free RAM (about N tokens fit): free RAM, /clear, or --kv-nvfp4-after".
pub fn kvRefused(out: *std.Io.Writer, fits: ?usize) !void {
    if (fits) |n| try out.print("the KV cache for this conversation does not fit in free RAM (about {d} tokens fit): free some RAM, start a new conversation (/clear in zn chat), or restart the server with --kv-nvfp4-after to allow 4-bit KV sooner\n", .{n}) else try out.writeAll("the KV cache for this conversation does not fit in free RAM: free some RAM, start a new conversation (/clear in zn chat), or restart the server with --kv-nvfp4-after to allow 4-bit KV sooner\n");
}

/// The context the conversation needs vs the limit.
pub fn tooLong(out: *std.Io.Writer, need: usize, limit: usize) !void {
    try out.print("this conversation needs about {d} tokens but the limit is {d}: shorten it (/undo or /clear in zn chat; a new conversation in the API) or restart the server with a larger --ctx\n", .{ need, limit });
}

/// GPU fell back: "the GPU is unavailable, so this runs on the CPU (much slower): `zn doctor` shows the driver/VRAM problem"
pub const gpu_fallback = "the GPU is unavailable, so this runs on the CPU (much slower): run `zn doctor` to see the driver/VRAM problem and its fix";

test "each friendly message names its fix" {
    try std.testing.expect(std.mem.indexOf(u8, no_model, "zn serve --model") != null);
    try std.testing.expect(std.mem.indexOf(u8, oom, "--lite") != null);
    var aw: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw.deinit();
    try kvRefused(&aw.writer, 4096);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "4096 tokens fit") != null);
    aw.clearRetainingCapacity();
    try tooLong(&aw.writer, 9000, 8192);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "9000") != null and std.mem.indexOf(u8, aw.written(), "--ctx") != null);
    try std.testing.expect(std.mem.indexOf(u8, gpu_fallback, "zn doctor") != null);
}
