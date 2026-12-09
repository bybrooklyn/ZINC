//! A chat request's thinking budget (tok/think_level.zig: reasoning_effort, thinking_budget,
//! Anthropic budget_tokens, Responses reasoning.effort; else adaptive) for Session.think.
const std = @import("std");
const bpe = @import("../tok/bpe.zig");
const think_level = @import("../tok/think_level.zig");
const think_budget = @import("../engine/think_budget.zig");

/// Null when the prompt does not open a <think> or there is no request object. The
/// request's max_tokens still caps thinking and answer together.
pub fn budget(a: std.mem.Allocator, tok: *const bpe.Tokenizer, root: ?std.json.ObjectMap, thinking: bool) !?think_budget.Budget {
    if (!thinking) return null;
    const r = root orelse return null;
    const cap = think_level.budget(think_level.fromRequest(r), think_level.lastUser(r)) orelse 0;
    return think_budget.init(a, tok, cap, std.math.maxInt(usize));
}

test "a request's level becomes a budget; no thinking, no budget" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tok = try @import("../cli/chat/chat_test.zig").tinyTokenizer(arena.allocator());
    const v = try std.json.parseFromSlice(std.json.Value, a, "{\"reasoning_effort\":\"low\",\"messages\":[]}", .{});
    defer v.deinit();
    const b = (try budget(arena.allocator(), &tok, v.value.object, true)).?;
    try std.testing.expectEqual(@as(usize, think_level.low), b.limit);
    try std.testing.expectEqual(tok.special_to_id.get("</think>").?, b.end);
    try std.testing.expect(b.bridge.len > 0);
    try std.testing.expect((try budget(arena.allocator(), &tok, v.value.object, false)) == null);
}
