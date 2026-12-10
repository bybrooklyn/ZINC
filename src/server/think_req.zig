//! A chat request's thinking budget (tok/think_level.zig) for Session.think.
//! API turns honour the client's explicit ask; Zinc Auto (judged on the user's
//! typed words) only when the turn opts in (turn_mode.features). Harness turns
//! always may (their settings name no level, so Auto is their default).
const std = @import("std");
const bpe = @import("../tok/bpe.zig");
const think_level = @import("../tok/think_level.zig");
const think_budget = @import("../engine/think_budget.zig");
const turn_mode = @import("turn_mode.zig");

/// Null when the prompt does not open a <think> or there is no request object. The
/// request's max_tokens still caps thinking and answer together.
pub fn budget(a: std.mem.Allocator, tok: *const bpe.Tokenizer, root: ?std.json.ObjectMap, thinking: bool) !?think_budget.Budget {
    return budgetFor(a, tok, root, thinking, .{ .mode = .harness });
}

pub fn budgetFor(a: std.mem.Allocator, tok: *const bpe.Tokenizer, root: ?std.json.ObjectMap, thinking: bool, turn: turn_mode.Turn) !?think_budget.Budget {
    if (!thinking) return null;
    const r = root orelse return null;
    const allow_auto = turn_mode.features(turn).auto_thinking;
    const msg = try think_level.typedUser(a, r);
    const cap = think_level.budgetFor(r, msg, allow_auto) orelse 0;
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

test "API turns honour the client's budget; Auto only on the X-Zinc-Think opt-in" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const tok = try @import("../cli/chat/chat_test.zig").tinyTokenizer(aa);
    const explicit = try std.json.parseFromSlice(std.json.Value, a, "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":16000},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .{});
    defer explicit.deinit();
    try std.testing.expectEqual(@as(usize, 16000), (try budgetFor(aa, &tok, explicit.value.object, true, .{ .mode = .api })).?.limit);
    const noask = try std.json.parseFromSlice(std.json.Value, a, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", .{});
    defer noask.deinit();
    try std.testing.expectEqual(@as(usize, think_level.high), (try budgetFor(aa, &tok, noask.value.object, true, .{ .mode = .api })).?.limit);
    try std.testing.expectEqual(@as(usize, think_level.low), (try budgetFor(aa, &tok, noask.value.object, true, .{ .mode = .api, .think_auto = true })).?.limit);
    try std.testing.expectEqual(@as(usize, think_level.low), (try budget(aa, &tok, noask.value.object, true)).?.limit); // harness default
}

test "Auto judges the typed words: a tool_result turn looks back, a reminder is stripped" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const tok = try @import("../cli/chat/chat_test.zig").tinyTokenizer(aa);
    const cc = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"<system-reminder>ctx</system-reminder>write a game in rust\"}]},{\"role\":\"assistant\",\"content\":\"ok\"},{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":\"body\"}]}]}";
    const v = try std.json.parseFromSlice(std.json.Value, a, cc, .{});
    defer v.deinit();
    // lastUser would see the tool_result turn (no text); typedUser judges the typed ask
    try std.testing.expectEqual(@as(usize, 0), think_level.lastUser(v.value.object).len);
    try std.testing.expectEqualStrings("write a game in rust", try think_level.typedUser(aa, v.value.object));
    try std.testing.expectEqual(@as(usize, think_level.high / 2), (try budget(aa, &tok, v.value.object, true)).?.limit);
}
