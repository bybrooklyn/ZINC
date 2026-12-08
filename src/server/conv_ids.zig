//! A stored reply keeps the token ids the model generated (`ids`, base64 u32 LE), so the
//! next prompt holds the reply exactly as the session does, not its text encoded again:
//! the turn after extends the session's state (and a saved one, docs/28) to the token.
const std = @import("std");
const cs = @import("conv_store.zig");
const Value = std.json.Value;

const b64 = std.base64.standard;

pub fn encode(a: std.mem.Allocator, ids: []const u32) ![]u8 {
    const bytes = std.mem.sliceAsBytes(ids);
    const out = try a.alloc(u8, b64.Encoder.calcSize(bytes.len));
    _ = b64.Encoder.encode(out, bytes);
    return out;
}

pub fn decode(a: std.mem.Allocator, s: []const u8) ?[]u32 {
    if (s.len == 0) return null;
    const n = b64.Decoder.calcSizeForSlice(s) catch return null;
    if (n % 4 != 0) return null;
    const ids = a.alloc(u32, n / 4) catch return null;
    b64.Decoder.decode(std.mem.sliceAsBytes(ids), s) catch return null;
    return ids;
}

pub const Marks = struct { think: u32, end_think: u32, im_end: u32 };

/// `ids` (a prompt from the template) with each assistant message's body replaced by its
/// stored ids: from after `<think>` (or after `</think>` when it was generated with
/// thinking off: `ids_after: "end_think"`) up to its `<|im_end|>`. Assistant turns are the
/// only places with `<think>` (data never encodes to control tokens), in message order.
pub fn splice(a: std.mem.Allocator, ids: []const u32, msgs: []const Value, m: Marks) ![]const u32 {
    var out: std.ArrayList(u32) = .empty;
    var cur: usize = 0; // copied up to here
    var at: usize = 0; // searched up to here
    for (msgs) |msg| {
        if (!std.mem.eql(u8, cs.str(msg.object, "role") orelse "", "assistant")) continue;
        // its tool steps are an assistant turn of their own before it (conv_tools.writeSteps)
        if (msg.object.get("tools")) |st| if (st == .array and st.array.items.len > 0) {
            const q = std.mem.indexOfScalarPos(u32, ids, at, m.think) orelse break;
            at = std.mem.indexOfScalarPos(u32, ids, q + 1, m.im_end) orelse break;
        };
        const p = std.mem.indexOfScalarPos(u32, ids, at, m.think) orelse break;
        var start = p + 1;
        const end = std.mem.indexOfScalarPos(u32, ids, start, m.im_end) orelse break;
        at = end;
        const gen = decode(a, cs.str(msg.object, "ids") orelse "") orelse continue;
        if (std.mem.eql(u8, cs.str(msg.object, "ids_after") orelse "", "end_think")) {
            start = 1 + (std.mem.indexOfScalarPos(u32, ids[0..end], start, m.end_think) orelse continue);
        }
        try out.appendSlice(a, ids[cur..start]);
        try out.appendSlice(a, gen);
        cur = end;
    }
    try out.appendSlice(a, ids[cur..]);
    return out.items;
}

test "splice puts the generated ids in place of the re-encoded reply" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const m: Marks = .{ .think = 90, .end_think = 91, .im_end = 92 };
    // sys, user, assistant <think> r </think> text <im_end>, user, open assistant <think>
    const ids = [_]u32{ 1, 92, 2, 3, 92, 4, 90, 5, 91, 6, 7, 92, 8, 92, 4, 90 };
    var with = try cs.message(a, "a", "assistant", "x");
    try with.object.put(a, "ids", .{ .string = try encode(a, &.{ 50, 91, 51, 52, 53 }) });
    var msgs = [_]Value{ try cs.message(a, "u", "user", "q"), with, try cs.message(a, "u2", "user", "q2") };
    try std.testing.expectEqualSlices(u32, &.{ 1, 92, 2, 3, 92, 4, 90, 50, 91, 51, 52, 53, 92, 8, 92, 4, 90 }, try splice(a, &ids, &msgs, m));
    // generated with thinking off: the ids follow </think>
    try msgs[1].object.put(a, "ids_after", .{ .string = "end_think" });
    try msgs[1].object.put(a, "ids", .{ .string = try encode(a, &.{ 60, 61 }) });
    try std.testing.expectEqualSlices(u32, &.{ 1, 92, 2, 3, 92, 4, 90, 5, 91, 60, 61, 92, 8, 92, 4, 90 }, try splice(a, &ids, &msgs, m));
    // no ids: the template's tokens stay
    _ = msgs[1].object.orderedRemove("ids");
    try std.testing.expectEqualSlices(u32, &ids, try splice(a, &ids, &msgs, m));
}
