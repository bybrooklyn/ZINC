//! OpenAI Responses API output (Codex): the model's thinking, text and tool calls as
//! output items, streamed as Responses events or returned as one response object.
const std = @import("std");
const stream_decoder = @import("../tok/stream_decoder.zig");
const tool_call = @import("tool_call.zig");
const resp_req = @import("../tok/chat_resp.zig");
const Value = std.json.Value;

pub const Usage = struct { input: usize = 0, cached: usize = 0, output: usize = 0, truncated: bool = false };

/// Turns decoder events into output items; with a sink, also writes each event as SSE.
pub fn Emitter(comptime Sink: type) type {
    return struct {
        const Self = @This();
        alloc: std.mem.Allocator,
        sink: ?Sink,
        tools: ?Value,
        namespaces: []const []const u8 = &.{}, // flattened as ns__tool; split back on output
        id: u64,
        model: []const u8,
        seq: usize = 0,
        items: std.ArrayList(u8) = .empty, // finished items, comma-separated JSON
        n_items: usize = 0,
        open: enum { none, reasoning, message } = .none,
        text: std.ArrayList(u8) = .empty,
        calls: usize = 0,
        truncated: bool = false, // hit max_output_tokens: status "incomplete"

        pub fn deinit(self: *Self) void {
            self.items.deinit(self.alloc);
            self.text.deinit(self.alloc);
        }

        fn emit(self: *Self, kind: []const u8, body: []const u8) !void {
            const s = self.sink orelse return;
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(self.alloc);
            try buf.print(self.alloc, "event: {s}\ndata: {{\"type\":\"{s}\",\"sequence_number\":{d},{s}}}\n\n", .{ kind, kind, self.seq, body });
            self.seq += 1;
            try s.write(buf.items);
        }

        fn itemId(self: *Self, buf: []u8, prefix: []const u8) []const u8 {
            return std.fmt.bufPrint(buf, "{s}_{x}_{d}", .{ prefix, self.id, self.n_items }) catch unreachable;
        }

        /// A JSON string (Stringify writes invalid UTF-8 as a number array: U+FFFD instead).
        fn esc(self: *Self, s: []const u8) ![]u8 {
            if (std.unicode.utf8ValidateSlice(s)) return std.json.Stringify.valueAlloc(self.alloc, s, .{});
            var out: std.ArrayList(u8) = .empty;
            defer out.deinit(self.alloc);
            var i: usize = 0;
            while (i < s.len) {
                const n = std.unicode.utf8ByteSequenceLength(s[i]) catch 0;
                if (n > 0 and i + n <= s.len and std.unicode.utf8ValidateSlice(s[i..][0..n])) {
                    try out.appendSlice(self.alloc, s[i..][0..n]);
                    i += n;
                } else {
                    try out.appendSlice(self.alloc, "\u{fffd}");
                    i += 1;
                }
            }
            return std.json.Stringify.valueAlloc(self.alloc, out.items, .{});
        }

        fn start(self: *Self, kind: @TypeOf(self.open)) !void {
            if (self.open == kind) return;
            try self.close();
            self.open = kind;
            self.text.clearRetainingCapacity();
            var ib: [64]u8 = undefined;
            const id = self.itemId(&ib, if (kind == .reasoning) "rs" else "msg");
            var b: std.ArrayList(u8) = .empty;
            defer b.deinit(self.alloc);
            if (kind == .reasoning) {
                try b.print(self.alloc, "\"output_index\":{d},\"item\":{{\"type\":\"reasoning\",\"id\":\"{s}\",\"summary\":[]}}", .{ self.n_items, id });
                try self.emit("response.output_item.added", b.items);
                b.clearRetainingCapacity();
                try b.print(self.alloc, "\"item_id\":\"{s}\",\"output_index\":{d},\"summary_index\":0,\"part\":{{\"type\":\"summary_text\",\"text\":\"\"}}", .{ id, self.n_items });
                try self.emit("response.reasoning_summary_part.added", b.items);
            } else {
                try b.print(self.alloc, "\"output_index\":{d},\"item\":{{\"type\":\"message\",\"id\":\"{s}\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[]}}", .{ self.n_items, id });
                try self.emit("response.output_item.added", b.items);
                b.clearRetainingCapacity();
                try b.print(self.alloc, "\"item_id\":\"{s}\",\"output_index\":{d},\"content_index\":0,\"part\":{{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}", .{ id, self.n_items });
                try self.emit("response.content_part.added", b.items);
            }
        }

        fn delta(self: *Self, data: []const u8) !void {
            try self.text.appendSlice(self.alloc, data);
            var ib: [64]u8 = undefined;
            const id = self.itemId(&ib, if (self.open == .reasoning) "rs" else "msg");
            const d = try self.esc(data);
            defer self.alloc.free(d);
            var b: std.ArrayList(u8) = .empty;
            defer b.deinit(self.alloc);
            if (self.open == .reasoning) {
                try b.print(self.alloc, "\"item_id\":\"{s}\",\"output_index\":{d},\"summary_index\":0,\"delta\":{s}", .{ id, self.n_items, d });
                try self.emit("response.reasoning_summary_text.delta", b.items);
            } else {
                try b.print(self.alloc, "\"item_id\":\"{s}\",\"output_index\":{d},\"content_index\":0,\"delta\":{s}", .{ id, self.n_items, d });
                try self.emit("response.output_text.delta", b.items);
            }
        }

        fn finishItem(self: *Self, item: []const u8) !void {
            var b: std.ArrayList(u8) = .empty;
            defer b.deinit(self.alloc);
            try b.print(self.alloc, "\"output_index\":{d},\"item\":{s}", .{ self.n_items, item });
            try self.emit("response.output_item.done", b.items);
            if (self.n_items > 0) try self.items.append(self.alloc, ',');
            try self.items.appendSlice(self.alloc, item);
            self.n_items += 1;
        }

        fn close(self: *Self) !void {
            const kind = self.open;
            if (kind == .none) return;
            self.open = .none;
            var ib: [64]u8 = undefined;
            const id = self.itemId(&ib, if (kind == .reasoning) "rs" else "msg");
            const trimmed = std.mem.trim(u8, self.text.items, " \t\r\n");
            const t = try self.esc(trimmed);
            defer self.alloc.free(t);
            var item: std.ArrayList(u8) = .empty;
            defer item.deinit(self.alloc);
            var b: std.ArrayList(u8) = .empty;
            defer b.deinit(self.alloc);
            if (kind == .reasoning) {
                const enc = try std.mem.concat(self.alloc, u8, &.{ resp_req.reasoning_tag, trimmed });
                defer self.alloc.free(enc);
                const e = try self.esc(enc);
                defer self.alloc.free(e);
                try b.print(self.alloc, "\"item_id\":\"{s}\",\"output_index\":{d},\"summary_index\":0,\"text\":{s}", .{ id, self.n_items, t });
                try self.emit("response.reasoning_summary_text.done", b.items);
                try item.print(self.alloc, "{{\"type\":\"reasoning\",\"id\":\"{s}\",\"summary\":[{{\"type\":\"summary_text\",\"text\":{s}}}],\"encrypted_content\":{s}}}", .{ id, t, e });
            } else {
                try b.print(self.alloc, "\"item_id\":\"{s}\",\"output_index\":{d},\"content_index\":0,\"text\":{s}", .{ id, self.n_items, t });
                try self.emit("response.output_text.done", b.items);
                try item.print(self.alloc, "{{\"type\":\"message\",\"id\":\"{s}\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{{\"type\":\"output_text\",\"text\":{s},\"annotations\":[]}}]}}", .{ id, t });
            }
            try self.finishItem(item.items);
        }

        fn call(self: *Self, raw: []const u8) !void {
            try self.close();
            const tc = try tool_call.parse(self.alloc, raw, self.tools);
            defer tc.deinit(self.alloc);
            var name = tc.name;
            var ns: ?[]const u8 = null;
            for (self.namespaces) |space| {
                if (name.len > space.len + resp_req.ns_sep.len and std.mem.startsWith(u8, name, space) and
                    std.mem.startsWith(u8, name[space.len..], resp_req.ns_sep))
                {
                    ns = space;
                    name = name[space.len + resp_req.ns_sep.len ..];
                    break;
                }
            }
            var ib: [64]u8 = undefined;
            const id = self.itemId(&ib, "fc");
            const n = try self.esc(name);
            defer self.alloc.free(n);
            const args = try self.esc(tc.arguments);
            defer self.alloc.free(args);
            var nsj: std.ArrayList(u8) = .empty;
            defer nsj.deinit(self.alloc);
            if (ns) |s| {
                const e = try self.esc(s);
                defer self.alloc.free(e);
                try nsj.print(self.alloc, ",\"namespace\":{s}", .{e});
            }
            var item: std.ArrayList(u8) = .empty;
            defer item.deinit(self.alloc);
            try item.print(self.alloc, "{{\"type\":\"function_call\",\"id\":\"{s}\",\"call_id\":\"call_{x}_{d}\",\"name\":{s}{s},\"arguments\":{s},\"status\":\"completed\"}}", .{ id, self.id, self.calls, n, nsj.items, args });
            self.calls += 1;
            var b: std.ArrayList(u8) = .empty;
            defer b.deinit(self.alloc);
            try b.print(self.alloc, "\"item_id\":\"{s}\",\"output_index\":{d},\"arguments\":{s}", .{ id, self.n_items, args });
            try self.emit("response.function_call_arguments.done", b.items);
            try self.finishItem(item.items);
        }

        pub fn onEvent(self: *Self, ev: stream_decoder.Event) !void {
            switch (ev.kind) {
                .thinking => {
                    try self.start(.reasoning);
                    try self.delta(ev.data);
                },
                .text => {
                    if (self.open != .message and std.mem.trim(u8, ev.data, " \t\r\n").len == 0) return;
                    try self.start(.message);
                    try self.delta(ev.data);
                },
                .tool_call => try self.call(ev.data),
                .stop => {},
            }
        }

        fn object(self: *Self, out: *std.ArrayList(u8), status: []const u8, usage: ?Usage) !void {
            const trunc = if (usage) |u| u.truncated or self.truncated else false;
            const st = if (trunc) "incomplete" else status;
            try out.print(self.alloc, "{{\"id\":\"resp_{x}\",\"object\":\"response\",\"created_at\":{d},\"status\":\"{s}\",\"model\":\"{s}\",\"output\":[{s}]", .{ self.id, self.id >> 32, st, self.model, if (usage == null) "" else self.items.items });
            if (trunc) try out.appendSlice(self.alloc, ",\"incomplete_details\":{\"reason\":\"max_output_tokens\"}");
            if (usage) |u| try out.print(self.alloc, ",\"usage\":{{\"input_tokens\":{d},\"input_tokens_details\":{{\"cached_tokens\":{d}}},\"output_tokens\":{d},\"output_tokens_details\":{{\"reasoning_tokens\":0}},\"total_tokens\":{d}}}", .{ u.input, u.cached, u.output, u.input + u.output });
            try out.append(self.alloc, '}');
        }

        pub fn begin(self: *Self) !void {
            var b: std.ArrayList(u8) = .empty;
            defer b.deinit(self.alloc);
            try b.appendSlice(self.alloc, "\"response\":");
            try self.object(&b, "in_progress", null);
            try self.emit("response.created", b.items);
        }

        /// Close the last item; returns the final response object (caller frees).
        pub fn finish(self: *Self, usage: Usage) ![]u8 {
            try self.close();
            var obj: std.ArrayList(u8) = .empty;
            errdefer obj.deinit(self.alloc);
            try self.object(&obj, "completed", usage);
            const body = try std.mem.concat(self.alloc, u8, &.{ "\"response\":", obj.items });
            defer self.alloc.free(body);
            try self.emit("response.completed", body);
            return obj.toOwnedSlice(self.alloc);
        }
    };
}

/// A unique-enough id for one response (also stamps item and call ids).
pub fn newId() u64 {
    const S = struct {
        var n: std.atomic.Value(u32) = .init(0);
    };
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.REALTIME, &ts);
    return (@as(u64, @intCast(ts.sec)) << 32) | ((@as(u64, @intCast(ts.nsec)) >> 10) & 0xffff0000) | S.n.fetchAdd(1, .monotonic) & 0xffff;
}

/// The whole reply as one Responses object (no streaming).
pub fn format(alloc: std.mem.Allocator, raw: []const u8, thinking: bool, tools: ?Value, namespaces: []const []const u8, usage: Usage) ![]u8 {
    const Null = struct {
        pub fn write(_: @This(), _: []const u8) !void {}
    };
    var em: Emitter(Null) = .{ .alloc = alloc, .sink = null, .tools = tools, .namespaces = namespaces, .id = newId(), .model = "qwen4-35b-a3b" };
    defer em.deinit();
    var dec = stream_decoder.StreamDecoder.init(alloc);
    defer dec.deinit();
    if (thinking) dec.mode = .thinking;
    try dec.feed(raw, &em, Emitter(Null).onEvent);
    try dec.flush(&em, Emitter(Null).onEvent);
    return em.finish(usage);
}

test "a reply with thinking, text and a tool call becomes three output items" {
    const a = std.testing.allocator;
    const raw = "let me check</think>Looking now.<tool_call>\n<function=exec_command>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>";
    const out = try format(a, raw, true, null, &.{}, .{ .input = 10, .output = 5 });
    defer a.free(out);
    const v = try std.json.parseFromSlice(Value, a, out, .{});
    defer v.deinit();
    const items = v.value.object.get("output").?.array.items;
    try std.testing.expectEqual(@as(usize, 3), items.len);
    try std.testing.expectEqualStrings("reasoning", items[0].object.get("type").?.string);
    try std.testing.expectEqualStrings("zinc:let me check", items[0].object.get("encrypted_content").?.string);
    try std.testing.expectEqualStrings("Looking now.", items[1].object.get("content").?.array.items[0].object.get("text").?.string);
    try std.testing.expectEqualStrings("exec_command", items[2].object.get("name").?.string);
    try std.testing.expectEqualStrings("{\"cmd\": \"ls\"}", items[2].object.get("arguments").?.string);
    try std.testing.expectEqual(@as(i64, 15), v.value.object.get("usage").?.object.get("total_tokens").?.integer);
}
