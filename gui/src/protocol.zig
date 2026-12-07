const std = @import("std");
const Allocator = std.mem.Allocator;
const json_options: std.json.ParseOptions = .{
    .ignore_unknown_fields = true,
    .allocate = .alloc_always,
};

pub const Health = struct {
    status: []const u8,
    engine: []const u8,
    model: []const u8,
    model_loaded: bool,
    tensors: u64,
    prefix_reuses: u64,
    tokens_generated: u64,

    pub fn parse(allocator: Allocator, body: []const u8) !std.json.Parsed(Health) {
        return std.json.parseFromSlice(Health, allocator, body, json_options);
    }
};

pub const Placement = struct {
    file_bytes: u64,
    experts: []Expert,

    pub const Expert = struct {
        layer: u32,
        expert: ?u32,
        shared: bool,
        placement: []const u8,
        bytes: u64,
        tensors: []const Tensor,
    };

    pub const Tensor = struct {
        proj: []const u8,
        placement: ?[]const u8 = null,
        layout: []const u8,
        bits: u32,
        rows: u64,
        cols: u64,
        bytes: u64,
    };

    pub const Report = struct {
        model: std.json.Parsed(Placement),
        by_placement: std.StringArrayHashMapUnmanaged(u64) = .empty,
        by_layout: std.StringArrayHashMapUnmanaged(u64) = .empty,
        layers: std.ArrayList(Layer) = .empty,

        pub const Layer = struct {
            id: u32,
            experts: []const Expert,
        };

        pub fn deinit(self: *Report, allocator: Allocator) void {
            self.layers.deinit(allocator);
            self.by_layout.deinit(allocator);
            self.by_placement.deinit(allocator);
            self.model.deinit();
        }
    };

    pub fn parse(allocator: Allocator, body: []const u8) !Report {
        var report: Report = .{
            .model = try std.json.parseFromSlice(Placement, allocator, body, json_options),
        };
        errdefer report.deinit(allocator);
        const experts = report.model.value.experts;
        for (experts) |expert| {
            if (expert.shared != (expert.expert == null)) return error.InvalidExpertId;
            const mixed = std.mem.eql(u8, expert.placement, "mixed");
            if (!mixed) try addTotal(&report.by_placement, allocator, expert.placement, expert.bytes);
            for (expert.tensors) |tensor| {
                if (mixed) {
                    try addTotal(&report.by_placement, allocator, tensor.placement orelse expert.placement, tensor.bytes);
                }
                try addTotal(&report.by_layout, allocator, tensor.layout, tensor.bytes);
            }
        }
        std.mem.sort(Expert, experts, {}, lessThan);
        var start: usize = 0;
        while (start < experts.len) {
            const id = experts[start].layer;
            var end = start + 1;
            while (end < experts.len and experts[end].layer == id) : (end += 1) {}
            try report.layers.append(allocator, .{ .id = id, .experts = experts[start..end] });
            start = end;
        }
        return report;
    }

    fn lessThan(_: void, a: Expert, b: Expert) bool {
        if (a.layer != b.layer) return a.layer < b.layer;
        if (a.shared != b.shared) return !a.shared;
        return (a.expert orelse 0) < (b.expert orelse 0);
    }

    fn addTotal(
        totals: *std.StringArrayHashMapUnmanaged(u64),
        allocator: Allocator,
        name: []const u8,
        bytes: u64,
    ) !void {
        const entry = try totals.getOrPut(allocator, name);
        if (!entry.found_existing) entry.value_ptr.* = 0;
        entry.value_ptr.* = try std.math.add(u64, entry.value_ptr.*, bytes);
    }
};

pub const Generation = @import("settings.zig").Generation;
pub const Message = struct {
    role: enum { user, assistant },
    content: []const u8,
    reasoning_content: ?[]const u8 = null,
};

pub fn chatRequest(allocator: Allocator, messages: []const Message, generation: Generation) ![]u8 {
    return std.json.Stringify.valueAlloc(allocator, .{
        .stream = true,
        .stream_options = .{ .include_usage = true },
        .messages = messages,
        .max_tokens = generation.max_tokens,
        .temperature = generation.temperature,
        .top_p = generation.top_p,
        .reasoning_effort = if (generation.think) @tagName(generation.effort) else "off",
    }, .{ .emit_null_optional_fields = false });
}

test "chat history serializes ordered roles and escaped content with generation settings" {
    const allocator = std.testing.allocator;
    const messages: []const Message = &.{
        .{ .role = .user, .content = "First\nquestion" },
        .{ .role = .assistant, .content = "A \"quoted\" answer", .reasoning_content = "Plan\nfirst" },
        .{ .role = .user, .content = "Follow-up" },
    };
    const body = try chatRequest(allocator, messages, .{ .max_tokens = 128, .temperature = 1.25, .top_p = 0.8 });
    defer allocator.free(body);
    const Request = struct { stream: bool, stream_options: struct { include_usage: bool }, messages: []Message, max_tokens: u16, temperature: f32, top_p: f32, reasoning_effort: []const u8 };
    const parsed = try std.json.parseFromSlice(Request, allocator, body, .{});
    defer parsed.deinit();
    try std.testing.expect(parsed.value.stream);
    try std.testing.expect(parsed.value.stream_options.include_usage);
    try std.testing.expectEqualDeep(messages, @as([]const Message, parsed.value.messages));
    try std.testing.expectEqual(128, parsed.value.max_tokens);
    try std.testing.expectEqual(@as(f32, 1.25), parsed.value.temperature);
    try std.testing.expectEqual(@as(f32, 0.8), parsed.value.top_p);
}

test "chat request sends the selected reasoning effort or off" {
    const allocator = std.testing.allocator;
    for ([_]struct { generation: Generation, effort: []const u8 }{
        .{ .generation = .{}, .effort = "high" },
        .{ .generation = .{ .effort = .xhigh }, .effort = "xhigh" },
        .{ .generation = .{ .effort = .low }, .effort = "low" },
        .{ .generation = .{ .think = false, .effort = .xhigh }, .effort = "off" },
    }) |case| {
        const body = try chatRequest(allocator, &.{}, case.generation);
        defer allocator.free(body);
        const parsed = try std.json.parseFromSlice(
            struct { reasoning_effort: []const u8, max_tokens: u16 },
            allocator,
            body,
            .{ .ignore_unknown_fields = true },
        );
        defer parsed.deinit();
        try std.testing.expectEqualStrings(case.effort, parsed.value.reasoning_effort);
        try std.testing.expectEqual(8192, parsed.value.max_tokens);
    }
}

pub const Usage = struct {
    completion_tokens: u128 = 0,
    decode_time_ns: u128 = 0,

    fn parse(usage: std.json.Value, time: std.json.Value) ?Usage {
        if (usage != .object or time != .integer or time.integer < 0) return null;
        const tokens = usage.object.get("completion_tokens") orelse return null;
        if (tokens != .integer or tokens.integer < 0) return null;
        return .{ .completion_tokens = @intCast(tokens.integer), .decode_time_ns = @intCast(time.integer) };
    }

    pub fn tokensPerSecond(self: Usage) ?f64 {
        if (self.decode_time_ns == 0 or self.completion_tokens == 0) return null;
        return @as(f64, @floatFromInt(self.completion_tokens)) * std.time.ns_per_s /
            @as(f64, @floatFromInt(self.decode_time_ns));
    }

    pub fn add(self: *Usage, usage: ?Usage) void {
        if (usage) |value| {
            self.completion_tokens += value.completion_tokens;
            self.decode_time_ns += value.decode_time_ns;
        }
    }
};

pub const Sse = struct {
    const max_event_bytes = 64 * 1024;
    const Delta = struct {
        content: ?[]const u8 = null,
        reasoning_content: ?[]const u8 = null,
    };
    const Chunk = struct {
        choices: []const struct { delta: Delta },
        usage: std.json.Value = .null,
        decode_time_ns: std.json.Value = .null,
    };

    line: std.ArrayList(u8) = .empty,
    data: std.ArrayList(u8) = .empty,
    has_data: bool = false,
    done: bool = false,
    usage: ?Usage = null,

    pub fn deinit(self: *Sse, allocator: Allocator) void {
        self.line.deinit(allocator);
        self.data.deinit(allocator);
    }

    pub fn feed(
        self: *Sse,
        allocator: Allocator,
        bytes: []const u8,
        context: anytype,
        comptime emit: fn (@TypeOf(context), ?[]const u8, ?[]const u8) anyerror!void,
    ) !void {
        var remaining = bytes;
        while (remaining.len > 0 and !self.done) {
            const newline = std.mem.indexOfScalar(u8, remaining, '\n');
            const end = newline orelse remaining.len;
            if (end > max_event_bytes - self.line.items.len) return error.EventTooLarge;
            try self.line.appendSlice(allocator, remaining[0..end]);
            if (newline == null) break;
            const line = std.mem.trimEnd(u8, self.line.items, "\r");
            if (line.len == 0) {
                if (self.has_data) {
                    if (std.mem.eql(u8, self.data.items, "[DONE]")) {
                        self.done = true;
                    } else {
                        const chunk = try std.json.parseFromSlice(Chunk, allocator, self.data.items, json_options);
                        defer chunk.deinit();
                        if (chunk.value.choices.len > 0) {
                            const delta = chunk.value.choices[0].delta;
                            try emit(context, delta.content, delta.reasoning_content);
                        } else {
                            self.usage = Usage.parse(chunk.value.usage, chunk.value.decode_time_ns);
                        }
                    }
                    self.data.clearRetainingCapacity();
                    self.has_data = false;
                }
            } else if (std.mem.eql(u8, line, "data") or std.mem.startsWith(u8, line, "data:")) {
                var value = line[@min(line.len, 5)..];
                if (value.len > 0 and value[0] == ' ') value = value[1..];
                const separator: usize = @intFromBool(self.has_data);
                if (value.len + separator > max_event_bytes - self.data.items.len) return error.EventTooLarge;
                if (self.has_data) try self.data.append(allocator, '\n');
                try self.data.appendSlice(allocator, value);
                self.has_data = true;
            }
            self.line.clearRetainingCapacity();
            remaining = remaining[end + 1 ..];
        }
    }
};

test "stream handles split frames and keeps reasoning separate" {
    const Capture = struct {
        text: std.ArrayList(u8) = .empty,
        reasoning: std.ArrayList(u8) = .empty,

        fn emit(self: *@This(), content: ?[]const u8, reasoning: ?[]const u8) !void {
            if (content) |part| try self.text.appendSlice(std.testing.allocator, part);
            if (reasoning) |part| try self.reasoning.appendSlice(std.testing.allocator, part);
        }
    };
    const allocator = std.testing.allocator;
    var capture: Capture = .{};
    defer capture.text.deinit(allocator);
    defer capture.reasoning.deinit(allocator);
    var stream: Sse = .{};
    defer stream.deinit(allocator);
    const bytes = ": ping\r\n\r\ndata: {\"choices\":[\n" ++
        "data: {\"delta\":{\"reasoning_content\":\"Plan\"}}]}\r\n\r\n" ++
        "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\\n世界\"}}]}\n\n" ++
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" ++
        "data: [DONE]\n\n";
    for (bytes, 0..) |_, i| try stream.feed(allocator, bytes[i..][0..1], &capture, Capture.emit);
    try std.testing.expect(stream.done);
    try std.testing.expectEqual(null, stream.usage);
    try std.testing.expectEqualStrings("Hi\n世界", capture.text.items);
    try std.testing.expectEqualStrings("Plan", capture.reasoning.items);
}

test "SSE reads exact final usage independently of text chunks" {
    const allocator = std.testing.allocator;
    const Sink = struct {
        fn emit(_: void, _: ?[]const u8, _: ?[]const u8) !void {}
    };
    var stream: Sse = .{};
    defer stream.deinit(allocator);
    try stream.feed(allocator, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Plan\"}}],\"usage\":null}\n\n" ++
        "data: {\"choices\":[],\"usage\":{\"completion_tokens\":120}}\n\n", {}, Sink.emit);
    try std.testing.expectEqual(null, stream.usage);
    try stream.feed(allocator, "data: {\"choices\":[],\"usage\":{\"completion_tokens\":120},\"decode_time_ns\":2000000000}\n\n" ++
        "data: [DONE]\n\n", {}, Sink.emit);
    try std.testing.expect(stream.done);
    try std.testing.expectEqual(@as(?f64, 60), stream.usage.?.tokensPerSecond());
}

test "chat rate divides total tokens by total decode time" {
    var usage: Usage = .{};
    try std.testing.expectEqual(null, usage.tokensPerSecond());
    usage.add(.{ .completion_tokens = 1 });
    try std.testing.expectEqual(null, usage.tokensPerSecond());
    usage.add(.{ .completion_tokens = 19, .decode_time_ns = 2 * std.time.ns_per_s });
    usage.add(.{ .completion_tokens = 60, .decode_time_ns = 3 * std.time.ns_per_s });
    usage.add(null);
    try std.testing.expectEqual(@as(?f64, 16), usage.tokensPerSecond());
}

test "placement groups layers and sums reported bytes" {
    const allocator = std.testing.allocator;
    var report = try Placement.parse(allocator,
        \\{"file_bytes":99,"experts":[
        \\{"layer":2,"expert":null,"shared":true,"placement":"host_ram","bytes":7,"tensors":[
        \\{"proj":"gate","layout":"bp3","bits":3,"rows":1,"cols":1,"bytes":7}]},
        \\{"layer":0,"expert":3,"shared":false,"placement":"disk","bytes":5,"tensors":[
        \\{"proj":"up","layout":"bp3","bits":3,"rows":1,"cols":1,"bytes":5}]}]}
    );
    defer report.deinit(allocator);
    try std.testing.expectEqual(99, report.model.value.file_bytes);
    try std.testing.expectEqual(7, report.by_placement.get("host_ram").?);
    try std.testing.expectEqual(12, report.by_layout.get("bp3").?);
    try std.testing.expectEqual(0, report.layers.items[0].id);
    try std.testing.expectEqual(null, report.layers.items[1].experts[0].expert);
}

test "health retains exact engine telemetry after response buffer is released" {
    const allocator = std.testing.allocator;
    const body = try allocator.dupe(u8,
        \\{"status":"ok","engine":"zinc","model":"qwen4-35b-a3b","model_loaded":false,
        \\"tensors":0,"prefix_reuses":42,"tokens_generated":0}
    );
    const parsed = Health.parse(allocator, body);
    allocator.free(body);
    const health = try parsed;
    defer health.deinit();
    try std.testing.expectEqualStrings("zinc", health.value.engine);
    try std.testing.expectEqualStrings("qwen4-35b-a3b", health.value.model);
    try std.testing.expect(!health.value.model_loaded);
    try std.testing.expectEqual(42, health.value.prefix_reuses);
}

test "SSE rejects lines above its byte limit" {
    const allocator = std.testing.allocator;
    const Capture = struct {
        fn emit(_: void, _: ?[]const u8, _: ?[]const u8) !void {}
    };
    var stream: Sse = .{};
    defer stream.deinit(allocator);
    const bytes = try allocator.alloc(u8, Sse.max_event_bytes + 1);
    defer allocator.free(bytes);
    @memset(bytes, 'x');
    try std.testing.expectError(error.EventTooLarge, stream.feed(allocator, bytes, {}, Capture.emit));
}

test "placement totals split mixed experts by projection" {
    const allocator = std.testing.allocator;
    var report = try Placement.parse(allocator,
        \\{"file_bytes":100,"experts":[
        \\{"layer":0,"expert":null,"shared":true,"placement":"mixed","bytes":12,"tensors":[
        \\{"proj":"gate","placement":"gpu_vram","layout":"q8r64","bits":8,"rows":1,"cols":1,"bytes":4},
        \\{"proj":"down","placement":"cpu","layout":"bf16","bits":16,"rows":1,"cols":1,"bytes":8}]}]}
    );
    defer report.deinit(allocator);
    try std.testing.expectEqual(4, report.by_placement.get("gpu_vram").?);
    try std.testing.expectEqual(8, report.by_placement.get("cpu").?);
    try std.testing.expectEqual(null, report.by_placement.get("mixed"));
}
