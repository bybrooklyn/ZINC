const std = @import("std");

/// Format OpenAI (/v1/chat/completions) or Anthropic (/v1/messages) JSON request body
/// into an exact Qwen4 ChatML prompt (<|im_start|>role\ncontent<|im_end|>\n...).
pub fn formatFromRequestJson(alloc: std.mem.Allocator, req_body: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);

    var parsed = std.json.parseFromSlice(std.json.Value, alloc, req_body, .{}) catch {
        // Fallback if body is raw text or partial JSON
        try out.appendSlice(alloc, "<|im_start|>user\n");
        try out.appendSlice(alloc, req_body);
        try out.appendSlice(alloc, "<|im_end|>\n<|im_start|>assistant\n");
        return out.toOwnedSlice(alloc);
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidRequest;
    const root = parsed.value.object;

    // Anthropic top-level `system` string (or array of text blocks)
    var has_system = false;
    if (root.get("system")) |sys_val| {
        try out.appendSlice(alloc, "<|im_start|>system\n");
        try appendContent(alloc, &out, sys_val);
        has_system = true;
    }

    // Inject tool definitions into system prompt in exact Qwen4 chat_template.jinja format
    if (root.get("tools")) |tools_val| {
        if (tools_val == .array and tools_val.array.items.len > 0) {
            if (!has_system) {
                try out.appendSlice(alloc, "<|im_start|>system\nReasoning effort is set to high.");
                has_system = true;
            }
            try out.appendSlice(alloc, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for (tools_val.array.items) |t| {
                const tj = try std.json.Stringify.valueAlloc(alloc, t, .{});
                defer alloc.free(tj);
                try out.appendSlice(alloc, tj);
                try out.append(alloc, '\n');
            }
            try out.appendSlice(alloc, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
        }
    }
    if (has_system) try out.appendSlice(alloc, "<|im_end|>\n");

    if (root.get("messages")) |msgs_val| {
        if (msgs_val == .array) {
            for (msgs_val.array.items) |m| {
                if (m != .object) continue;
                const role = if (m.object.get("role")) |r| (if (r == .string) r.string else "user") else "user";
                if (std.mem.eql(u8, role, "tool")) {
                    try out.appendSlice(alloc, "<|im_start|>user\n<tool_response>\n");
                    if (m.object.get("content")) |c| try appendContent(alloc, &out, c);
                    try out.appendSlice(alloc, "\n</tool_response><|im_end|>\n");
                } else {
                    try out.appendSlice(alloc, "<|im_start|>");
                    try out.appendSlice(alloc, role);
                    try out.append(alloc, '\n');
                    if (m.object.get("content")) |c| try appendContent(alloc, &out, c);
                    try out.appendSlice(alloc, "<|im_end|>\n");
                }
            }
        }
    }

    try out.appendSlice(alloc, "<|im_start|>assistant\n");
    return out.toOwnedSlice(alloc);
}

fn appendContent(alloc: std.mem.Allocator, out: *std.ArrayList(u8), val: std.json.Value) !void {
    switch (val) {
        .string => |s| try out.appendSlice(alloc, s),
        .array => |arr| {
            for (arr.items) |item| {
                if (item != .object) continue;
                if (item.object.get("type")) |t| {
                    if (t == .string and std.mem.eql(u8, t.string, "text")) {
                        if (item.object.get("text")) |txt| {
                            if (txt == .string) try out.appendSlice(alloc, txt.string);
                        }
                    } else if (t == .string and std.mem.eql(u8, t.string, "tool_result")) {
                        try out.appendSlice(alloc, "<tool_response>\n");
                        if (item.object.get("content")) |c| try appendContent(alloc, out, c);
                        try out.appendSlice(alloc, "\n</tool_response>");
                    }
                }
            }
        },
        else => {},
    }
}

test "ChatTemplate: formats OpenAI and Anthropic messages + tools into exact Qwen4 ChatML" {
    const alloc = std.testing.allocator;

    const ant_req =
        \\{"system":"Be concise.","tools":[{"name":"read_file","description":"Read a file"}],
        \\ "messages":[{"role":"user","content":[{"type":"text","text":"Open main.zig"}]}]}
    ;
    const p1 = try formatFromRequestJson(alloc, ant_req);
    defer alloc.free(p1);
    try std.testing.expect(std.mem.indexOf(u8, p1, "<|im_start|>system\nBe concise.") != null);
    try std.testing.expect(std.mem.indexOf(u8, p1, "\"name\":\"read_file\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, p1, "<function={function-name}>") != null);
    try std.testing.expect(std.mem.endsWith(u8, p1, "<|im_start|>user\nOpen main.zig<|im_end|>\n<|im_start|>assistant\n"));

    const oai_req =
        \\{"messages":[{"role":"user","content":"Hi"},{"role":"tool","content":"ok"}]}
    ;
    const p2 = try formatFromRequestJson(alloc, oai_req);
    defer alloc.free(p2);
    try std.testing.expect(std.mem.indexOf(u8, p2, "<tool_response>\nok\n</tool_response>") != null);
}
