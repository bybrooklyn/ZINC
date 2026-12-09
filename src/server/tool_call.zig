//! Parse the body of a `<tool_call>` the model wrote:
//!     <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>
//! A value stays a string unless the request's tool schema declares another type
//! (the vendor's rule: "75001" for a string parameter must not turn into a number).
const std = @import("std");
const pyjson = @import("../tok/pyjson.zig");
const Value = std.json.Value;

pub const Parsed = struct {
    name: []const u8, // points into the input
    arguments: []u8, // a JSON object, owned

    pub fn deinit(self: *const Parsed, alloc: std.mem.Allocator) void {
        alloc.free(self.arguments);
    }
};

fn field(v: ?Value, key: []const u8) ?Value {
    const val = v orelse return null;
    return if (val == .object) val.object.get(key) else null;
}

/// The JSON type the tools declare for `name`'s parameter `key`. Handles OpenAI
/// (`function.parameters`), bare, and Anthropic (`input_schema`) tool shapes.
fn declaredType(tools: ?Value, name: []const u8, key: []const u8) ?[]const u8 {
    const list = tools orelse return null;
    if (list != .array) return null;
    for (list.array.items) |t| {
        const f = field(t, "function") orelse t;
        const n = field(f, "name") orelse continue;
        if (n != .string or !std.mem.eql(u8, n.string, name)) continue;
        const schema = field(f, "parameters") orelse field(f, "input_schema");
        const ps = field(schema, "properties") orelse continue; // a stub (lazy MCP): keep looking
        const ty = field(field(ps, key), "type") orelse continue;
        switch (ty) {
            .string => |s| return s,
            .array => |alts| { // e.g. ["string", "null"]: a string wins, else the first
                var first: ?[]const u8 = null;
                for (alts.items) |a| {
                    if (a != .string) continue;
                    if (std.mem.eql(u8, a.string, "string")) return "string";
                    if (first == null) first = a.string;
                }
                return first;
            },
            else => return null,
        }
    }
    return null;
}

/// Drop the one newline the format puts after `>` and before `</parameter>`.
fn inner(v: []const u8) []const u8 {
    var s = v;
    if (std.mem.startsWith(u8, s, "\r\n")) s = s[2..] else if (std.mem.startsWith(u8, s, "\n")) s = s[1..];
    if (std.mem.endsWith(u8, s, "\r\n")) s = s[0 .. s.len - 2] else if (std.mem.endsWith(u8, s, "\n")) s = s[0 .. s.len - 1];
    return s;
}

fn isJson(alloc: std.mem.Allocator, s: []const u8) bool {
    const parsed = std.json.parseFromSlice(Value, alloc, s, .{}) catch return false;
    parsed.deinit();
    return true;
}

/// Model output cut inside a character: its bad bytes become U+FFFD, so the arguments
/// stay JSON (else Anthropic clients get `{}`).
fn utf8String(alloc: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    if (std.unicode.utf8ValidateSlice(s)) return pyjson.string(alloc, out, s);
    const fixed = try std.fmt.allocPrint(alloc, "{f}", .{std.unicode.fmtUtf8(s)});
    defer alloc.free(fixed);
    try pyjson.string(alloc, out, fixed);
}

/// The JSON form `{"name": .., "arguments": {..}}` (arguments may be a JSON string).
fn parseJson(alloc: std.mem.Allocator, body: []const u8) !?Parsed {
    const t = std.mem.trim(u8, body, " \t\r\n");
    if (t.len == 0 or t[0] != '{') return null;
    var p = std.json.parseFromSlice(Value, alloc, t, .{}) catch return null;
    defer p.deinit();
    const n = field(p.value, "name") orelse return null;
    if (n != .string) return null;
    const at = std.mem.indexOf(u8, body, n.string) orelse return null; // escaped names fall through
    const a = field(p.value, "arguments") orelse field(p.value, "parameters");
    const args: []u8 = switch (a orelse .null) {
        .object => try std.json.Stringify.valueAlloc(alloc, a.?, .{}),
        .string => |s| if (isJsonObject(alloc, s)) try alloc.dupe(u8, s) else try alloc.dupe(u8, "{}"),
        else => try alloc.dupe(u8, "{}"),
    };
    return .{ .name = body[at..][0..n.string.len], .arguments = args };
}

fn isJsonObject(alloc: std.mem.Allocator, s: []const u8) bool {
    const parsed = std.json.parseFromSlice(Value, alloc, s, .{}) catch return false;
    defer parsed.deinit();
    return parsed.value == .object;
}

pub fn parse(alloc: std.mem.Allocator, body: []const u8, tools: ?Value) !Parsed {
    if (std.mem.indexOf(u8, body, "<function=") == null) if (try parseJson(alloc, body)) |j| return j;
    var args: std.ArrayList(u8) = .empty;
    errdefer args.deinit(alloc);
    try args.append(alloc, '{');

    const open = "<function=";
    const fpos = std.mem.indexOf(u8, body, open) orelse {
        try args.append(alloc, '}');
        return .{ .name = "unknown_tool", .arguments = try args.toOwnedSlice(alloc) };
    };
    const after = body[fpos + open.len ..];
    const gt = std.mem.indexOfScalar(u8, after, '>') orelse after.len;
    const name = std.mem.trim(u8, after[0..gt], " \t\r\n");

    var rest = after[@min(gt + 1, after.len)..];
    var first = true;
    while (std.mem.indexOf(u8, rest, "<parameter=")) |ppos| {
        const p = rest[ppos + "<parameter=".len ..];
        const pgt = std.mem.indexOfScalar(u8, p, '>') orelse break;
        const key = std.mem.trim(u8, p[0..pgt], " \t\r\n");
        const tail = p[pgt + 1 ..];
        const end = std.mem.indexOf(u8, tail, "</parameter>") orelse break;
        const value = inner(tail[0..end]);
        rest = tail[end + "</parameter>".len ..];

        if (!first) try args.appendSlice(alloc, ", ");
        first = false;
        try utf8String(alloc, &args, key);
        try args.appendSlice(alloc, ": ");
        const ty = declaredType(tools, name, key) orelse "string";
        const typed = std.mem.trim(u8, value, " \t\r\n");
        if (!std.mem.eql(u8, ty, "string") and isJson(alloc, typed)) {
            try args.appendSlice(alloc, typed);
        } else try utf8String(alloc, &args, value);
    }
    try args.append(alloc, '}');
    return .{ .name = name, .arguments = try args.toOwnedSlice(alloc) };
}

test "values are typed by the schema and stay strings otherwise" {
    const alloc = std.testing.allocator;
    const tools_json =
        \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
        \\  "city":{"type":"string"},"zip":{"type":"string"},"days":{"type":"integer"},
        \\  "opts":{"type":"object"},"note":{"type":["null","string"]},"metric":{"type":"boolean"}}}}},
        \\ {"name":"read_file","input_schema":{"type":"object","properties":{"limit":{"type":"integer"}}}}]
    ;
    var tools = try std.json.parseFromSlice(Value, alloc, tools_json, .{});
    defer tools.deinit();

    const body = "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=zip>\n75001\n</parameter>\n" ++
        "<parameter=days>\n3\n</parameter>\n<parameter=opts>\n{\"units\": \"C\"}\n</parameter>\n" ++
        "<parameter=note>\n  two\nlines \n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n" ++
        "<parameter=extra>\n42\n</parameter>\n</function>";
    const tc = try parse(alloc, body, tools.value);
    defer tc.deinit(alloc);
    try std.testing.expectEqualStrings("get_weather", tc.name);
    try std.testing.expectEqualStrings(
        \\{"city": "Paris", "zip": "75001", "days": 3, "opts": {"units": "C"}, "note": "  two\nlines ", "metric": true, "extra": "42"}
    , tc.arguments);

    // Anthropic-shaped tool, and an integer the model got wrong stays as written
    const a = try parse(alloc, "<function=read_file>\n<parameter=limit>\n20\n</parameter>\n</function>", tools.value);
    defer a.deinit(alloc);
    try std.testing.expectEqualStrings("{\"limit\": 20}", a.arguments);
    const b = try parse(alloc, "<function=read_file>\n<parameter=limit>\nmany\n</parameter>\n</function>", tools.value);
    defer b.deinit(alloc);
    try std.testing.expectEqualStrings("{\"limit\": \"many\"}", b.arguments);

    // no schema at all: everything is a string; no parameters: empty object
    const c = try parse(alloc, "<function=noop>\n</function>", null);
    defer c.deinit(alloc);
    try std.testing.expectEqualStrings("noop", c.name);
    try std.testing.expectEqualStrings("{}", c.arguments);
    const d = try parse(alloc, "garbage", null);
    defer d.deinit(alloc);
    try std.testing.expectEqualStrings("unknown_tool", d.name);
}

test "the JSON form parses to its tool" {
    const alloc = std.testing.allocator;
    const a = try parse(alloc, "\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n", null);
    defer a.deinit(alloc);
    try std.testing.expectEqualStrings("get_weather", a.name);
    try std.testing.expectEqualStrings("{\"city\":\"Paris\",\"days\":3}", a.arguments);
    const b = try parse(alloc, "{\"name\":\"f\",\"arguments\":\"{\\\"x\\\":1}\"}", null);
    defer b.deinit(alloc);
    try std.testing.expectEqualStrings("f", b.name);
    try std.testing.expectEqualStrings("{\"x\":1}", b.arguments);
}
