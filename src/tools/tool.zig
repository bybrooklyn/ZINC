//! Tools zn runs itself (docs/29): the interface, a call's result, the registry.
const std = @import("std");
const files = @import("files.zig");
const web = @import("web.zig");
const Domains = @import("domains.zig").Domains;

const cites = @import("cites.zig");
pub const Source = cites.Source;
pub const Cites = cites.Cites;
pub const FileOut = struct { name: []const u8, url: []const u8 };

/// What a call returns, allocated from the call's arena.
pub const Result = struct {
    text: []const u8, // for the model
    ok: bool = true,
    summary: []const u8 = "", // one line for the UI
    sources: []const Source = &.{},
    files: []const FileOut = &.{},
    /// tool_end's preview, if not the text's head.
    preview: []const u8 = "",
    /// web_search's query, recorded in the turn's table when the result is merged.
    search: []const u8 = "",
};

/// What every call can reach.
pub const Env = struct {
    io: ?std.Io = null,
    store: ?*files.Store = null,
    web: web.Options = .{},
    /// web_search's backend (<data>/search.json; DuckDuckGo when unset).
    search: @import("engines.zig").Config = .{},
    /// A tool result's cap, in bytes (about 4 per token).
    max_result: usize = 32 * 1024,
};

pub const Ctx = struct {
    arena: std.mem.Allocator,
    env: *const Env,
    conversation: []const u8,
    /// Number this call's sources from here ([n] in the text, n in Result.sources).
    first_source: usize = 1,
    /// The pages web_search may show and fetch_url may read (a server-tool entry's lists).
    domains: ?*const Domains = null,
    /// The turn's sources and searches so far, read only: calls may run at once, and the
    /// loop merges each result into it after (Cites.merge, in call order).
    turn: ?*const Cites = null,
    local: Cites = .{},

    /// This call's own numbering, from first_source (one number per page within the call).
    pub fn table(c: *Ctx) *Cites {
        if (c.local.list.items.len == 0) c.local.base = c.first_source;
        return &c.local;
    }
};

pub const Tool = struct {
    name: []const u8,
    description: []const u8,
    schema: []const u8, // the arguments' JSON schema
    /// tool_start's summary: `verb “args[subject]”`.
    verb: []const u8 = "Running",
    subject: []const u8 = "",
    /// Its output is untrusted (web pages, files, MCP results): see Loop's injection policy.
    untrusted: bool = false,
    /// In auto mode it still asks once untrusted content is in the context (MCP tools).
    gated: bool = false,
    /// Never asks for approval, in any mode (web_search, fetch_url). Still logged and untrusted.
    free: bool = false,
    ctx: ?*anyopaque = null,
    call: *const fn (t: *const Tool, c: *Ctx, args: std.json.ObjectMap) anyerror!Result,
};

pub const Registry = struct {
    gpa: std.mem.Allocator,
    list: std.ArrayList(Tool) = .empty,

    pub fn deinit(r: *Registry) void {
        r.list.deinit(r.gpa);
    }

    pub fn add(r: *Registry, t: Tool) !void {
        try r.list.append(r.gpa, t);
    }

    pub fn find(r: *const Registry, name: []const u8) ?*const Tool {
        for (r.list.items) |*t| if (std.mem.eql(u8, t.name, name)) return t;
        return null;
    }

    /// The tools in the OpenAI shape, parsed into `arena` (for the prompt and the grammar).
    pub fn values(r: *const Registry, arena: std.mem.Allocator) ![]std.json.Value {
        const out = try arena.alloc(std.json.Value, r.list.items.len);
        for (r.list.items, out) |t, *v| {
            var f: std.json.ObjectMap = .empty;
            try f.put(arena, "name", .{ .string = t.name });
            try f.put(arena, "description", .{ .string = t.description });
            try f.put(arena, "parameters", try std.json.parseFromSliceLeaky(std.json.Value, arena, t.schema, .{}));
            var o: std.json.ObjectMap = .empty;
            try o.put(arena, "type", .{ .string = "function" });
            try o.put(arena, "function", .{ .object = f });
            v.* = .{ .object = o };
        }
        return out;
    }
};

/// `r` with its own source numbers made the turn's (Cites.merge): after each call, in call order.
pub fn intoTurn(turn: *Cites, a: std.mem.Allocator, r: Result) !Result {
    var o = r;
    const m = try turn.merge(a, r.text, r.preview, r.sources, r.search);
    o.text = m.text;
    o.preview = m.preview;
    o.sources = m.sources;
    return o;
}

/// `s` cut to `max` bytes on a UTF-8 boundary, with a note when cut.
pub fn clip(arena: std.mem.Allocator, s: []const u8, max: usize) ![]const u8 {
    if (s.len <= max) return s;
    var n = max;
    while (n > 0 and (s[n] & 0xC0) == 0x80) n -= 1;
    return std.fmt.allocPrint(arena, "{s}\n[... cut: {d} of {d} bytes shown]", .{ s[0..n], n, s.len });
}

pub fn str(args: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = args.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

pub fn int(args: std.json.ObjectMap, key: []const u8) ?i64 {
    const v = args.get(key) orelse return null;
    return switch (v) {
        .integer => |i| i,
        .string => |s| std.fmt.parseInt(i64, std.mem.trim(u8, s, " "), 10) catch null,
        else => null,
    };
}

test "registry values carry the schema" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var r: Registry = .{ .gpa = std.testing.allocator };
    defer r.deinit();
    const S = struct {
        fn call(_: *const Tool, _: *Ctx, _: std.json.ObjectMap) anyerror!Result {
            return .{ .text = "x" };
        }
    };
    try r.add(.{ .name = "a", .description = "d", .schema = "{\"type\":\"object\"}", .call = S.call });
    const v = try r.values(arena.allocator());
    try std.testing.expectEqualStrings("a", v[0].object.get("function").?.object.get("name").?.string);
    try std.testing.expect(r.find("a") != null and r.find("b") == null);
    try std.testing.expectEqualStrings("ab\n[... cut: 2 of 3 bytes shown]", try clip(arena.allocator(), "abc", 2));
}
