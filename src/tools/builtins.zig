//! The built-in tools (docs/29) and the wrappers for run_code and MCP servers.
const std = @import("std");
const tool = @import("tool.zig");
const web = @import("web.zig");
const ddg = @import("ddg.zig");
const html = @import("html.zig");
const pdf = @import("pdf.zig");
const extract = @import("extract.zig");
const bm25 = @import("bm25.zig");
const files = @import("files.zig");
pub const sandbox = @import("sandbox.zig");
pub const mcp = @import("mcp.zig");
const Tool = tool.Tool;
const Ctx = tool.Ctx;
const Obj = std.json.ObjectMap;

/// web_search, fetch_url, read_file, search_files, run_code.
pub fn addAll(reg: *tool.Registry) !void {
    try reg.add(.{ .name = "web_search", .description = "Search the web (DuckDuckGo). Returns numbered results: title, URL, snippet.", .schema =
        \\{"type":"object","properties":{"query":{"type":"string"},"n":{"type":"integer","minimum":1,"maximum":10}},"required":["query"]}
    , .verb = "Searching", .subject = "query", .untrusted = true, .call = webSearch });
    try reg.add(.{ .name = "fetch_url", .description = "Fetch a web page or PDF and return its readable text.", .schema =
        \\{"type":"object","properties":{"url":{"type":"string"}},"required":["url"]}
    , .verb = "Reading", .subject = "url", .untrusted = true, .call = fetchUrl });
    try reg.add(.{ .name = "read_file", .description = "Read an attached or workspace file by name, by lines.", .schema =
        \\{"type":"object","properties":{"name":{"type":"string"},"offset":{"type":"integer","minimum":1},"limit":{"type":"integer","minimum":1}},"required":["name"]}
    , .verb = "Reading", .subject = "name", .untrusted = true, .call = readFile });
    try reg.add(.{ .name = "search_files", .description = "Search the attached documents that were too large to show whole.", .schema =
        \\{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}
    , .verb = "Searching files for", .subject = "query", .untrusted = true, .call = searchFiles });
    try reg.add(.{ .name = "run_code", .description = "Run Python or bash in a sandbox: no network, the conversation's workspace as the current directory. Returns stdout, stderr, the exit code and new files.", .schema =
        \\{"type":"object","properties":{"language":{"type":"string","enum":["python","bash"]},"code":{"type":"string"}},"required":["language","code"]}
    , .verb = "Running code", .call = runCode });
}

fn need(args: Obj, key: []const u8) ![]const u8 {
    const v = tool.str(args, key) orelse return error.MissingArgument;
    if (std.mem.trim(u8, v, " \t\r\n").len == 0) return error.MissingArgument;
    return std.mem.trim(u8, v, " \t\r\n");
}

fn webSearch(_: *const Tool, c: *Ctx, args: Obj) anyerror!tool.Result {
    const a = c.arena;
    const io = c.env.io orelse return error.NoNetwork;
    const q = try need(args, "query");
    const n: usize = @intCast(std.math.clamp(tool.int(args, "n") orelse 6, 1, 10));
    const query = if (c.domains) |d| try d.query(a, q) else q;
    const page = try web.get(a, io, try ddg.searchUrl(a, c.env.web.search_url, query), c.env.web);
    if (page.status != 200) return .{ .ok = false, .text = try std.fmt.allocPrint(a, "search failed: HTTP {d}", .{page.status}), .summary = "Search failed" };
    var hits = try ddg.parse(a, page.body, n);
    if (c.domains) |d| { // the engine may ignore site:
        var k: usize = 0;
        for (hits) |h| if (d.allows(h.url, false)) {
            hits[k] = h;
            k += 1;
        };
        hits = hits[0..k];
    }
    if (hits.len == 0) return .{ .ok = false, .text = "No results (the search engine may have refused the request).", .summary = "No results" };
    var out: std.ArrayList(u8) = .empty;
    const src = try a.alloc(tool.Source, hits.len);
    for (hits, src, 0..) |h, *s, k| {
        s.* = .{ .n = c.first_source + k, .title = h.title, .url = h.url };
        try out.print(a, "[{d}] {s}\n{s}\n{s}\n\n", .{ s.n, h.title, h.url, h.snippet });
    }
    return .{ .text = out.items, .summary = try std.fmt.allocPrint(a, "Found {d} results", .{hits.len}), .sources = src };
}

fn fetchUrl(_: *const Tool, c: *Ctx, args: Obj) anyerror!tool.Result {
    const a = c.arena;
    const io = c.env.io orelse return error.NoNetwork;
    const url = try need(args, "url");
    const refused: tool.Result = .{ .ok = false, .text = "error: url_not_allowed (outside the allowed domains)", .summary = "url_not_allowed" };
    if (c.domains) |d| if (!d.allows(url, true)) return refused;
    const page = try web.get(a, io, url, c.env.web);
    if (c.domains) |d| if (!d.allows(page.url, true)) return refused; // redirected out
    if (page.status >= 400) return .{ .ok = false, .text = try std.fmt.allocPrint(a, "HTTP {d} for {s}", .{ page.status, url }), .summary = try std.fmt.allocPrint(a, "HTTP {d}", .{page.status}) };
    const ct = page.content_type;
    var title: []const u8 = page.url;
    const body = if (std.mem.indexOf(u8, ct, "pdf") != null or std.mem.startsWith(u8, page.body, "%PDF"))
        try pdf.text(a, page.body)
    else if (std.mem.indexOf(u8, ct, "html") != null or std.mem.indexOf(u8, ct, "xml") != null) blk: {
        if (html.title(page.body)) |t| {
            var d: std.ArrayList(u8) = .empty;
            try html.entities(a, t, &d);
            if (d.items.len > 0) title = d.items;
        }
        break :blk try html.text(a, page.body);
    } else if (ct.len == 0 or std.mem.startsWith(u8, ct, "text/") or std.mem.indexOf(u8, ct, "json") != null)
        try extract.utf8(a, page.body)
    else
        return .{ .ok = false, .text = try std.fmt.allocPrint(a, "unsupported content type {s}", .{ct}), .summary = "Unsupported type" };
    const n = c.first_source;
    const text = try tool.clip(a, body, c.env.max_result -| 512);
    const host = if (std.Uri.parse(page.url)) |u| (if (u.host) |h| try h.toRawMaybeAlloc(a) else page.url) else |_| page.url;
    const src = try a.dupe(tool.Source, &.{.{ .n = n, .title = title, .url = page.url }});
    return .{ .text = try std.fmt.allocPrint(a, "[{d}] {s} ({s})\n\n{s}", .{ n, title, page.url, text }), .summary = try std.fmt.allocPrint(a, "Read {s}", .{host}), .sources = src };
}

/// An attached document's extracted text by name, else the workspace file.
fn fileText(c: *Ctx, store: *files.Store, name: []const u8) ![]const u8 {
    for (try store.attached(c.arena, c.conversation)) |f| if (std.mem.eql(u8, f.name, name)) return store.text(c.arena, f.id);
    const raw = try store.readWorkspace(c.arena, c.conversation, name, 64 << 20);
    return extract.text(c.arena, c.env.io, name, raw, null);
}

fn readFile(_: *const Tool, c: *Ctx, args: Obj) anyerror!tool.Result {
    const a = c.arena;
    const store = c.env.store orelse return error.NoFileStore;
    const name = try need(args, "name");
    const text = try fileText(c, store, name);
    const total = std.mem.count(u8, text, "\n") + 1;
    const first: usize = @intCast(@max(1, tool.int(args, "offset") orelse 1));
    const limit: usize = @intCast(@max(1, tool.int(args, "limit") orelse 400));
    var it = std.mem.splitScalar(u8, text, '\n');
    var out: std.ArrayList(u8) = .empty;
    var line: usize = 1;
    while (it.next()) |l| : (line += 1) {
        if (line < first) continue;
        if (line >= first + limit) break;
        try out.appendSlice(a, l);
        try out.append(a, '\n');
    }
    const last = @min(total, first + limit - 1);
    return .{ .text = try std.fmt.allocPrint(a, "{s} lines {d}-{d} of {d}:\n{s}", .{ name, first, last, total, out.items }), .summary = try std.fmt.allocPrint(a, "Read {s}", .{name}) };
}

fn searchFiles(_: *const Tool, c: *Ctx, args: Obj) anyerror!tool.Result {
    const a = c.arena;
    const store = c.env.store orelse return error.NoFileStore;
    const q = try need(args, "query");
    var list: std.ArrayList(bm25.Chunk) = .empty;
    for (try store.attached(a, c.conversation)) |f| try bm25.chunks(a, f.name, try store.text(a, f.id), 1500, &list);
    const top = try bm25.search(a, list.items, q, 5);
    if (top.len == 0) return .{ .text = "No passages match.", .summary = "No matches" };
    var out: std.ArrayList(u8) = .empty;
    for (top) |h| try out.print(a, "[{s}, from line {d}]\n{s}\n\n", .{ h.doc, h.line, h.text });
    return .{ .text = out.items, .summary = try std.fmt.allocPrint(a, "{d} passages", .{top.len}) };
}

fn runCode(_: *const Tool, c: *Ctx, args: Obj) anyerror!tool.Result {
    const a = c.arena;
    const store = c.env.store orelse return error.NoFileStore;
    const io = c.env.io orelse return error.NoIo;
    const lang = std.meta.stringToEnum(sandbox.Language, try need(args, "language")) orelse return error.BadLanguage;
    // no conversation (a plain API call): a throwaway workspace, never another's
    const temp = c.conversation.len == 0;
    const work = if (temp) try tempDir(a, io) else try store.workspace(a, c.conversation);
    defer if (temp) std.Io.Dir.cwd().deleteTree(io, work) catch {};
    var r = sandbox.run(a, io, .{ .workspace = work, .language = lang, .code = try need(args, "code") }) catch |e| switch (e) {
        error.BwrapMissing => return .{ .ok = false, .text = sandbox.missing_hint, .summary = "No sandbox" },
        else => return e,
    };
    if (temp) r.files = r.files[0..0];
    const out = try a.alloc(tool.FileOut, r.files.len);
    for (r.files, out) |f, *o| o.* = .{ .name = f.name, .url = try std.fmt.allocPrint(a, "/zinc/files/w/{s}/{s}", .{ c.conversation, f.name }) };
    var w: std.Io.Writer.Allocating = .init(a);
    try w.writer.print("exit code {d}", .{r.exit_code});
    if (r.timed_out) try w.writer.writeAll(" (time limit)");
    if (r.killed_oom) try w.writer.writeAll(" (likely out of memory)");
    try w.writer.print("\nstdout:\n{s}\nstderr:\n{s}", .{ r.stdout, r.stderr });
    if (r.truncated) try w.writer.writeAll("\n[output cut]");
    if (r.quota_full) try w.writer.writeAll("\n[the workspace is at its 1 GiB quota: runs cannot write until files are deleted]");
    if (r.files.len > 0) try w.writer.writeAll("\nnew or changed workspace files (shown to the user):");
    for (r.files) |f| try w.writer.print(" {s}", .{f.name});
    const text = try tool.clip(a, w.written(), c.env.max_result);
    return .{ .ok = r.exit_code == 0, .text = text, .summary = try std.fmt.allocPrint(a, "Exit {d} in {d} ms", .{ r.exit_code, r.ms }), .files = out };
}

fn tempDir(a: std.mem.Allocator, io: std.Io) ![]const u8 {
    var rnd: [8]u8 = undefined;
    io.random(&rnd);
    const p = try std.fmt.allocPrint(a, "{s}/zinc-ws-{x}", .{ std.mem.span(std.c.getenv("TMPDIR") orelse "/tmp"), rnd });
    try std.Io.Dir.cwd().createDir(io, p, .fromMode(0o700));
    return p;
}

/// Register the manager's tools, already named mcp__<server>__<tool> (gated: they ask
/// after untrusted content in auto mode). Names and schemas live in `arena`.
pub fn addMcp(reg: *tool.Registry, arena: std.mem.Allocator, m: *mcp.Manager) !void {
    const defs = try m.listTools();
    defer mcp.freeTools(m.a, defs);
    for (defs) |d| try reg.add(.{ .name = try arena.dupe(u8, d.name), .description = try arena.dupe(u8, d.description), .schema = try arena.dupe(u8, if (d.schema_json.len > 2) d.schema_json else "{\"type\":\"object\"}"), .verb = "Calling", .untrusted = true, .gated = true, .ctx = m, .call = mcpCall });
}

fn mcpCall(t: *const Tool, c: *Ctx, args: Obj) anyerror!tool.Result {
    const m: *mcp.Manager = @ptrCast(@alignCast(t.ctx.?));
    const r = try m.call(t.name, try std.json.Stringify.valueAlloc(c.arena, std.json.Value{ .object = args }, .{}));
    defer r.deinit(m.a);
    return .{ .ok = !r.is_error, .text = try c.arena.dupe(u8, try tool.clip(c.arena, r.text, c.env.max_result)), .summary = if (r.is_error) "Error" else "Done" };
}

test {
    _ = @import("builtins_test.zig");
}
