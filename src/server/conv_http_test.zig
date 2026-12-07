//! /zinc/conversations end to end on the tiny model over a socket: CRUD and search, turns
//! that reuse the stored prefix, a title, stop and a client that leaves keep the partial
//! reply, export/import, and the access rule.
const std = @import("std");
const http = @import("http.zig");
const hf = @import("http_fuzz.zig");
const cs = @import("conv_store.zig");
const engine = @import("../engine/model.zig");
const tiny = @import("../cli/chat/chat_test.zig").tinyTokenizer;

const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    tmp: std.testing.TmpDir,
    ckpt: engine.Checkpoint,
    model: engine.Model,
    session: engine.Session,
    store: cs.Store,
    cfg: http.ServerConfig,

    fn init(f: *Fixture) !void {
        const gpa = std.testing.allocator;
        f.arena = .init(gpa);
        const a = f.arena.allocator();
        f.tmp = std.testing.tmpDir(.{});
        f.ckpt = engine.Checkpoint.init(gpa);
        try f.ckpt.addSafetensors(engine.testdata.model);
        f.model = try engine.Model.init(gpa, &f.ckpt, engine.testdata.config);
        f.session = try engine.Session.init(gpa, &f.model, null);
        f.session.max_context = 4096;
        const tok = try a.create(@import("../tok/bpe.zig").Tokenizer);
        tok.* = try tiny(a);
        const home = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{f.tmp.sub_path});
        f.store = .{ .io = std.testing.io, .dir = try std.fmt.allocPrint(a, "{s}/.zinc/conversations", .{home}) };
        f.cfg = .{ .io = std.testing.io, .loaded_model = &f.session, .tokenizer = tok, .max_tokens = 8, .read_timeout_ms = 5000, .conv_store = &f.store, .home = home };
        try http.ignoreSigpipe(null);
    }
    fn deinit(f: *Fixture) void {
        f.session.deinit();
        f.model.deinit();
        f.ckpt.deinit();
        f.tmp.cleanup();
        f.arena.deinit();
    }
    /// The whole reply to one request (headers included).
    fn call(f: *Fixture, cfg: http.ServerConfig, method: []const u8, target: []const u8, body: []const u8) ![]const u8 {
        const a = f.arena.allocator();
        const req = try std.fmt.allocPrint(a, "{s} {s} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ method, target, body.len, body });
        const r = try hf.exchange(std.testing.allocator, cfg, req);
        defer std.testing.allocator.free(r);
        return a.dupe(u8, r);
    }
    fn json(f: *Fixture, method: []const u8, target: []const u8, body: []const u8) !std.json.Value {
        const r = try f.call(f.cfg, method, target, body);
        std.testing.expect(std.mem.startsWith(u8, r, "HTTP/1.1 200")) catch |e| {
            std.debug.print("{s} {s}: {s}\n", .{ method, target, r });
            return e;
        };
        return std.json.parseFromSliceLeaky(std.json.Value, f.arena.allocator(), r[std.mem.indexOf(u8, r, "\r\n\r\n").? + 4 ..], .{});
    }
    fn path(f: *Fixture, comptime fmt: []const u8, args: anytype) ![]const u8 {
        return std.fmt.allocPrint(f.arena.allocator(), fmt, args);
    }
};

fn stats(msg: std.json.Value) std.json.ObjectMap {
    return msg.object.get("stats").?.object;
}

test "conversations over HTTP: turns reuse the prefix, title, search, rename, export, import" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const id = (try f.json("POST", "/zinc/conversations", "{}")).object.get("id").?.string;
    const s1 = try f.call(f.cfg, "POST", try f.path("/zinc/conversations/{s}/messages", .{id}), "{\"content\":\"hello zebra\",\"settings\":{\"thinking\":\"off\"}}");
    try std.testing.expect(std.mem.indexOf(u8, s1, "text/event-stream") != null);
    try std.testing.expect(std.mem.indexOf(u8, s1, "\"type\":\"start\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, s1, "event: zinc\ndata: {\"type\":\"title\"") != null);
    try std.testing.expect(std.mem.endsWith(u8, s1, "data: [DONE]\n\n"));

    var c = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
    var msgs = c.object.get("messages").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), msgs.len);
    try std.testing.expectEqualStrings("hello zebra", msgs[0].object.get("content").?.string);
    try std.testing.expect(c.object.get("title").?.string.len > 0);
    const first = stats(msgs[1]);
    const first_prompt = first.get("prompt_n").?.integer + first.get("cache_n").?.integer;

    // the second turn starts from the first one's state (after the title, too)
    _ = try f.call(f.cfg, "POST", try f.path("/zinc/conversations/{s}/messages", .{id}), "{\"content\":\"and again\",\"settings\":{\"thinking\":\"off\"}}");
    c = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
    msgs = c.object.get("messages").?.array.items;
    try std.testing.expectEqual(@as(usize, 4), msgs.len);
    try std.testing.expect(stats(msgs[3]).get("cache_n").?.integer > first_prompt); // the reply too

    // regenerate replaces the last reply
    _ = try f.call(f.cfg, "POST", try f.path("/zinc/conversations/{s}/regenerate", .{id}), "{\"settings\":{\"thinking\":\"off\"}}");
    c = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
    try std.testing.expectEqual(@as(usize, 4), c.object.get("messages").?.array.items.len);

    const other = (try f.json("POST", "/zinc/conversations", "{\"title\":\"Groceries\"}")).object.get("id").?.string;
    try std.testing.expectEqual(@as(usize, 2), (try f.json("GET", "/zinc/conversations", "")).array.items.len);
    const hits = (try f.json("GET", "/zinc/conversations?q=ZEBRA", "")).array.items;
    try std.testing.expectEqual(@as(usize, 1), hits.len);
    try std.testing.expectEqualStrings(id, hits[0].object.get("id").?.string);
    try std.testing.expectEqual(@as(usize, 1), (try f.json("GET", "/zinc/conversations?q=grocer", "")).array.items.len);

    _ = try f.json("PATCH", try f.path("/zinc/conversations/{s}", .{id}), "{\"title\":\"Zebra chat\"}");
    const md = try f.call(f.cfg, "GET", try f.path("/zinc/conversations/{s}/export?format=md", .{id}), "");
    try std.testing.expect(std.mem.indexOf(u8, md, "# Zebra chat") != null and std.mem.indexOf(u8, md, "hello zebra") != null);
    const exp = try f.call(f.cfg, "GET", try f.path("/zinc/conversations/{s}/export?format=json", .{id}), "");
    const imported = try f.json("POST", "/zinc/conversations/import", exp[std.mem.indexOf(u8, exp, "\r\n\r\n").? + 4 ..]);
    const copy = try f.json("GET", try f.path("/zinc/conversations/{s}", .{imported.object.get("id").?.string}), "");
    try std.testing.expectEqualStrings("Zebra chat", copy.object.get("title").?.string);
    try std.testing.expectEqual(@as(usize, 4), copy.object.get("messages").?.array.items.len);
    const up = try f.json("POST", "/zinc/conversations/import", "{\"conv\":{\"id\":\"u\",\"name\":\"Up\",\"currNode\":\"b\"},\"messages\":[{\"id\":\"a\",\"role\":\"user\",\"content\":\"q\",\"parent\":null},{\"id\":\"b\",\"role\":\"assistant\",\"content\":\"r\",\"parent\":\"a\"}]}");
    try std.testing.expectEqual(@as(usize, 1), up.object.get("ids").?.array.items.len);

    _ = try f.json("DELETE", try f.path("/zinc/conversations/{s}", .{other}), "");
    try std.testing.expect(std.mem.startsWith(u8, try f.call(f.cfg, "GET", try f.path("/zinc/conversations/{s}", .{other}), ""), "HTTP/1.1 404"));
    try std.testing.expect(std.mem.startsWith(u8, try f.call(f.cfg, "GET", "/zinc/conversations/..%2fx", ""), "HTTP/1.1 404"));
}

test "conversations over HTTP: stop and a client that leaves keep the partial reply" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    var cfg = f.cfg;
    cfg.max_tokens = 4000;
    const id = (try f.json("POST", "/zinc/conversations", "{\"title\":\"t\"}")).object.get("id").?.string;
    const Stopper = struct {
        fn run(conv: []const u8, done: *std.atomic.Value(bool)) void {
            while (!done.load(.acquire)) {
                if (@import("conv_turn.zig").stop(conv)) return;
                std.Thread.yield() catch {};
            }
        }
    };
    var done: std.atomic.Value(bool) = .init(false);
    const t = try std.Thread.spawn(.{}, Stopper.run, .{ id, &done });
    const r = try f.call(cfg, "POST", try f.path("/zinc/conversations/{s}/messages", .{id}), "{\"content\":\"tell me everything\",\"settings\":{\"thinking\":\"off\"}}");
    done.store(true, .release);
    t.join();
    try std.testing.expect(std.mem.endsWith(u8, r, "data: [DONE]\n\n"));
    var c = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
    var msgs = c.object.get("messages").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), msgs.len);
    try std.testing.expect(stats(msgs[1]).get("stopped").?.bool);
    try std.testing.expect(stats(msgs[1]).get("predicted_n").?.integer < 4000);

    // the client reads the first delta and hangs up: the reply so far is stored
    const a = f.arena.allocator();
    var fds: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(0, std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &fds));
    const body = "{\"content\":\"more please\",\"settings\":{\"thinking\":\"off\"}}";
    const req = try std.fmt.allocPrint(a, "POST /zinc/conversations/{s}/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\n\r\n{s}", .{ id, body.len, body });
    try http.writeAll(fds[1], req);
    const Leaver = struct {
        fn run(fd: std.c.fd_t) void {
            var buf: [4096]u8 = undefined;
            var seen: std.ArrayList(u8) = .empty;
            defer seen.deinit(std.testing.allocator);
            while (std.mem.indexOf(u8, seen.items, "\"content\":") == null) {
                const n = std.c.read(fd, &buf, buf.len);
                if (n <= 0) break;
                seen.appendSlice(std.testing.allocator, buf[0..@intCast(n)]) catch break;
            }
            _ = std.c.close(fd);
        }
    };
    const l = try std.Thread.spawn(.{}, Leaver.run, .{fds[1]});
    http.testConnection(std.testing.allocator, cfg, fds[0]);
    l.join();
    c = try f.json("GET", try f.path("/zinc/conversations/{s}", .{id}), "");
    msgs = c.object.get("messages").?.array.items;
    try std.testing.expectEqual(@as(usize, 4), msgs.len);
    try std.testing.expect(stats(msgs[3]).get("stopped").?.bool);
    try std.testing.expect(stats(msgs[3]).get("predicted_n").?.integer < 4000);
}

test "conversations over HTTP: the access rule" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const T = struct { peer: ?@import("access.zig").Peer, key: ?[]const u8, auth: []const u8, want: []const u8 };
    const cases = [_]T{
        .{ .peer = null, .key = null, .auth = "", .want = "HTTP/1.1 200" },
        .{ .peer = .tailscale, .key = "k", .auth = "", .want = "HTTP/1.1 200" },
        .{ .peer = .other, .key = null, .auth = "", .want = "HTTP/1.1 403" },
        .{ .peer = .other, .key = "k", .auth = "", .want = "HTTP/1.1 401" },
        .{ .peer = .other, .key = "k", .auth = "Authorization: Bearer k\r\n", .want = "HTTP/1.1 200" },
    };
    for (cases) |c| for ([_][]const u8{ "/zinc/conversations", "/zinc/admin", "/zinc/settings" }) |p| {
        var cfg = f.cfg;
        cfg.test_peer = c.peer;
        cfg.api_key = c.key;
        const req = try std.fmt.allocPrint(f.arena.allocator(), "GET {s} HTTP/1.1\r\nHost: localhost\r\n{s}\r\n", .{ p, c.auth });
        const r = try hf.exchange(std.testing.allocator, cfg, req);
        defer std.testing.allocator.free(r);
        std.testing.expect(std.mem.startsWith(u8, r, c.want)) catch |e| {
            std.debug.print("{s} {any}: {s}\n", .{ p, c.peer, r });
            return e;
        };
    };
}
