//! The benchmark runner on fixture data with a scripted client (no server, no model).
const std = @import("std");
const bench = @import("bench.zig");
const client = @import("client.zig");
const man = @import("manifest.zig");
const t = std.testing;

/// Replies by a substring of the last user message; tool calls for BFCL.
const Script = struct {
    last_error: []const u8 = "",
    asked: usize = 0,

    pub fn chat(s: *Script, _: std.mem.Allocator, msgs: []const client.Msg, o: client.Opts) !client.Reply {
        s.asked += 1;
        const q = msgs[msgs.len - 1].content orelse "";
        if (o.tools != null) {
            const right = [_]client.Call{.{ .name = "geo_area", .arguments = "{\"base\":10}" }};
            const wrong = [_]client.Call{.{ .name = "geo_area", .arguments = "{\"base\":3}" }};
            return .{ .calls = if (std.mem.indexOf(u8, q, "base 10") != null) &right else &wrong, .finish = "tool_calls", .tokens = 9 };
        }
        if (std.mem.indexOf(u8, q, "eggs") != null) return .{ .content = "16 - 3 = 13\nAnswer: 13", .finish = "stop", .tokens = 12 };
        if (std.mem.indexOf(u8, q, "boom") != null) return error.Http;
        return .{ .content = "Answer: 1", .finish = "length", .tokens = 50 };
    }

    pub fn count(_: *Script, _: std.mem.Allocator, text: []const u8) !usize {
        return text.len / 4;
    }
};

const manifest_json =
    \\{"v":1,"seed":5,"datasets":[
    \\{"name":"gsm8k_test","file":"g.jsonl","sha256":"x","url":"u"},
    \\{"name":"bfcl_simple","file":"b.json","sha256":"x","url":"u"},
    \\{"name":"bfcl_simple_answers","file":"ba.json","sha256":"x","url":"u"}],
    \\"suites":{"gsm8k":{"quick":2,"ids":["gsm8k/0","gsm8k/1","gsm8k/2"]},
    \\"bfcl_simple":{"quick":2,"ids":["s1","s0"]},
    \\"ruler":{"lengths":[1024,65536],"full":[1,1],"quick":[1,1]}}}
;

test "bench: suites scored from fixture data through a scripted client" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ t.TmpDir.parent_dir_path, tmp.sub_path });
    try tmp.dir.createDirPath(t.io, "data");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "data/g.jsonl", .data =
        \\{"question":"16 eggs, 3 eaten?","answer":"#### 13"}
        \\{"question":"boom","answer":"#### 2"}
        \\{"question":"other","answer":"#### 7"}
        \\
    });
    const fns = "\"function\":[{\"name\":\"geo.area\",\"parameters\":{\"type\":\"dict\",\"properties\":{\"base\":{\"type\":\"integer\"}},\"required\":[\"base\"]}}]";
    try tmp.dir.writeFile(t.io, .{ .sub_path = "data/b.json", .data = "{\"id\":\"s0\",\"question\":[[{\"role\":\"user\",\"content\":\"base 10\"}]]," ++ fns ++ "}\n{\"id\":\"s1\",\"question\":[[{\"role\":\"user\",\"content\":\"base 5\"}]]," ++ fns ++ "}\n" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "data/ba.json", .data = "{\"id\":\"s0\",\"ground_truth\":[{\"geo.area\":{\"base\":[10]}}]}\n{\"id\":\"s1\",\"ground_truth\":[{\"geo.area\":{\"base\":[5]}}]}\n" });

    var s: Script = .{};
    var w: std.Io.Writer.Allocating = .init(a);
    var x: bench.Ctx(Script) = .{ .io = t.io, .a = a, .c = &s, .m = try man.parse(a, manifest_json), .dir = dir, .o = .{ .only = "gsm8k,bfcl_simple,ruler" }, .out = &w.writer, .n_ctx = 4096 };
    const cats = try x.every();
    // quick: the first two ids of each suite
    try t.expectEqualStrings("gsm8k", cats[0].name);
    try t.expectEqual(@as(usize, 1), cats[0].n); // gsm8k/1 failed to run
    try t.expectEqual(@as(usize, 1), cats[0].pass);
    try t.expectEqual(@as(usize, 1), cats[0].errors);
    try t.expectEqualStrings("bfcl_simple", cats[1].name);
    try t.expectEqual(@as(usize, 2), cats[1].n);
    try t.expectEqual(@as(usize, 1), cats[1].pass);
    try t.expectEqualStrings("s1", cats[1].fail[0]);
    // ruler: three tasks at 1K, all wrong; 64K skipped for the context
    try t.expectEqualStrings("ruler_1k", cats[2].name);
    try t.expectEqual(@as(usize, 3), cats[2].n);
    try t.expectEqual(@as(usize, 0), cats[2].pass);
    try t.expect(cats[3].skipped.len > 0);
    const o = cats[cats.len - 1];
    try t.expectEqualStrings("overall", o.name);
    try t.expectEqual(@as(usize, 6), o.n);
    try t.expectEqual(@as(usize, 2), o.pass);
    try t.expect(o.lo > 0.05 and o.lo < o.hi and o.hi < 0.8);
    // every reply is traced
    try t.expectEqual(@as(usize, 6), std.mem.count(u8, x.trace.items, "\n"));
    // full: all three gsm8k ids
    x.o = .{ .quick = false, .only = "gsm8k" };
    try t.expectEqual(@as(usize, 2), (try x.every())[0].n);

    // the real client against a canned HTTP server: one reply for every request
    const fake = @import("../tools/fake_server.zig");
    var srv: fake.Server = .{ .sock = undefined, .port = 0, .replies = &.{.{ .path = "/v1/chat/completions", .ctype = "application/json", .body =
        \\{"choices":[{"message":{"role":"assistant","content":"so\nAnswer: 13"},"finish_reason":"stop"}],"usage":{"prompt_tokens":20,"completion_tokens":5}}
    }} };
    try srv.start();
    defer srv.stop();
    var c: client.Client = .{ .port = srv.port, .timeout_s = 10 };
    var y: bench.Ctx(client.Client) = .{ .io = t.io, .a = a, .c = &c, .m = x.m, .dir = dir, .o = .{ .quick = false, .only = "gsm8k" }, .out = &w.writer, .n_ctx = 4096 };
    const g = (try y.every())[0];
    try t.expectEqual(@as(usize, 3), g.n);
    try t.expectEqual(@as(usize, 1), g.pass);
    try t.expectEqual(@as(usize, 15), g.tokens);
}
