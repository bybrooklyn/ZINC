//! `zn chat` in the conversation store the server uses (docs/29): each conversation is saved
//! after every reply, `/history` lists them, `--resume [id]` and `/history N` continue one.
const std = @import("std");
const cs = @import("../../server/conv_store.zig");
const convo_zig = @import("convo.zig");
const Chat = @import("repl.zig").Chat;
const Value = std.json.Value;

/// Write the conversation (a new one gets an id and a title from its first words).
pub fn persist(c: *Chat) !void {
    const store = c.store orelse return;
    if (c.convo.msgs.items.len == 0) return;
    var conv: cs.Conv = .{ .arena = .init(c.gpa), .id = undefined };
    defer conv.deinit();
    const a = conv.a();
    if (c.conv_id == null) {
        c.conv_id = try cs.newId(c.gpa, c.io, 'c');
        c.conv_created = cs.nowMs();
    }
    conv.id = c.conv_id.?;
    conv.created = c.conv_created;
    if (c.convo.system.len > 0) try conv.msgs.append(a, try cs.message(a, "m0", "system", c.convo.system));
    for (c.convo.msgs.items, 1..) |m, i| {
        var v = try cs.message(a, try std.fmt.allocPrint(a, "m{d}", .{i}), @tagName(m.role), m.content);
        if (m.reasoning.len > 0) try v.object.put(a, "reasoning", .{ .string = m.reasoning });
        if (m.role == .user) { // the effort, as the server's turns record it
            var st: std.json.ObjectMap = .empty;
            try st.put(a, "thinking", .{ .string = if (c.convo.effort == .off) "off" else @tagName(c.convo.effort) });
            try v.object.put(a, "settings", .{ .object = st });
        }
        if (m.image) |img| {
            var att: std.json.ObjectMap = .empty;
            try att.put(a, "kind", .{ .string = "image" });
            try att.put(a, "mime", .{ .string = m.mime });
            try att.put(a, "data", .{ .string = img });
            var list: std.json.Array = .init(a);
            try list.append(.{ .object = att });
            try v.object.put(a, "attachments", .{ .array = list });
        }
        try conv.msgs.append(a, v);
    }
    conv.title = if (c.conv_title.len > 0) c.conv_title else firstWords(c.convo);
    try store.rewrite(&conv);
}

fn firstWords(cv: convo_zig.Convo) []const u8 {
    for (cv.msgs.items) |m| if (m.role == .user) {
        var end: usize = 0;
        var n: usize = 0;
        var it = std.mem.tokenizeAny(u8, m.content, " \t\r\n");
        while (it.next()) |w| : (n += 1) {
            if (n == 6) break;
            end = @intFromPtr(w.ptr) - @intFromPtr(m.content.ptr) + w.len;
        }
        return m.content[0..cs.utf8Cut(m.content[0..end], 80)];
    };
    return "";
}

/// Continue a stored conversation: `id`, or the latest when empty.
pub fn resumeFrom(c: *Chat, id: []const u8) !void {
    const store = c.store orelse return c.fail("no conversation store", .{});
    var arena = std.heap.ArenaAllocator.init(c.gpa);
    defer arena.deinit();
    const want = if (id.len > 0) id else blk: {
        const all = try store.list(arena.allocator(), "");
        if (all.len == 0) return c.fail("no saved conversations yet", .{});
        break :blk all[0].id;
    };
    var conv = store.load(c.gpa, want) catch return c.fail("no conversation {s}", .{want});
    defer conv.deinit();
    try c.convo.clear();
    try c.convo.setSystem("");
    for (conv.msgs.items) |m| {
        const o = m.object;
        const role = cs.str(o, "role") orelse continue;
        const content = cs.str(o, "content") orelse "";
        if (std.mem.eql(u8, role, "system")) {
            try c.convo.setSystem(content);
            continue;
        }
        if (o.get("settings")) |st| if (st == .object) if (cs.str(st.object, "thinking")) |t| {
            c.convo.effort = std.meta.stringToEnum(@TypeOf(c.convo.effort), t) orelse c.convo.effort;
        };
        var msg: convo_zig.Msg = .{ .role = std.meta.stringToEnum(convo_zig.Role, role) orelse continue, .content = content, .reasoning = cs.str(o, "reasoning") orelse "" };
        if (o.get("attachments")) |atts| if (atts == .array) for (atts.array.items) |at| if (at == .object) {
            if (cs.str(at.object, "data")) |d| {
                msg.image = d;
                msg.mime = cs.str(at.object, "mime") orelse "image/png";
            }
        };
        try c.convo.add(msg);
    }
    c.newConversation();
    c.conv_id = try c.gpa.dupe(u8, conv.id);
    c.conv_title = try c.gpa.dupe(u8, conv.title);
    c.conv_created = conv.created;
    try c.note("resumed \"{s}\": {d} messages", .{ if (conv.title.len > 0) conv.title else conv.id, c.convo.msgs.items.len });
}

/// `/history`: the latest 20; `/history N` or `/history <id>` resumes one.
pub fn history(c: *Chat, arg: []const u8) !void {
    const store = c.store orelse return c.fail("no conversation store", .{});
    var arena = std.heap.ArenaAllocator.init(c.gpa);
    defer arena.deinit();
    const all = try store.list(arena.allocator(), "");
    if (arg.len > 0) {
        const n = std.fmt.parseInt(usize, arg, 10) catch return resumeFrom(c, arg);
        if (n == 0 or n > all.len) return c.fail("pick 1 to {d}", .{all.len});
        return resumeFrom(c, all[n - 1].id);
    }
    if (all.len == 0) return c.note("no saved conversations yet", .{});
    const now = cs.nowMs();
    for (all[0..@min(all.len, 20)], 1..) |e, i| {
        const mins: u64 = @intCast(@divTrunc(@max(0, now - e.updated), 60_000));
        var ab: [16]u8 = undefined;
        const age = if (mins < 60) std.fmt.bufPrint(&ab, "{d}m", .{mins}) catch "" else if (mins < 48 * 60) std.fmt.bufPrint(&ab, "{d}h", .{mins / 60}) catch "" else std.fmt.bufPrint(&ab, "{d}d", .{mins / 1440}) catch "";
        try c.note("{d:>2}. {s} · {d} messages · {s} ago · {s}", .{ i, if (e.title.len > 0) e.title else "(untitled)", e.messages, age, e.id });
    }
    try c.note("/history N continues one", .{});
}
