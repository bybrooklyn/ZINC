//! Manual mode: a call waits here until POST /zinc/tools/approve decides it. Tool ids are
//! unique for the server's life, so a decision finds its call by id alone.
const std = @import("std");

pub const Decision = enum { pending, allow, deny, always };

const Pending = struct { conversation: []const u8, name: []const u8, decision: Decision = .pending };

var lock: std.atomic.Mutex = .unlocked;
var pending: std.StringHashMapUnmanaged(*Pending) = .empty;
var always: std.StringHashMapUnmanaged(void) = .empty; // tool names, owned
var counter: std.atomic.Value(u64) = .init(0);
const gpa = std.heap.c_allocator;

fn take() void {
    while (!lock.tryLock()) std.atomic.spinLoopHint();
}

/// A new tool id ("t1", "t2", ...), unique while the server runs.
pub fn nextId(buf: []u8) []const u8 {
    return std.fmt.bufPrint(buf, "t{d}", .{counter.fetchAdd(1, .monotonic) + 1}) catch "t";
}

/// The user chose "always" for this tool name (kept until restart).
pub fn alwaysAllowed(name: []const u8) bool {
    take();
    defer lock.unlock();
    return always.contains(name);
}

pub fn allowAlways(name: []const u8) !void {
    take();
    defer lock.unlock();
    if (always.contains(name)) return;
    try always.put(gpa, try gpa.dupe(u8, name), {});
}

/// Wait for `id`'s decision. `tick` runs about every 250 ms (an error ends the wait: the
/// client left); past `timeout_ms` the call is denied.
pub fn wait(id: []const u8, conversation: []const u8, name: []const u8, timeout_ms: u64, tick_ctx: *anyopaque, tick: ?*const fn (*anyopaque) anyerror!void) !Decision {
    var p: Pending = .{ .conversation = conversation, .name = name };
    {
        take();
        defer lock.unlock();
        try pending.put(gpa, id, &p);
    }
    defer {
        take();
        _ = pending.remove(id);
        lock.unlock();
    }
    var waited: u64 = 0;
    while (true) : (waited += 50) {
        take();
        const d = p.decision;
        lock.unlock();
        if (d != .pending) {
            if (d == .always) try allowAlways(name);
            return d;
        }
        if (waited >= timeout_ms) return .deny;
        if (waited % 250 == 0) if (tick) |t| try t(tick_ctx);
        sleepMs(50);
    }
}

/// Decide `id` (from the approve endpoint). False: no such call is waiting (or it belongs
/// to another conversation).
pub fn decide(id: []const u8, conversation: ?[]const u8, d: Decision) bool {
    take();
    defer lock.unlock();
    const p = pending.get(id) orelse return false;
    if (conversation) |c| if (c.len > 0 and !std.mem.eql(u8, c, p.conversation)) return false;
    p.decision = d;
    return true;
}

pub fn sleepMs(ms: u64) void {
    const ts: std.c.timespec = .{ .sec = @intCast(ms / 1000), .nsec = @intCast((ms % 1000) * 1_000_000) };
    _ = std.c.nanosleep(&ts, null);
}

test "a waiting call gets its decision; always is remembered" {
    const T = struct {
        fn run(id: []const u8, out: *Decision) void {
            out.* = wait(id, "c1", "web_search", 5000, undefined, null) catch .deny;
        }
    };
    var buf: [16]u8 = undefined;
    const id = try std.testing.allocator.dupe(u8, nextId(&buf));
    defer std.testing.allocator.free(id);
    var got: Decision = .pending;
    const t = try std.Thread.spawn(.{}, T.run, .{ id, &got });
    while (!decide(id, "c1", .always)) sleepMs(5);
    t.join();
    try std.testing.expectEqual(Decision.always, got);
    try std.testing.expect(alwaysAllowed("web_search"));
    try std.testing.expect(!decide(id, null, .allow)); // gone once decided
    try std.testing.expectEqual(Decision.deny, try wait("tx", "c", "n", 0, undefined, null));
}
