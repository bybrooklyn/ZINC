//! The configured MCP servers: started at init, restarted lazily when dead, tools named
//! `mcp__<server>__<tool>`. Calls to one server are serialized; servers run in parallel.
const std = @import("std");
const mcp = @import("mcp.zig");
const rpc = @import("mcp_rpc.zig");

const retry_ms = 10_000; // a server that failed to start is retried at most this often

pub const prefix = "mcp__";

const Entry = struct {
    cfg: mcp.Config,
    client: ?*mcp.Client = null,
    err: ?anyerror = null,
    failed_at: i64 = 0,
    lock: std.Io.Mutex = .init,
};

/// [A-Za-z0-9_-]+ without "__" (that separates server and tool).
pub fn validName(s: []const u8) bool {
    if (s.len == 0 or s.len > 64 or std.mem.indexOf(u8, s, "__") != null) return false;
    for (s) |c| if (!(std.ascii.isAlphanumeric(c) or c == '-' or c == '_')) return false;
    return true;
}

pub const Manager = struct {
    a: std.mem.Allocator,
    io: std.Io,
    entries: []Entry,

    /// Starts the enabled servers; failures are kept per server (see `status`), not returned.
    /// The configs' strings must outlive the manager.
    pub fn init(a: std.mem.Allocator, io: std.Io, cfgs: []const mcp.Config) !Manager {
        const es = try a.alloc(Entry, cfgs.len);
        for (es, cfgs) |*e, c| e.* = .{ .cfg = c, .err = if (validName(c.name)) null else error.BadServerName };
        var m: Manager = .{ .a = a, .io = io, .entries = es };
        for (es) |*e| if (e.cfg.enabled and e.err == null) {
            _ = m.client(e) catch {};
        };
        return m;
    }

    pub fn deinit(m: *Manager) void {
        for (m.entries) |*e| if (e.client) |c| c.stop();
        m.a.free(m.entries);
    }

    /// Why server `name` is not running, or null when it is (or not configured).
    pub fn status(m: *Manager, name: []const u8) ?anyerror {
        for (m.entries) |*e| if (std.mem.eql(u8, e.cfg.name, name)) return e.err;
        return null;
    }

    /// The running client, (re)started if needed. Call with `e.lock` held.
    fn client(m: *Manager, e: *Entry) !*mcp.Client {
        if (e.client) |c| {
            if (!c.dead()) return c;
            c.stop();
            e.client = null;
        }
        if (e.err) |err| if (err == error.BadServerName or rpc.now(m.io) - e.failed_at < retry_ms) return err;
        const c = mcp.Client.start(m.a, m.io, e.cfg) catch |err| {
            e.err = err;
            e.failed_at = rpc.now(m.io);
            return err;
        };
        e.client = c;
        e.err = null;
        return c;
    }

    /// Every enabled server's tools, namespaced; servers that are down are left out.
    pub fn listTools(m: *Manager) ![]mcp.ToolDef {
        var out: std.ArrayList(mcp.ToolDef) = .empty;
        errdefer {
            for (out.items) |t| t.deinit(m.a);
            out.deinit(m.a);
        }
        for (m.entries) |*e| {
            if (!e.cfg.enabled) continue;
            e.lock.lockUncancelable(m.io);
            defer e.lock.unlock(m.io);
            const c = m.client(e) catch continue;
            const tools = c.listTools() catch |err| {
                e.err = err;
                continue;
            };
            defer m.a.free(tools);
            for (tools) |*t| {
                const full = try std.fmt.allocPrint(m.a, prefix ++ "{s}__{s}", .{ e.cfg.name, t.name });
                m.a.free(t.name);
                t.name = full;
            }
            try out.appendSlice(m.a, tools);
        }
        return out.toOwnedSlice(m.a);
    }

    /// Calls `mcp__<server>__<tool>`. A server that died is restarted on the next call, not
    /// this one: a tools/call it may have run is never replayed.
    pub fn call(m: *Manager, full: []const u8, args_json: []const u8) !mcp.Result {
        if (!std.mem.startsWith(u8, full, prefix)) return error.UnknownTool;
        const rest = full[prefix.len..];
        const sep = std.mem.indexOf(u8, rest, "__") orelse return error.UnknownTool;
        for (m.entries) |*e| {
            if (!e.cfg.enabled or !std.mem.eql(u8, e.cfg.name, rest[0..sep])) continue;
            e.lock.lockUncancelable(m.io);
            defer e.lock.unlock(m.io);
            const c = try m.client(e);
            return c.call(rest[sep + 2 ..], args_json) catch |err| {
                e.err = err;
                return err;
            };
        }
        return error.UnknownTool;
    }
};
