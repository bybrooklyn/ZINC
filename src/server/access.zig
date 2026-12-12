//! Who may use the server (docs/29): loopback and Tailscale peers need no key, admin
//! included; any other peer needs the API key. Host/Origin are checked for keyless peers
//! (a DNS-rebinding guard for browsers). MCP edits and restarts need the key from every peer.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;

pub const Peer = enum { loopback, tailscale, other };
/// no_key: a route that needs the key while none is set.
pub const Verdict = enum { ok, forbidden, unauthorized, no_key };

pub fn classify4(a: [4]u8) Peer {
    if (a[0] == 127) return .loopback;
    if (a[0] == 100 and a[1] & 0xc0 == 64) return .tailscale; // 100.64.0.0/10
    return .other;
}

pub fn classify6(a: [16]u8) Peer {
    const lo: [16]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 };
    if (std.mem.eql(u8, &a, &lo)) return .loopback;
    if (std.mem.eql(u8, a[0..12], &[12]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff })) return classify4(a[12..16].*);
    if (std.mem.eql(u8, a[0..6], &[6]u8{ 0xfd, 0x7a, 0x11, 0x5c, 0xa1, 0xe4 })) return .tailscale; // fd7a:115c:a1e4::/48
    return .other;
}

/// The peer of a connected socket; AF_UNIX (tests, local tools) counts as loopback.
pub fn ofFd(fd: libc.fd_t) Peer {
    var ss: libc.sockaddr.storage = undefined;
    var len: libc.socklen_t = @sizeOf(libc.sockaddr.storage);
    if (libc.getpeername(fd, @ptrCast(&ss), &len) != 0) return .other;
    const fam = @as(*const libc.sockaddr, @ptrCast(&ss)).family;
    if (fam == libc.AF.UNIX) return .loopback;
    const p: Peer = if (fam == libc.AF.INET) classify4(@bitCast(@as(*const libc.sockaddr.in, @ptrCast(&ss)).addr)) else if (fam == libc.AF.INET6) classify6(@as(*const libc.sockaddr.in6, @ptrCast(&ss)).addr) else .other;
    return if (p == .tailscale) viaTailscale(p, localIsTailscale(fd)) else p;
}

/// A 100.64/10 source is a Tailscale peer only when it reached this machine's Tailscale
/// address: the range is also carrier-grade NAT and some cloud networks.
pub fn viaTailscale(p: Peer, local_ts: bool) Peer {
    return if (p == .tailscale and !local_ts) .other else p;
}

fn localIsTailscale(fd: libc.fd_t) bool {
    var ss: libc.sockaddr.storage = undefined;
    var len: libc.socklen_t = @sizeOf(libc.sockaddr.storage);
    if (libc.getsockname(fd, @ptrCast(&ss), &len) != 0) return false;
    const fam = @as(*const libc.sockaddr, @ptrCast(&ss)).family;
    if (fam == libc.AF.INET6) {
        const a = @as(*const libc.sockaddr.in6, @ptrCast(&ss)).addr;
        if (!std.mem.eql(u8, a[0..12], &[12]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff })) return classify6(a) == .tailscale;
        return std.meta.eql(tailscaleAddr(), a[12..16].*);
    }
    if (fam != libc.AF.INET) return false;
    const a: [4]u8 = @bitCast(@as(*const libc.sockaddr.in, @ptrCast(&ss)).addr);
    return std.meta.eql(tailscaleAddr(), a);
}

/// The access decision for one request from `peer`.
pub fn check(key: ?[]const u8, peer_in: Peer, req: []const u8) Verdict {
    const peer = effective(peer_in, req);
    if (keyRoute(req)) {
        if (peer != .other and !hostsOk(peer, req)) return .forbidden;
        const k = key orelse return .no_key;
        return if (hasKey(k, req)) .ok else .unauthorized;
    }
    if (peer != .other) return if (hostsOk(peer, req)) .ok else .forbidden;
    const k = key orelse return .forbidden; // no key set: only local and Tailscale peers
    return if (hasKey(k, req)) .ok else .unauthorized;
}

/// Who sent a request, for routes that decide more (settings_api: bind changes, MCP view).
pub const Caller = struct { peer: Peer = .other, keyed: bool = false };

pub fn caller(key: ?[]const u8, peer: Peer, req: []const u8) Caller {
    return .{ .peer = effective(peer, req), .keyed = if (key) |k| hasKey(k, req) else false };
}

/// Headers a proxy adds: the socket is then the proxy's, not the client's, so the request
/// counts as a remote peer's (the key), whatever its address or Host.
const forwarded = [_][]const u8{ "X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto", "Forwarded", "X-Real-IP", "Via" };

pub fn effective(peer: Peer, req: []const u8) Peer {
    if (peer == .other) return .other;
    var it = headers(req);
    while (it.next()) |h| for (forwarded) |n| if (std.ascii.eqlIgnoreCase(h.name, n)) return .other;
    return peer;
}

/// PUT /zinc/mcp (it names commands zn runs) and POST /zinc/admin/restart: key always.
pub fn keyRoute(req: []const u8) bool {
    const line = req[0 .. std.mem.indexOf(u8, req, "\r\n") orelse req.len];
    var it = std.mem.splitScalar(u8, line, ' ');
    const method = it.next() orelse return false;
    const target = it.next() orelse return false;
    const path = target[0 .. std.mem.indexOfScalar(u8, target, '?') orelse target.len];
    return (std.mem.eql(u8, method, "PUT") and std.mem.eql(u8, path, "/zinc/mcp")) or
        (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/zinc/admin/restart"));
}

/// `localhost`, `127.0.0.1`, `[::1]`; for Tailscale peers also a 100.64/10 literal, a
/// `*.ts.net` name or a one-label MagicDNS name. An optional `:port` (1-65535).
pub fn hostOk(peer: Peer, val: []const u8) bool {
    var host = val;
    if (std.mem.lastIndexOfScalar(u8, val, ':')) |c| if (!std.mem.endsWith(u8, val, "]")) {
        host = val[0..c];
        const p = val[c + 1 ..];
        if (p.len == 0 or p.len > 5) return false;
        for (p) |ch| if (!std.ascii.isDigit(ch)) return false;
        const n = std.fmt.parseInt(u32, p, 10) catch return false;
        if (n < 1 or n > 65535) return false;
    };
    if (std.ascii.eqlIgnoreCase(host, "localhost") or std.mem.eql(u8, host, "127.0.0.1") or std.mem.eql(u8, host, "[::1]")) return true;
    if (parse4(host)) |a| return classify4(a) == .tailscale;
    if (peer != .tailscale or host.len == 0 or host.len > 253) return false;
    for (host) |ch| if (!std.ascii.isAlphanumeric(ch) and ch != '-' and ch != '.') return false;
    return std.mem.indexOfScalar(u8, host, '.') == null or std.ascii.endsWithIgnoreCase(host, ".ts.net");
}

/// localhost, 127.0.0.1 or [::1], any port.
fn loopName(v: []const u8) bool {
    const h = if (std.mem.lastIndexOfScalar(u8, v, ':')) |c| (if (std.mem.endsWith(u8, v, "]")) v else v[0..c]) else v;
    return std.ascii.eqlIgnoreCase(h, "localhost") or std.mem.eql(u8, h, "127.0.0.1") or std.mem.eql(u8, h, "[::1]");
}

fn hostsOk(peer: Peer, req: []const u8) bool {
    var hosts: usize = 0;
    var origins: usize = 0;
    var host: []const u8 = "";
    var origin: ?[]const u8 = null;
    var it = headers(req);
    while (it.next()) |h| {
        if (std.ascii.eqlIgnoreCase(h.name, "Host")) {
            hosts += 1;
            host = h.val;
            if (!hostOk(peer, h.val)) return false;
        } else if (std.ascii.eqlIgnoreCase(h.name, "Origin")) {
            origins += 1;
            const rest = if (std.mem.startsWith(u8, h.val, "http://")) h.val[7..] else if (std.mem.startsWith(u8, h.val, "https://")) h.val[8..] else return false;
            origin = rest;
        }
    }
    // a page of this origin (or loopback to loopback): any *.ts.net (anyone's Funnel
    // site) could otherwise POST here (simple requests need no preflight)
    if (origin) |o| if (!std.ascii.eqlIgnoreCase(o, host) and !(loopName(o) and loopName(host))) return false;
    return hosts == 1 and origins <= 1;
}

/// The key in `Authorization: Bearer` or `x-api-key`, compared in constant time.
pub fn hasKey(key: []const u8, req: []const u8) bool {
    var ok = false;
    var it = headers(req);
    while (it.next()) |h| {
        var val = h.val;
        if (std.ascii.eqlIgnoreCase(h.name, "Authorization")) {
            if (val.len < 7 or !std.ascii.eqlIgnoreCase(val[0..7], "Bearer ")) continue;
            val = std.mem.trim(u8, val[7..], " \t");
        } else if (!std.ascii.eqlIgnoreCase(h.name, "x-api-key")) continue;
        if (val.len != key.len) continue;
        var diff: u8 = 0;
        for (val, key) |a, b| diff |= a ^ b;
        ok = ok or diff == 0;
    }
    return ok;
}

pub fn parse4(s: []const u8) ?[4]u8 {
    var out: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, s, '.');
    var i: usize = 0;
    while (it.next()) |part| : (i += 1) {
        if (i == 4 or part.len == 0 or part.len > 3) return null;
        for (part) |ch| if (!std.ascii.isDigit(ch)) return null;
        out[i] = std.fmt.parseInt(u8, part, 10) catch return null;
    }
    return if (i == 4) out else null;
}

const Header = struct { name: []const u8, val: []const u8 };
const HeaderIt = struct {
    lines: std.mem.SplitIterator(u8, .sequence),
    fn next(it: *HeaderIt) ?Header {
        while (it.lines.next()) |line| {
            const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
            return .{ .name = std.mem.trim(u8, line[0..colon], " \t"), .val = std.mem.trim(u8, line[colon + 1 ..], " \t") };
        }
        return null;
    }
};

fn headers(req: []const u8) HeaderIt {
    const end = std.mem.indexOf(u8, req, "\r\n\r\n") orelse req.len;
    var it: HeaderIt = .{ .lines = std.mem.splitSequence(u8, req[0..end], "\r\n") };
    _ = it.lines.next(); // request line
    return it;
}

extern "c" fn getifaddrs(out: *?*IfAddrs) c_int;
extern "c" fn freeifaddrs(p: *IfAddrs) void;
const IfAddrs = extern struct {
    next: ?*IfAddrs,
    name: [*:0]const u8,
    flags: c_uint,
    addr: ?*libc.sockaddr,
    netmask: ?*libc.sockaddr,
    ifu: ?*libc.sockaddr,
    data: ?*anyopaque,
};

/// This machine's Tailscale IPv4 address (tailscale0, else a 100.64/10 one on another
/// tailscale* or a macOS utun interface); null if none.
pub fn tailscaleAddr() ?[4]u8 {
    if (@import("builtin").os.tag == .windows) return null; // no getifaddrs: pass --host
    var list: ?*IfAddrs = null;
    if (getifaddrs(&list) != 0) return null;
    defer if (list) |l| freeifaddrs(l);
    var best: ?[4]u8 = null;
    var p = list;
    while (p) |e| : (p = e.next) {
        const sa = e.addr orelse continue;
        if (sa.family != libc.AF.INET) continue;
        const a: [4]u8 = @bitCast(@as(*const libc.sockaddr.in, @ptrCast(@alignCast(sa))).addr);
        switch (tunnel(std.mem.span(e.name), a)) {
            .exact => return a,
            .maybe => best = best orelse a,
            .no => {},
        }
    }
    return best;
}

/// 100.64/10 on eth0, wlan0 or ppp0 is carrier-grade NAT (or a cloud network): its other
/// hosts are not Tailscale peers. Only Tailscale's own interfaces count.
const Tunnel = enum { exact, maybe, no };

fn tunnel(name: []const u8, a: [4]u8) Tunnel {
    if (classify4(a) != .tailscale) return .no;
    if (std.mem.eql(u8, name, "tailscale0")) return .exact;
    return if (std.mem.startsWith(u8, name, "tailscale") or std.mem.startsWith(u8, name, "utun")) .maybe else .no;
}

test "MCP edits and restarts need the key from every peer" {
    const put = "PUT /zinc/mcp HTTP/1.1\r\nHost: localhost\r\n";
    const rst = "POST /zinc/admin/restart?x=1 HTTP/1.1\r\nHost: 100.101.1.2\r\n";
    for ([_]Peer{ .loopback, .tailscale, .other }) |p| {
        try std.testing.expectEqual(Verdict.no_key, check(null, p, put ++ "\r\n"));
        try std.testing.expectEqual(Verdict.unauthorized, check("k", p, put ++ "\r\n"));
        try std.testing.expectEqual(Verdict.ok, check("k", p, put ++ "x-api-key: k\r\n\r\n"));
    }
    try std.testing.expectEqual(Verdict.unauthorized, check("k", .tailscale, rst ++ "\r\n"));
    try std.testing.expectEqual(Verdict.ok, check("k", .tailscale, rst ++ "Authorization: Bearer k\r\n\r\n"));
    try std.testing.expectEqual(Verdict.forbidden, check("k", .loopback, "PUT /zinc/mcp HTTP/1.1\r\nHost: evil.com\r\nx-api-key: k\r\n\r\n"));
    // reads stay keyless there
    try std.testing.expectEqual(Verdict.ok, check("k", .loopback, "GET /zinc/mcp HTTP/1.1\r\nHost: localhost\r\n\r\n"));
    try std.testing.expectEqual(Verdict.ok, check(null, .loopback, "PUT /zinc/settings HTTP/1.1\r\nHost: localhost\r\n\r\n"));
}

test "a 100.64/10 address on another interface (CGNAT) is not the Tailscale address" {
    const ts: [4]u8 = .{ 100, 101, 1, 2 };
    try std.testing.expectEqual(Tunnel.exact, tunnel("tailscale0", ts));
    try std.testing.expectEqual(Tunnel.maybe, tunnel("utun4", ts));
    try std.testing.expectEqual(Tunnel.maybe, tunnel("tailscale1", ts));
    for ([_][]const u8{ "eth0", "wlan0", "ppp0", "enp5s0", "en0" }) |n| try std.testing.expectEqual(Tunnel.no, tunnel(n, ts));
    try std.testing.expectEqual(Tunnel.no, tunnel("tailscale0", .{ 192, 168, 1, 2 }));
}

test "a 100.64/10 source that did not reach the Tailscale address is not trusted" {
    try std.testing.expectEqual(Peer.other, viaTailscale(.tailscale, false));
    try std.testing.expectEqual(Peer.tailscale, viaTailscale(.tailscale, true));
    try std.testing.expectEqual(Peer.loopback, viaTailscale(.loopback, false));
}

test "peers: loopback, Tailscale v4 and v6, others" {
    try std.testing.expectEqual(Peer.loopback, classify4(.{ 127, 0, 0, 1 }));
    try std.testing.expectEqual(Peer.tailscale, classify4(.{ 100, 64, 0, 1 }));
    try std.testing.expectEqual(Peer.tailscale, classify4(.{ 100, 127, 255, 254 }));
    try std.testing.expectEqual(Peer.other, classify4(.{ 100, 128, 0, 1 }));
    try std.testing.expectEqual(Peer.other, classify4(.{ 100, 63, 0, 1 }));
    try std.testing.expectEqual(Peer.other, classify4(.{ 192, 168, 1, 5 }));
    var v6: [16]u8 = @splat(0);
    v6[15] = 1;
    try std.testing.expectEqual(Peer.loopback, classify6(v6));
    v6 = .{ 0xfd, 0x7a, 0x11, 0x5c, 0xa1, 0xe4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9 };
    try std.testing.expectEqual(Peer.tailscale, classify6(v6));
    v6[5] = 0xe5;
    try std.testing.expectEqual(Peer.other, classify6(v6));
    v6 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 100, 100, 1, 2 };
    try std.testing.expectEqual(Peer.tailscale, classify6(v6));
}

test "access: keyless for loopback and Tailscale, key for the rest" {
    const get = "GET /zinc/admin HTTP/1.1\r\n";
    const T = struct { key: ?[]const u8, peer: Peer, req: []const u8, want: Verdict };
    const cases = [_]T{
        .{ .key = null, .peer = .loopback, .req = get ++ "Host: localhost:8080\r\n\r\n", .want = .ok },
        .{ .key = "k", .peer = .loopback, .req = get ++ "Host: localhost\r\n\r\n", .want = .ok },
        .{ .key = "k", .peer = .tailscale, .req = get ++ "Host: 100.101.1.2:8080\r\n\r\n", .want = .ok },
        .{ .key = null, .peer = .tailscale, .req = get ++ "Host: box.tail1234.ts.net\r\nOrigin: http://box.tail1234.ts.net\r\n\r\n", .want = .ok },
        .{ .key = null, .peer = .tailscale, .req = get ++ "Host: evil.com\r\n\r\n", .want = .forbidden },
        .{ .key = null, .peer = .loopback, .req = get ++ "Host: box\r\n\r\n", .want = .forbidden },
        .{ .key = null, .peer = .loopback, .req = get ++ "Host: localhost\r\nOrigin: https://evil.com\r\n\r\n", .want = .forbidden },
        // a page on another origin: anyone's Funnel site (*.ts.net), another tailnet host
        .{ .key = null, .peer = .tailscale, .req = get ++ "Host: 100.101.1.2:8080\r\nOrigin: https://evil.tail99.ts.net\r\n\r\n", .want = .forbidden },
        .{ .key = null, .peer = .tailscale, .req = get ++ "Host: box:8080\r\nOrigin: http://other:8080\r\n\r\n", .want = .forbidden },
        .{ .key = null, .peer = .loopback, .req = get ++ "Host: localhost:8080\r\nOrigin: http://100.64.0.7:8080\r\n\r\n", .want = .forbidden },
        .{ .key = null, .peer = .tailscale, .req = get ++ "Host: Box:8080\r\nOrigin: http://box:8080\r\n\r\n", .want = .ok },
        .{ .key = null, .peer = .other, .req = get ++ "Host: 192.168.1.5\r\n\r\n", .want = .forbidden },
        .{ .key = "k", .peer = .other, .req = get ++ "Host: 192.168.1.5\r\n\r\n", .want = .unauthorized },
        .{ .key = "k", .peer = .other, .req = get ++ "Host: x\r\nAuthorization: Bearer k\r\n\r\n", .want = .ok },
        .{ .key = "k", .peer = .other, .req = get ++ "Host: x\r\nx-api-key: kk\r\n\r\n", .want = .unauthorized },
    };
    for (cases) |c| try std.testing.expectEqual(c.want, check(c.key, c.peer, c.req));
    try std.testing.expectEqual(@as(?[4]u8, .{ 100, 64, 1, 2 }), parse4("100.64.1.2"));
    try std.testing.expect(parse4("1.2.3") == null and parse4("1.2.3.256") == null);
}

test "a proxied request needs the key, whatever its peer or Host" {
    for ([_][]const u8{ "X-Forwarded-For: 8.8.8.8", "x-forwarded-for: 127.0.0.1", "Forwarded: for=8.8.8.8", "X-Real-IP: 8.8.8.8", "X-Forwarded-Host: box", "X-Forwarded-Proto: https", "Via: 1.1 nginx" }) |h| {
        for ([_]Peer{ .loopback, .tailscale }) |p| for ([_][]const u8{ "GET /zinc/admin", "POST /v1/chat/completions" }) |r| {
            const req = try std.mem.concat(std.testing.allocator, u8, &.{ r, " HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n", h, "\r\n\r\n" });
            defer std.testing.allocator.free(req);
            try std.testing.expectEqual(Verdict.unauthorized, check("k", p, req));
            try std.testing.expectEqual(Verdict.forbidden, check(null, p, req));
            const keyed = try std.mem.concat(std.testing.allocator, u8, &.{ req[0 .. req.len - 2], "Authorization: Bearer k\r\n\r\n" });
            defer std.testing.allocator.free(keyed);
            try std.testing.expectEqual(Verdict.ok, check("k", p, keyed));
            try std.testing.expectEqual(Peer.other, caller("k", p, req).peer);
        };
    }
}
