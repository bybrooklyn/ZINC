//! Importance of each expert input column: the mean square of what the expert actually
//! sees (the MoE input for gate_up, the activation for down), gathered by running the
//! original model over calibration text. The quantizer weights its errors by it.
const std = @import("std");

pub const Calib = struct {
    gpa: std.mem.Allocator,
    layers: usize,
    experts: usize,
    hidden: usize,
    inter: usize,
    gu: []f32, // [L][E][H] sum of x^2 over tokens routed to the expert
    dn: []f32, // [L][E][I] sum of act^2
    n: []u32, // [L][E] tokens routed
    all: []f32, // [L][H] sum of x^2 over every token
    tokens: []u32, // [L]
    /// [L][E][I] sum of (routing weight * act)^2, gathered only when the caller allocates it
    /// (from gpa; not saved). zn expert-ladder weighs each expert's error by it.
    dnw: []f32 = &.{},

    pub fn init(gpa: std.mem.Allocator, layers: usize, experts: usize, hidden: usize, inter: usize) !Calib {
        const z = struct {
            fn f(comptime T: type, a: std.mem.Allocator, n: usize) ![]T {
                const s = try a.alloc(T, n);
                @memset(s, 0);
                return s;
            }
        }.f;
        return .{
            .gpa = gpa,
            .layers = layers,
            .experts = experts,
            .hidden = hidden,
            .inter = inter,
            .gu = try z(f32, gpa, layers * experts * hidden),
            .dn = try z(f32, gpa, layers * experts * inter),
            .n = try z(u32, gpa, layers * experts),
            .all = try z(f32, gpa, layers * hidden),
            .tokens = try z(u32, gpa, layers),
        };
    }

    pub fn deinit(self: *Calib) void {
        self.gpa.free(self.gu);
        self.gpa.free(self.dn);
        self.gpa.free(self.n);
        self.gpa.free(self.all);
        self.gpa.free(self.tokens);
        if (self.dnw.len > 0) self.gpa.free(self.dnw);
    }

    fn addSq(dst: []f32, x: []const f32) void {
        for (dst, x) |*d, v| d.* += v * v;
    }

    pub fn addToken(self: *Calib, li: usize, x: []const f32) void {
        addSq(self.all[li * self.hidden ..][0..self.hidden], x);
        self.tokens[li] += 1;
    }

    pub fn addGateUp(self: *Calib, li: usize, e: usize, x: []const f32) void {
        const i = li * self.experts + e;
        addSq(self.gu[i * self.hidden ..][0..self.hidden], x);
        self.n[i] += 1;
    }

    pub fn addDown(self: *Calib, li: usize, e: usize, act: []const f32) void {
        addSq(self.dn[(li * self.experts + e) * self.inter ..][0..self.inter], act);
    }

    /// addDown's sum, each activation scaled by the token's routing weight w (when dnw is set).
    pub fn addDownWeighted(self: *Calib, li: usize, e: usize, w: f32, act: []const f32) void {
        if (self.dnw.len == 0) return;
        for (self.dnw[(li * self.experts + e) * self.inter ..][0..self.inter], act) |*d, v| d.* += w * w * v * v;
    }

    /// Pseudo-tokens of the layer average mixed into each expert's own statistics.
    const prior = 8;

    /// Importance for expert e's gate_up rows (H) or down rows (I), scaled to mean 1.
    pub fn importance(self: *const Calib, li: usize, e: usize, down: bool, out: []f32) void {
        const i = li * self.experts + e;
        const ne: f32 = @floatFromInt(self.n[i]);
        if (!down) {
            const own = self.gu[i * self.hidden ..][0..self.hidden];
            const lay = self.all[li * self.hidden ..][0..self.hidden];
            const nl: f32 = @floatFromInt(@max(1, self.tokens[li]));
            for (out, own, lay) |*o, s, l| o.* = (s + prior * l / nl) / (ne + prior);
        } else {
            // the layer's down average over experts stands in for the prior
            const own = self.dn[i * self.inter ..][0..self.inter];
            @memset(out, 0);
            var cnt: f32 = 0;
            for (0..self.experts) |k| {
                for (out, self.dn[(li * self.experts + k) * self.inter ..][0..self.inter]) |*o, v| o.* += v;
                cnt += @floatFromInt(self.n[li * self.experts + k]);
            }
            for (out, own) |*o, s| o.* = (s + prior * o.* / @max(1, cnt)) / (ne + prior);
        }
        var mean: f64 = 0;
        for (out) |v| mean += v;
        mean /= @floatFromInt(out.len);
        const inv: f32 = if (mean > 0) @floatCast(1.0 / mean) else 1;
        for (out) |*v| v.* = @max(v.* * inv, 1e-3);
    }

    const Header = extern struct {
        magic: [4]u8 = "Q4ZC".*,
        version: u32 = 1,
        layers: u32,
        experts: u32,
        hidden: u32,
        inter: u32,
        fingerprint: u64,
    };

    pub fn save(self: *const Calib, io: std.Io, path: []const u8, fingerprint: u64) !void {
        const f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
        defer f.close(io);
        const h: Header = .{ .layers = @intCast(self.layers), .experts = @intCast(self.experts), .hidden = @intCast(self.hidden), .inter = @intCast(self.inter), .fingerprint = fingerprint };
        var at: usize = 0;
        for ([_][]const u8{ std.mem.asBytes(&h), std.mem.sliceAsBytes(self.gu), std.mem.sliceAsBytes(self.dn), std.mem.sliceAsBytes(self.n), std.mem.sliceAsBytes(self.all), std.mem.sliceAsBytes(self.tokens) }) |part| {
            try f.writePositionalAll(io, part, at);
            at += part.len;
        }
    }

    /// Read a file from `save`; error.BadCalib if it is for another model.
    pub fn load(gpa: std.mem.Allocator, bytes: []const u8, layers: usize, experts: usize, hidden: usize, inter: usize, fingerprint: u64) !Calib {
        if (bytes.len < @sizeOf(Header)) return error.BadCalib;
        const h = std.mem.bytesToValue(Header, bytes[0..@sizeOf(Header)]);
        if (!std.mem.eql(u8, &h.magic, "Q4ZC") or h.version != 1 or h.layers != layers or h.experts != experts or h.hidden != hidden or h.inter != inter or h.fingerprint != fingerprint) return error.BadCalib;
        var c = try init(gpa, layers, experts, hidden, inter);
        errdefer c.deinit();
        var at: usize = @sizeOf(Header);
        inline for (.{ "gu", "dn", "n", "all", "tokens" }) |name| {
            const dst = std.mem.sliceAsBytes(@field(c, name));
            if (bytes.len < at + dst.len) return error.BadCalib;
            @memcpy(dst, bytes[at..][0..dst.len]);
            at += dst.len;
        }
        if (at != bytes.len) return error.BadCalib;
        // sums of squares: finite and not negative, or importance turns NaN
        for ([_][]const f32{ c.gu, c.dn, c.all }) |s| {
            for (s) |v| if (!std.math.isFinite(v) or v < 0) return error.BadCalib;
        }
        return c;
    }
};

test "calib load: wrong version and non-finite statistics are refused" {
    const a = std.testing.allocator;
    var c = try Calib.init(a, 1, 2, 3, 4);
    defer c.deinit();
    const h: Calib.Header = .{ .layers = 1, .experts = 2, .hidden = 3, .inter = 4, .fingerprint = 9 };
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    for ([_][]const u8{ std.mem.asBytes(&h), std.mem.sliceAsBytes(c.gu), std.mem.sliceAsBytes(c.dn), std.mem.sliceAsBytes(c.n), std.mem.sliceAsBytes(c.all), std.mem.sliceAsBytes(c.tokens) }) |p| try buf.appendSlice(a, p);
    const b = buf.items;
    var ok = try Calib.load(a, b, 1, 2, 3, 4, 9);
    ok.deinit();

    b[4] = 2; // version
    try std.testing.expectError(error.BadCalib, Calib.load(a, b, 1, 2, 3, 4, 9));
    b[4] = 1;
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -1 }) |v| {
        @memcpy(b[@sizeOf(Calib.Header)..][0..4], std.mem.asBytes(&v)); // gu[0]
        try std.testing.expectError(error.BadCalib, Calib.load(a, b, 1, 2, 3, 4, 9));
    }
}
