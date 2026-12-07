//! Where a streamed reply is shown: thinking collapsed to one live line (or shown dim),
//! the answer through the Markdown renderer. Implements turn.Sink.
const std = @import("std");
const Renderer = @import("render.zig").Renderer;
const Sink = @import("turn.zig").Sink;
const text = @import("text.zig");

pub const Display = struct {
    out: *std.Io.Writer,
    io: std.Io,
    color: bool,
    width: usize = 80,
    show_thinking: bool = false,
    /// polled once a token: true stops the reply (Ctrl+C)
    poll: ?struct { ctx: *anyopaque, f: *const fn (*anyopaque) bool } = null,

    md: Renderer = undefined,
    dim: Renderer = undefined,
    think: enum { none, live, shown, done } = .none,
    think_bytes: usize = 0,
    think_start: std.Io.Timestamp = undefined,
    preview: [160]u8 = undefined,
    pn: usize = 0,
    started: bool = false,

    pub fn sink(d: *Display) Sink {
        return .{ .ctx = d, .thinking = onThinking, .text = onText, .stop = onStop };
    }

    pub fn begin(d: *Display) void {
        d.md = .{ .out = d.out, .color = d.color, .width = d.width };
        d.dim = .{ .out = d.out, .color = d.color, .width = d.width, .markdown = false, .base = "\x1b[2;3m" };
        d.think = .none;
        d.think_bytes = 0;
        d.pn = 0;
        d.started = false;
    }

    /// After the reply (or a failed one): close what is open.
    pub fn end(d: *Display) !void {
        try d.closeThinking();
        try d.md.finish();
        try d.out.flush();
    }

    fn cast(ctx: *anyopaque) *Display {
        return @ptrCast(@alignCast(ctx));
    }

    fn onStop(ctx: *anyopaque) bool {
        const d = cast(ctx);
        const p = d.poll orelse return false;
        return p.f(p.ctx);
    }

    fn onThinking(ctx: *anyopaque, bytes: []const u8) !void {
        const d = cast(ctx);
        if (d.think == .none) {
            d.think_start = std.Io.Timestamp.now(d.io, .awake);
            d.think = if (d.show_thinking) .shown else .live;
            if (d.think == .live and d.color) try d.out.writeAll("\x1b[2m∴ thinking…\x1b[0m");
        }
        if (d.think == .done) return;
        const before = d.think_bytes;
        d.think_bytes += bytes.len;
        for (bytes) |b| if (d.pn < d.preview.len) {
            const c: u8 = if (b == '\n' or b == '\t') ' ' else b;
            if (!(c == ' ' and (d.pn == 0 or d.preview[d.pn - 1] == ' '))) {
                d.preview[d.pn] = c;
                d.pn += 1;
            }
        };
        if (d.think == .shown) {
            try d.dim.feed(bytes);
        } else if (d.color and before / 256 != d.think_bytes / 256) {
            try d.out.print("\r\x1b[2K\x1b[2m∴ thinking… {d:.1}s, {d} chars\x1b[0m", .{ d.seconds(), d.think_bytes });
        }
        try d.out.flush();
    }

    fn onText(ctx: *anyopaque, bytes: []const u8) !void {
        const d = cast(ctx);
        try d.closeThinking();
        var b = bytes;
        if (!d.started) { // the blank lines after </think>
            b = std.mem.trimStart(u8, b, " \n\r\t");
            if (b.len == 0) return;
            d.started = true;
        }
        try d.md.feed(b);
        try d.out.flush();
    }

    fn seconds(d: *const Display) f64 {
        const ns = d.think_start.durationTo(std.Io.Timestamp.now(d.io, .awake)).nanoseconds;
        return @as(f64, @floatFromInt(ns)) / 1e9;
    }

    fn closeThinking(d: *Display) !void {
        switch (d.think) {
            .none, .done => return,
            .shown => {
                try d.dim.finish();
                try d.out.writeAll("\n");
            },
            .live => if (d.color) {
                const room = @max(d.width, 40) - 30;
                var cut = text.completePrefix(d.preview[0..d.pn]);
                var w: usize = 0;
                var i: usize = 0;
                while (i < cut.len and w < room) : (i = text.next(cut, i)) w += text.seqWidth(cut[i..text.next(cut, i)]);
                const more = i < cut.len or d.pn == d.preview.len;
                cut = cut[0..i];
                try d.out.print("\r\x1b[2K\x1b[2m∴ thought {d:.1}s · {s}{s}\x1b[0m  \x1b[2m(/think show)\x1b[0m\n", .{ d.seconds(), cut, if (more) "…" else "" });
            },
        }
        d.think = .done;
    }
};
