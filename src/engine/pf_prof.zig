//! ZINC_PF_PROF=1: GPU time of a prefill by part, from timed events on the kernels' stream
//! (mark(c): the time since the last mark went to c, idle waits for the host included) and
//! on the expert copy stream (copy busy time). Printed when prefill_dev.run ends.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;

pub const Cat = enum { start, embed, ple, hyper, gdn_mm, gdn, attn_mm, attn_cpu, attn, moe_mm, route, xwait, xker, xcpu, xsum, out };

const cap = 4096;
var on_: ?bool = null;
var ev: [cap]hal.Event = @splat(null);
var cat: [cap]Cat = undefined;
var n: usize = 0;
var stream: hal.Stream = null;
var cev: [2 * cap]hal.Event = @splat(null); // copy stream: start, end pairs
var nc: usize = 0;
var tot: [std.enums.values(Cat).len]f64 = @splat(0);
var copy_ms: f64 = 0;
var copies: usize = 0;

pub fn on() bool {
    if (on_ == null) on_ = std.c.getenv("ZINC_PF_PROF") != null;
    return on_.?;
}

/// A prefill starts on stream s.
pub fn begin(s: hal.Stream) void {
    if (!on()) return;
    stream = s;
    tot = @splat(0);
    copy_ms = 0;
    copies = 0;
    n = 0;
    nc = 0;
    mark(.start);
}

pub fn mark(c: Cat) void {
    if (!on() or stream == null or n == cap) return;
    if (ev[n] == null) ev[n] = B.createTimedEvent();
    B.recordEvent(ev[n], stream) catch return;
    cat[n] = c;
    n += 1;
}

/// Around a piece's copy on the copy stream (start, then end).
pub fn copyMark(s: hal.Stream) void {
    if (!on() or stream == null or nc == cev.len) return;
    if (cev[nc] == null) cev[nc] = B.createTimedEvent();
    B.recordEvent(cev[nc], s) catch return;
    nc += 1;
}

/// After a sync: fold the marks so far into the totals.
pub fn fold() void {
    if (!on() or n == 0) return;
    B.syncEvent(ev[n - 1]) catch {};
    for (1..n) |i| tot[@backingInt(cat[i])] += B.elapsedMs(ev[i - 1], ev[i]);
    const last = ev[n - 1]; // the next interval's start (a temp: a destructure aliases)
    ev[n - 1] = ev[0];
    ev[0] = last;
    cat[0] = cat[n - 1];
    n = 1;
    var i: usize = 0;
    while (i + 1 < nc) : (i += 2) {
        B.syncEvent(cev[i + 1]) catch {};
        copy_ms += B.elapsedMs(cev[i], cev[i + 1]);
        copies += 1;
    }
    nc = 0;
}

pub fn report(tokens: usize) void {
    if (!on()) return;
    fold();
    var sum: f64 = 0;
    for (tot) |t| sum += t;
    std.debug.print("pf prof ({d} tokens, GPU stream {d:.1} ms):", .{ tokens, sum });
    for (std.enums.values(Cat), tot) |c, t| if (t > 0) std.debug.print(" {s} {d:.1}", .{ @tagName(c), t });
    std.debug.print("; copy stream busy {d:.1} ms ({d} pieces)\n", .{ copy_ms, copies });
    stream = null;
}
