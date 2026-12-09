//! When the experts' RAM cannot be page-locked, pieces go up through two pinned buffers that
//! a thread fills, so the main thread never copies (memcpy ~10 GB/s against PCIe's ~24).
const std = @import("std");
const prio = @import("../gov/prio.zig");
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;

const chunk = 8 << 20;
const ring = 64; // jobs in flight at most (xpf.max_ring)

/// A piece: wait for `free` on the copy stream, copy each src to its dst, record `done`.
pub const Seg = struct { src: []const u8, dst: hal.DevPtr };
pub const Job = struct { segs: []const Seg, free: hal.Event, done: hal.Event };

pub const Stager = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    copy: hal.Stream,
    bufs: [2]hal.HostRing = .{ .{}, .{} },
    ev: [2]hal.Event = .{ null, null },
    jobs: [ring]Job = undefined,
    segs: []Seg = &.{}, // [ring][max_seg]: each job's own copy
    max_seg: usize = 0,
    pushed: std.atomic.Value(u32) = .init(0),
    recorded: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    failed: std.atomic.Value(bool) = .init(false),
    thread: ?std.Thread = null,
    step: usize = chunk, // bytes a buffer fill (tests make it small)

    pub fn init(gpa: std.mem.Allocator, io: std.Io, copy: hal.Stream, max_seg: usize) !*Stager {
        const s = try gpa.create(Stager);
        s.* = .{ .gpa = gpa, .io = io, .copy = copy, .max_seg = max_seg };
        errdefer s.deinit();
        s.segs = try gpa.alloc(Seg, ring * max_seg);
        for (&s.bufs, &s.ev) |*b, *e| {
            b.* = try B.allocHostRing(chunk);
            e.* = B.createEvent() orelse return error.GpuEventFailed;
        }
        s.thread = try std.Thread.spawn(.{}, run, .{s});
        return s;
    }

    pub fn deinit(s: *Stager) void {
        if (s.thread) |t| {
            s.stop.store(true, .release);
            _ = s.pushed.fetchAdd(1, .release); // wakes a wait on the old count
            s.io.futexWake(u32, &s.pushed.raw, 1);
            t.join();
        }
        B.syncStream(s.copy) catch {};
        for (&s.bufs, s.ev) |*b, e| {
            if (b.host_ptr != null) B.freeHostRing(b);
            if (e != null) B.destroyEvent(e);
        }
        s.gpa.free(s.segs);
        s.gpa.destroy(s);
    }

    /// Queue a job (its free event already recorded); returns its number.
    pub fn push(s: *Stager, j: Job) u32 {
        const n = s.pushed.load(.monotonic);
        const own = s.segs[n % ring * s.max_seg ..][0..j.segs.len];
        @memcpy(own, j.segs);
        s.jobs[n % ring] = .{ .segs = own, .free = j.free, .done = j.done };
        s.pushed.store(n + 1, .release);
        s.io.futexWake(u32, &s.pushed.raw, 1);
        return n;
    }

    /// Until job `n`'s done event is recorded.
    pub fn wait(s: *Stager, n: u32) !void {
        while (true) {
            const r = s.recorded.load(.acquire);
            if (r > n) break;
            s.io.futexWaitUncancelable(u32, &s.recorded.raw, r);
        }
        if (s.failed.load(.acquire)) return error.GpuTransferFailed;
    }

    fn run(s: *Stager) void {
        _ = prio.set(.helper);
        var done: u32 = 0;
        var hb: usize = 0;
        while (true) {
            while (s.pushed.load(.acquire) == done) s.io.futexWaitUncancelable(u32, &s.pushed.raw, done);
            if (s.stop.load(.acquire)) return;
            s.one(s.jobs[done % ring], &hb) catch s.failed.store(true, .release);
            done += 1;
            s.recorded.store(done, .release);
            s.io.futexWake(u32, &s.recorded.raw, std.math.maxInt(u32));
        }
    }

    fn one(s: *Stager, j: Job, hb: *usize) !void {
        try B.waitEvent(s.copy, j.free);
        for (j.segs) |sg| {
            const src = sg.src;
            const dst = sg.dst;
            var off: usize = 0;
            while (off < src.len) {
                const n = @min(s.step, chunk, src.len - off);
                try B.syncEvent(s.ev[hb.*]); // that buffer's last upload is done
                const buf: [*]u8 = @ptrCast(s.bufs[hb.*].host_ptr.?);
                @memcpy(buf[0..n], src[off..][0..n]);
                try B.upload(dst + off, buf[0..n], s.copy);
                try B.recordEvent(s.ev[hb.*], s.copy);
                hb.* ^= 1;
                off += n;
            }
        }
        try B.recordEvent(j.done, s.copy);
    }
};
