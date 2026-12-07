//! Continuous batching: one thread owns the model and serves every slot's request at once.
//! Each tick either prefills one chunk of a new prompt or steps every decoding request
//! together (batch.zig, batch_dev.zig; one alone keeps Model.step / Dev.step). Prefill and
//! decode share time evenly while both have work, so a long prompt does not stall the
//! streams. Prompts restore shared prefixes from the prefix cache, and leave one there at
//! the end of their system block or where they part from another conversation.
const std = @import("std");
const engine = @import("../engine/model.zig");
const batch = @import("../engine/batch.zig");
const BatchDev = @import("../engine/batch_dev.zig").BatchDev;
const PrefixCache = @import("../engine/prefix_cache.zig").Cache;
const sampler = @import("../tok/sampler.zig");
const Slots = @import("slots.zig").Slots;
const lane = @import("lane.zig");
const Ticket = lane.Ticket;
const Session = engine.Session;

pub const Options = struct {
    chunk: usize = 256, // prefill tokens a tick
    prefix_budget: usize = 256 << 20,
    /// A prompt's first such token (<|im_end|>) ends its shareable system block.
    boundary: ?u32 = null,
};

pub const Scheduler = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    model: *const engine.Model,
    slots: *Slots,
    opts: Options,
    bd: ?BatchDev = null,
    sc: batch.Scratch,
    cache: PrefixCache,
    queue: lane.Queue,
    lock: std.atomic.Mutex = .unlocked,
    incoming: std.ArrayList(*Ticket) = .empty,
    active: std.ArrayList(*Ticket) = .empty,
    marks: std.AutoHashMapUnmanaged(*Ticket, usize) = .empty,
    logits: []f32,
    seats: std.atomic.Value(usize) = .init(0),
    quit: std.atomic.Value(bool) = .init(false),
    hold: std.atomic.Value(bool) = .init(false), // tests: no ticks while set
    thread: ?std.Thread = null,
    owed: i64 = 0, // decode time owed to the streams after prefill chunks (ns)
    // figures for /health
    steps: u64 = 0,
    tokens: u64 = 0,
    max_batch: usize = 0,

    pub fn create(gpa: std.mem.Allocator, io: std.Io, slots: *Slots, opts: Options) !*Scheduler {
        const m = slots.model;
        const n = slots.sessions.len;
        const s = try gpa.create(Scheduler);
        errdefer gpa.destroy(s);
        var sc = try batch.Scratch.init(gpa, m, n);
        errdefer sc.deinit();
        const logits = try gpa.alloc(f32, n * m.cfg.vocab_size);
        s.* = .{ .gpa = gpa, .io = io, .model = m, .slots = slots, .opts = opts, .sc = sc, .cache = .init(gpa, opts.prefix_budget), .logits = logits, .queue = .{ .ctx = s, .submit = submit, .gpa = gpa, .io = io } };
        if (slots.settings.dev) |d| s.bd = BatchDev.init(gpa, d, m);
        return s;
    }

    pub fn destroy(s: *Scheduler) void {
        s.stop();
        if (s.bd) |*b| b.deinit();
        s.cache.deinit();
        s.sc.deinit();
        s.gpa.free(s.logits);
        s.incoming.deinit(s.gpa);
        s.active.deinit(s.gpa);
        s.marks.deinit(s.gpa);
        s.gpa.destroy(s);
    }

    pub fn start(s: *Scheduler) !void {
        s.thread = try std.Thread.spawn(.{}, loop, .{s});
    }

    pub fn stop(s: *Scheduler) void {
        const t = s.thread orelse return;
        s.quit.store(true, .release);
        t.join();
        s.thread = null;
    }

    /// For front sessions (Session.front).
    pub fn runner(s: *Scheduler) Session.Runner {
        return .{ .ctx = &s.queue, .f = lane.run };
    }

    /// A seat for one more request (as many as slots), or false.
    pub fn seat(s: *Scheduler) bool {
        var n = s.seats.load(.acquire);
        while (n < s.slots.sessions.len) {
            n = s.seats.cmpxchgWeak(n, n + 1, .acq_rel, .acquire) orelse return true;
        }
        return false;
    }

    pub fn unseat(s: *Scheduler) void {
        _ = s.seats.fetchSub(1, .acq_rel);
    }

    /// Requests handed over and not yet admitted.
    pub fn waiting(s: *Scheduler) usize {
        while (!s.lock.tryLock()) std.atomic.spinLoopHint();
        defer s.lock.unlock();
        return s.incoming.items.len;
    }

    fn submit(ctx: *anyopaque, t: *Ticket) void {
        const s: *Scheduler = @ptrCast(@alignCast(ctx));
        while (!s.lock.tryLock()) std.atomic.spinLoopHint();
        defer s.lock.unlock();
        s.incoming.append(s.gpa, t) catch {
            t.err = error.OutOfMemory;
            t.done = true;
        };
    }

    fn loop(s: *Scheduler) void {
        var idle: u6 = 0;
        while (!s.quit.load(.acquire) or s.active.items.len > 0) {
            if (!s.hold.load(.acquire) and s.tick()) {
                idle = 0;
                continue;
            }
            std.Io.sleep(s.io, .fromMicroseconds(@min(5000, @as(u64, 100) << idle)), .awake) catch {};
            idle = @min(idle + 1, 6);
        }
    }

    /// One unit of work; false when there was none.
    pub fn tick(s: *Scheduler) bool {
        s.admit();
        var i: usize = 0;
        while (i < s.active.items.len) {
            const t = s.active.items[i];
            if (t.cancel.load(.acquire)) s.finish(t) else i += 1;
        }
        var pre: ?*Ticket = null;
        var decoding: usize = 0;
        for (s.active.items) |t| {
            if (t.fed < t.prompt.len) {
                if (pre == null) pre = t;
            } else decoding += 1;
        }
        const t0 = now(s.io);
        if (pre != null and (decoding == 0 or s.owed <= 0)) {
            s.prefillChunk(pre.?, decoding == 0);
            if (decoding > 0) s.owed += @intCast(now(s.io) - t0);
            return true;
        }
        if (decoding == 0) return false;
        s.decode();
        s.owed = @max(0, s.owed - @as(i64, @intCast(now(s.io) - t0)));
        return true;
    }

    fn admit(s: *Scheduler) void {
        while (!s.lock.tryLock()) std.atomic.spinLoopHint();
        var list = s.incoming; // taken out: reuse may read the disk
        s.incoming = .empty;
        s.lock.unlock();
        defer list.deinit(s.gpa);
        var n: usize = 0; // those that wait stay at the front
        for (list.items) |t| {
            const slot = s.slots.pickIndex(t.prompt, t.images) catch |e| {
                if (e == error.AllBusy) { // a seat frees one soon
                    list.items[n] = t;
                    n += 1;
                } else s.done(t, e);
                continue;
            };
            s.begin(t, slot) catch |e| {
                s.sessionOf(slot).forget();
                s.slots.release(slot);
                s.done(t, e);
            };
        }
        if (n == 0) return;
        while (!s.lock.tryLock()) std.atomic.spinLoopHint();
        defer s.lock.unlock();
        s.incoming.insertSlice(s.gpa, 0, list.items[0..n]) catch for (list.items[0..n]) |t| s.done(t, error.OutOfMemory);
    }

    /// After each prefill chunk: a keep-alive for the client, or stop if it left.
    fn chunkDone(ctx: *anyopaque) anyerror!void {
        const t: *Ticket = @ptrCast(@alignCast(ctx));
        if (t.cancel.load(.acquire)) return error.ClientDisconnected;
        t.take();
        t.pings += 1;
        t.lock.unlock();
    }

    fn sessionOf(s: *Scheduler, slot: usize) *Session {
        return &s.slots.sessions[slot].?;
    }

    fn begin(s: *Scheduler, t: *Ticket, slot: usize) !void {
        const ss = s.sessionOf(slot);
        ss.st.dev = null; // decode steps go through batch_dev
        ss.prefixes = &s.cache;
        ss.images = t.images;
        defer ss.images = &.{};
        const r = try ss.reuse(t.prompt);
        const V = s.model.cfg.vocab_size;
        t.logits = try s.gpa.alloc(f32, V);
        errdefer s.gpa.free(t.logits);
        t.slot = slot;
        t.start = r.start;
        t.fed = r.start;
        t.reused = r.start;
        t.budget = @min(t.max_tokens, ss.max_context - t.prompt.len);
        t.t0 = now(s.io);
        try s.active.append(s.gpa, t);
        const mk = s.mark(t, slot);
        if (mk > t.fed) s.marks.put(s.gpa, t, mk) catch {};
    }

    /// Where t's prompt should leave a prefix-cache entry (0: nowhere): where it parts from
    /// another conversation, else the end of its system block.
    fn mark(s: *Scheduler, t: *const Ticket, slot: usize) usize {
        var best: usize = 0;
        for (s.slots.sessions, 0..) |*x, i| if (i != slot) if (x.*) |*o| {
            best = @max(best, lcp(o.history.items, t.prompt), lcp(o.snap_tokens.items, t.prompt));
        };
        if (best < s.cache.min_len) best = 0;
        if (best == 0) if (s.opts.boundary) |b| {
            if (std.mem.indexOfScalar(u32, t.prompt, b)) |at| best = at + 1;
        };
        if (best < s.cache.min_len or best >= t.prompt.len) return 0;
        if (t.images.len > 0 and t.images[0].start < best) return 0;
        return best;
    }

    /// Prefill t's next slice: opts.chunk tokens beside decoding streams, else a few of
    /// prefill's own chunks (pings and cancel checks after each).
    fn prefillChunk(s: *Scheduler, t: *Ticket, alone: bool) void {
        const ss = s.sessionOf(t.slot);
        const per = if (alone) 4 * @max(1, ss.st.prefill_chunk) else @max(1, s.opts.chunk);
        var end = @min(t.prompt.len, t.fed + per);
        const mk = s.marks.get(t) orelse 0;
        if (mk > t.fed and mk < end) end = mk;
        const last = end == t.prompt.len;
        if (s.bd) |*b| b.quiesce() catch |e| return s.fail(t, e);
        const pos0 = ss.st.pos;
        ss.st.chunk_hook = .{ .ctx = t, .f = chunkDone };
        defer ss.st.chunk_hook = null;
        const out = s.model.prefillFed(&ss.st, t.prompt[t.fed..end], last, null, null) catch |e| {
            if (e != error.ClientDisconnected) return s.fail(t, e);
            t.fed += ss.st.pos - pos0; // every finished chunk left a consistent state
            return s.finish(t);
        };
        t.fed = end;
        if (end == mk) {
            s.cache.put(&ss.st, t.prompt[0..end]) catch {};
            _ = s.marks.remove(t);
        }
        t.take();
        t.pings += 1;
        t.lock.unlock();
        if (!last) return;
        ss.endPrompt(t.prompt, t.start) catch |e| return s.fail(t, e);
        t.ended = true;
        if (t.budget == 0) return s.finish(t);
        @memcpy(t.logits, out.?);
        if (s.bd) |*b| b.attach(&ss.st) catch |e| return s.fail(t, e);
        t.take();
        t.prompt_ns = @max(1, now(s.io) - t.t0);
        t.lock.unlock();
    }

    /// Sample every decoding request, hand the tokens over, step those that go on.
    fn decode(s: *Scheduler) void {
        const n_max = s.slots.sessions.len;
        var sts: [64]*engine.State = undefined;
        var toks: [64]u32 = undefined;
        var who: [64]*Ticket = undefined;
        var n: usize = 0;
        // a snapshot of who decodes: finishing one changes s.active
        var all: [64]*Ticket = undefined;
        var na: usize = 0;
        for (s.active.items) |t| if (t.fed == t.prompt.len) {
            all[na] = t;
            na += 1;
        };
        for (all[0..na]) |t| {
            const tok = s.sample(t) catch |e| {
                s.fail(t, e);
                continue;
            };
            if (tok == s.model.cfg.eos_token_id or tok == t.stop_id) {
                s.finish(t);
                continue;
            }
            t.take();
            const ok = t.out.append(s.gpa, tok);
            t.lock.unlock();
            ok catch |e| {
                s.fail(t, e);
                continue;
            };
            t.produced += 1;
            s.sessionOf(t.slot).tokens_generated += 1;
            s.tokens += 1;
            if (t.produced >= t.budget) {
                t.truncated = true;
                s.finish(t);
                continue;
            }
            std.debug.assert(n < n_max);
            sts[n] = &s.sessionOf(t.slot).st;
            toks[n] = tok;
            who[n] = t;
            n += 1;
        }
        if (n == 0) return;
        s.stepAll(sts[0..n], toks[0..n], who[0..n]) catch |e| {
            for (who[0..n]) |t| s.fail(t, e);
            return;
        };
        for (who[0..n], toks[0..n]) |t, tok| s.sessionOf(t.slot).history.append(s.gpa, tok) catch |e| s.fail(t, e);
        s.steps += 1;
        s.max_batch = @max(s.max_batch, n);
    }

    fn stepAll(s: *Scheduler, sts: []*engine.State, toks: []const u32, who: []const *Ticket) !void {
        const V = s.model.cfg.vocab_size;
        if (s.bd) |*b| {
            // streams without a VRAM slot step alone; the others together
            var in: [64]*engine.State = undefined;
            var it: [64]u32 = undefined;
            var iw: [64]*Ticket = undefined;
            var k: usize = 0;
            for (sts, toks, who) |st, tok, t| {
                if (sts.len == 1 or b.where(st) == .host) {
                    @memcpy(t.logits, (try b.single(s.model, st, tok, null)).?);
                } else {
                    in[k] = st;
                    it[k] = tok;
                    iw[k] = t;
                    k += 1;
                }
            }
            if (k == 1) @memcpy(iw[0].logits, (try b.single(s.model, in[0], it[0], null)).?);
            if (k < 2) return;
            try b.step(s.model, in[0..k], it[0..k], s.logits);
            for (iw[0..k], 0..) |t, j| @memcpy(t.logits, s.logits[j * V ..][0..V]);
            return;
        }
        if (sts.len == 1) {
            @memcpy(who[0].logits, (try s.model.stepWithOutput(sts[0], toks[0], true, null)).?);
            return;
        }
        try batch.step(s.model, &s.sc, sts, toks, s.logits);
        for (who, 0..) |t, j| @memcpy(t.logits, s.logits[j * V ..][0..V]);
    }

    fn sample(s: *Scheduler, t: *Ticket) !u32 {
        if (s.slots.settings.output) |o| {
            for (o.ids, o.logits) |id, *l| l.* = t.logits[id];
            return o.ids[try sampler.sample(s.gpa, o.logits, t.params, t.prng.random())];
        }
        return sampler.sample(s.gpa, t.logits, t.params, t.prng.random());
    }

    /// End t's request (normally or cancelled): its state stays consistent for the next turn.
    fn finish(s: *Scheduler, t: *Ticket) void {
        const ss = s.sessionOf(t.slot);
        if (s.bd) |*b| b.detach(&ss.st) catch {
            ss.forget();
        };
        // a prompt cut short keeps the chunks done, so a retry resumes
        if (!t.ended and t.fed > t.start) ss.history.appendSlice(s.gpa, t.prompt[t.start..t.fed]) catch ss.forget();
        s.retire(t);
        s.done(t, null);
    }

    fn fail(s: *Scheduler, t: *Ticket, e: anyerror) void {
        const ss = s.sessionOf(t.slot);
        if (s.bd) |*b| b.detach(&ss.st) catch {};
        ss.forget();
        s.retire(t);
        s.done(t, e);
    }

    fn retire(s: *Scheduler, t: *Ticket) void {
        for (s.active.items, 0..) |x, i| if (x == t) {
            _ = s.active.orderedRemove(i);
            break;
        };
        _ = s.marks.remove(t);
        s.gpa.free(t.logits);
        t.logits = &.{};
        s.slots.release(t.slot);
    }

    /// The last touch of t: its connection may free it once done is set.
    fn done(_: *Scheduler, t: *Ticket, e: ?anyerror) void {
        t.take();
        t.err = e;
        t.done = true;
        t.lock.unlock();
    }

    /// Figures as JSON fields (no braces), for /health. Read without the scheduler's lock.
    pub fn report(s: *Scheduler, alloc: std.mem.Allocator) ![]u8 {
        return std.fmt.allocPrint(alloc, "\"batch\":{{\"steps\":{d},\"tokens\":{d},\"max_streams\":{d},\"device_batches\":{d},\"streams_without_vram\":{d}}},\"prefix_cache\":{{\"entries\":{d},\"bytes\":{d},\"budget\":{d},\"hits\":{d},\"puts\":{d},\"evictions\":{d},\"too_large\":{d}}}", .{ s.steps, s.tokens, s.max_batch, if (s.bd) |b| b.steps else 0, if (s.bd) |b| b.on_host else 0, s.cache.entries.items.len, s.cache.held, s.cache.budget, s.cache.hits, s.cache.puts, s.cache.evictions, s.cache.rejected });
    }
};

fn lcp(a: []const u32, b: []const u32) usize {
    const n = @min(a.len, b.len);
    for (0..n) |i| if (a[i] != b[i]) return i;
    return n;
}

fn now(io: std.Io) u64 {
    return @intCast(std.Io.Timestamp.now(io, .awake).nanoseconds);
}

test {
    _ = @import("scheduler_test.zig");
}
