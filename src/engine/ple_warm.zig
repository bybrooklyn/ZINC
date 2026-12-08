//! Prefill reads its PLE rows ahead on threads outside the pool. The table is far larger
//! than RAM, so nearly every row misses the page cache, and madvise(WILLNEED) reads
//! synchronously on a btrfs-compressed file. These threads touch the rows of the chunk
//! being computed and the next one while the pool runs the layers before PLE, and the
//! embedding rows the next chunk starts with.
const std = @import("std");
const prio = @import("../gov/prio.zig");
const ple = @import("ple.zig");
const Model = @import("model.zig").Model;
const State = @import("state.zig").State;

const n_threads = 16; // blocking direct reads: threads are the queue depth
const min_tokens = 64; // fewer (decode batches, spec rounds): not worth the threads

pub const Warm = struct {
    m: *const Model,
    io: std.Io,
    tokens: []const u32,
    before: [ple.max_hist]u32 = undefined,
    n_before: usize = 0,
    ahead: u32,
    next: std.atomic.Value(u32) = .init(0),
    limit: std.atomic.Value(u32),
    stopping: std.atomic.Value(bool) = .init(false),
    threads: [n_threads]std.Thread = undefined,
    n: usize = 0,

    /// Start reading `tokens`' rows (prefill's, `per` a chunk); false if not worth it.
    /// Rows within two chunks of the last `advance` are read.
    pub fn begin(w: *Warm, m: *const Model, st: *const State, tokens: []const u32, per: usize) bool {
        if (tokens.len < min_tokens or tokens.len >= std.math.maxInt(u32) / 2) return false;
        if (st.weight_probe != null) return false;
        const pool = st.pool orelse return false;
        const hist = for (m.layers, st.layers) |*l, *ls| {
            if (l.ple != null) break ls.ple.?.hist;
        } else return false;
        const ahead: u32 = @intCast(@min(tokens.len, 2 * per));
        w.* = .{ .m = m, .io = pool.io, .tokens = tokens, .ahead = ahead, .limit = .init(ahead) };
        @memcpy(w.before[0..hist.len], hist);
        w.n_before = hist.len;
        for (&w.threads) |*t| {
            t.* = std.Thread.spawn(.{}, worker, .{w}) catch break;
            w.n += 1;
        }
        return w.n > 0;
    }

    /// Tokens before `done` are gathered: read up to two chunks past it.
    pub fn advance(w: *Warm, done: usize) void {
        w.limit.store(@intCast(@min(w.tokens.len, done + w.ahead)), .release);
        w.io.futexWake(u32, &w.limit.raw, std.math.maxInt(u32));
    }

    pub fn stop(w: *Warm) void {
        w.stopping.store(true, .release);
        w.limit.store(std.math.maxInt(u32), .release);
        w.io.futexWake(u32, &w.limit.raw, std.math.maxInt(u32));
        for (w.threads[0..w.n]) |t| t.join();
    }

    fn worker(w: *Warm) void {
        _ = prio.set(.helper);
        const c = &w.m.cfg;
        while (true) {
            const i = w.next.fetchAdd(1, .monotonic);
            if (i >= w.tokens.len) return;
            while (true) {
                const lim = w.limit.load(.acquire);
                if (i < lim) break;
                w.io.futexWaitUncancelable(u32, &w.limit.raw, lim);
            }
            if (w.stopping.load(.acquire)) return;
            // the token's embedding row too (the chunk's first step, on the step thread)
            const e = w.m.embed;
            if (w.tokens[i] < e.rows) {
                const rb = e.rowBytes();
                const row = e.data[w.tokens[i] * rb ..][0..rb];
                std.mem.doNotOptimizeAway(row[0] ^ row[rb - 1]);
            }
            var h: [ple.max_hist]u32 = undefined;
            const hist = ple.histAt(w.before[0..w.n_before], w.tokens, i, &h);
            for (w.m.layers) |*l| if (l.ple) |*p| {
                const cache = ple.cacheOf(p);
                var it = ple.RowIds.init(c, p, hist, w.tokens[i]);
                while (it.next()) |r| {
                    if (cache) |cc| {
                        if (cc.has(r)) continue;
                        var buf: [ple.max_row_bytes]u8 = undefined;
                        ple.fetchRaw(p, r, buf[0..cc.row_bytes]); // not under the set's lock
                        cc.put(r, buf[0..cc.row_bytes]);
                    } else {
                        const b = ple.rowBytes(p, r);
                        std.mem.doNotOptimizeAway(b[0] ^ b[b.len - 1]); // the row's pages
                    }
                }
            };
        }
    }
};
