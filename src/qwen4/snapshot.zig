//! A State saved at one position and put back later, so a prompt that extends an earlier
//! prompt (an agent's next turn) skips the shared part. Recurrent state is copied; the
//! append-only caches (KV, pooled index keys) only need their lengths.
const std = @import("std");
const State = @import("state.zig").State;

const LayerSnap = struct {
    gdn_s: []f32 = &.{},
    gdn_hist: []f32 = &.{},
    k_len: usize = 0,
    kf_len: usize = 0,
    k4_len: usize = 0,
    groups_len: usize = 0,
    tail: []f32 = &.{},
    tail_n: usize = 0,
    ple_hist: []u32 = &.{},
    ple_ring: []f32 = &.{},
    ple_next: usize = 0,
};

pub const Snapshot = struct {
    arena: std.heap.ArenaAllocator,
    pos: usize = 0,
    spans_len: usize = 0, // images so far (they only grow, as the caches do)
    layers: []LayerSnap,

    /// Buffers shaped like `st`'s; `save` fills them.
    pub fn init(gpa: std.mem.Allocator, st: *const State) !Snapshot {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const layers = try a.alloc(LayerSnap, st.layers.len);
        for (layers, st.layers) |*l, *ls| {
            l.* = .{};
            if (ls.gdn) |g| {
                l.gdn_s = try a.alloc(f32, g.s.len);
                l.gdn_hist = try a.alloc(f32, g.hist.len);
            }
            if (ls.attn) |as| l.tail = try a.alloc(f32, as.tail.len);
            if (ls.ple) |p| {
                l.ple_hist = try a.alloc(u32, p.hist.len);
                l.ple_ring = try a.alloc(f32, p.ring.len);
            }
        }
        return .{ .arena = arena, .layers = layers };
    }

    pub fn deinit(self: *Snapshot) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn save(self: *Snapshot, st: *const State) void {
        self.pos = st.pos;
        for (self.layers, st.layers) |*l, *ls| {
            if (ls.gdn) |g| {
                @memcpy(l.gdn_s, g.s);
                @memcpy(l.gdn_hist, g.hist);
            }
            if (ls.attn) |as| {
                l.k_len = as.k.items.len;
                l.kf_len = as.kf.items.len;
                l.k4_len = as.k4.items.len;
                l.groups_len = as.groups.items.len;
                @memcpy(l.tail, as.tail);
                l.tail_n = as.tail_n;
                self.spans_len = st.spans.items.len;
            }
            if (ls.ple) |p| {
                @memcpy(l.ple_hist, p.hist);
                @memcpy(l.ple_ring, p.ring);
                l.ple_next = p.next;
            }
        }
    }

    /// Put `st` back where it was at `save`. The caches must only have grown since.
    pub fn restore(self: *const Snapshot, st: *State) void {
        st.pos = self.pos;
        st.truncateSpans(self.spans_len);
        for (self.layers, st.layers) |*l, *ls| {
            if (ls.gdn) |*g| {
                @memcpy(g.s, l.gdn_s);
                @memcpy(g.hist, l.gdn_hist);
            }
            if (ls.attn) |*as| {
                as.k.shrinkRetainingCapacity(l.k_len);
                as.v.shrinkRetainingCapacity(l.k_len);
                as.kf.shrinkRetainingCapacity(l.kf_len);
                as.vf.shrinkRetainingCapacity(l.kf_len);
                as.k4.shrinkRetainingCapacity(l.k4_len);
                as.v4.shrinkRetainingCapacity(l.k4_len);
                as.groups.shrinkRetainingCapacity(l.groups_len);
                @memcpy(as.tail, l.tail);
                as.tail_n = l.tail_n;
                as.tail_pos3 = st.pos3(st.pos - as.tail_n); // the open group's first token
            }
            if (ls.ple) |*p| {
                @memcpy(p.hist, l.ple_hist);
                @memcpy(p.ring, l.ple_ring);
                p.next = l.ple_next;
            }
        }
    }
};

test {
    _ = @import("kv_test.zig");
}
