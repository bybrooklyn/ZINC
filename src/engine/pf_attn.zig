//! Prefill attention on the GPU (matvec.cu k_pf_attend; k_pf_attend_tc on cc 8.0+, F16 on
//! the tensor cores, its K/V kept F16 on the device). Queries are normed and roped here
//! (qprep); the CPU keeps K's norms and rope, the cache rows and the group keys
//! (attn.chunkPrep); the indexer's selection runs here too (select: the CPU's groups,
//! k_pf_score's sums are its own; ZINC_PF_GSEL=0 picks them on the CPU);
//! each chunk's new K/V rows go up into a device copy held for the prefill, and the output
//! stays in VRAM for the o projection. ZINC_PF_ATTN=0 keeps attention on the CPU. While
//! more of a prompt follows (State.pf_ahead) the copy is kept for the next call (take).
//! Short of VRAM for every layer's K/V (long contexts), fewer slots hold them: a layer whose
//! slot holds another's sends its rows up again (~2 KB a context token), still far cheaper
//! than the CPU's attention.
const std = @import("std");
const hal = @import("../gpu/hal.zig");
const B = hal.Backend;
const Gpu = @import("gpu.zig").Gpu;
const Config = @import("config.zig").Config;
const AttnState = @import("attn.zig").AttnState;
const Rows = @import("../kv/pages.zig").Rows;
const diag = @import("diag.zig");
const Ptr = hal.DevPtr;

const reserve: u64 = 300 << 20; // VRAM left free

pub const PfAttn = struct {
    gpa: std.mem.Allocator,
    gpu: *Gpu,
    lix: []i32, // model layer -> attention layer, or -1
    kv: []Ptr, // K then V of each slot, [cap][kv_dim] BF16
    have: []usize, // rows up, each slot
    held: []i32, // the attention layer each slot holds, or -1 (layer ix in slot ix % slots)
    slots: usize,
    cap: usize, // tokens of context
    n_cap: usize, // tokens a chunk
    qd: Ptr = 0, // [n][q_dim] queries, then [n][q_dim] gates
    sd: Ptr = 0, // [n][kb] groups
    f: hal.Func = null,
    ftc: hal.Func = null, // k_pf_attend_tc (cc 8.0+), K/V F16 on the device then
    cvt: hal.Func = null, // k_bf16_f16
    fq: hal.Func = null, // k_pf_qprep
    tab: Ptr = 0, // [n][rot] cos | sin, for qprep
    nrm: Ptr = 0, // q's norm weights
    rot: u32,
    eps: f32,
    nh: u32,
    nkv: u32,
    hd: u32,
    gsz: u32,
    kb: u32,
    owner: ?*const anyopaque = null, // the State whose rows these are (take)
    stage: hal.HostRing = .{}, // pinned groups: a part's upload never waits
    grp: []Ptr = &.{}, // each attention layer's group keys, [cap / gsz][D] f32
    have_g: []usize = &.{}, // keys up, each layer
    iqd: Ptr = 0, // [n][idn] the chunk's index queries
    scd: Ptr = 0, // [tsub][cap / gsz] scores
    tsub: usize = 0, // tokens a score pass
    fs: hal.Func = null, // k_pf_score, k_pf_topk
    ft: hal.Func = null,
    ih: u32,
    D: u32,
    last: []u8 = &.{}, // each layer's last K and V row up, to check they still stand

    /// Chunk-layers attended here (tests check the path ran).
    pub var calls: usize = 0;
    /// Prompts shorter than this attend on the CPU (no device K/V to set up; tests lower it).
    pub var min_tokens: usize = 64;
    /// At most this many K/V slots (tests: layers taking turns).
    pub var max_slots: ?usize = null;
    /// Slots that took another layer's rows (tests check the turns happened).
    pub var refills: usize = 0;

    /// Bytes for `cap` tokens of context in chunks of `n`, every layer's K/V resident.
    pub fn bytes(c: *const Config, n_attn: usize, cap: usize, n: usize) u64 {
        return slotBytes(c, n_attn, n_attn, cap, n);
    }

    /// bytes with `slots` layers' K/V resident (each layer's group keys always).
    pub fn slotBytes(c: *const Config, slots: usize, n_attn: usize, cap: usize, n: usize) u64 {
        const kvd = c.num_kv_heads * c.head_dim;
        const idn = (c.idx_heads + 1) * c.idx_head_dim;
        const keys = n_attn * (cap / c.idx_group) * c.idx_head_dim * 4;
        return slots * cap * kvd * 4 + n * (8 * c.num_heads * c.head_dim + 4 * (c.idx_budget / c.idx_group) + 4 * c.rotary_dim + 4 * idn) + 4 * c.head_dim + keys + scoreBytes(cap / c.idx_group, n);
    }

    /// The score buffer: up to 32 MB, a row of ng groups a token.
    fn scoreBytes(ng: usize, n: usize) usize {
        return @max(1, ng) * 4 * subTokens(ng, n);
    }

    fn subTokens(ng: usize, n: usize) usize {
        return std.math.clamp((32 << 20) / (@max(1, ng) * 4), 1, @max(1, n));
    }

    /// For contexts up to `cap` tokens in chunks of up to `n`; null when off, the shape is
    /// not the kernel's, or VRAM is short (the CPU attends).
    pub fn init(gpa: std.mem.Allocator, gpu: *Gpu, c: *const Config, cap: usize, n: usize) !?*PfAttn {
        return initLeaving(gpa, gpu, c, cap, n, 0);
    }

    /// init that leaves `leave` bytes free beside its reserve (the expert ring's least), with
    /// as many K/V slots as fit (one at least).
    pub fn initLeaving(gpa: std.mem.Allocator, gpu: *Gpu, c: *const Config, cap: usize, n: usize, leave: u64) !?*PfAttn {
        if (std.c.getenv("ZINC_PF_ATTN")) |v| if (std.mem.eql(u8, std.mem.span(v), "0")) return null;
        const rep = c.num_heads / @max(1, c.num_kv_heads);
        if (c.head_dim % 32 != 0 or c.head_dim > 256 or rep * 32 > 256 or c.num_heads % c.num_kv_heads != 0) return null;
        var n_attn: usize = 0;
        for (c.layer_kinds) |k| n_attn += @intFromBool(k == .indexed_attention);
        if (n_attn == 0) return null;
        const free = gpu.freeVram();
        var slots = @min(n_attn, max_slots orelse n_attn);
        while (slots > 0 and slotBytes(c, slots, n_attn, cap, n) + reserve + leave > free) slots -= 1;
        if (slots == 0) {
            diag.set("prefill attention wants {d} MB of VRAM, {d} MB free", .{ slotBytes(c, 1, n_attn, cap, n) >> 20, free >> 20 });
            return null;
        }
        const x = try gpa.create(PfAttn);
        x.* = .{ .gpa = gpa, .gpu = gpu, .lix = &.{}, .kv = &.{}, .have = &.{}, .held = &.{}, .slots = slots, .cap = cap, .n_cap = n, .nh = @intCast(c.num_heads), .nkv = @intCast(c.num_kv_heads), .hd = @intCast(c.head_dim), .gsz = @intCast(c.idx_group), .rot = @intCast(c.rotary_dim), .eps = c.rms_norm_eps, .kb = @intCast(c.idx_budget / c.idx_group), .ih = @intCast(c.idx_heads), .D = @intCast(c.idx_head_dim) };
        errdefer x.deinit();
        x.lix = try gpa.alloc(i32, c.layer_kinds.len);
        var i: i32 = 0;
        for (c.layer_kinds, x.lix) |k, *l| {
            l.* = if (k == .indexed_attention) i else -1;
            i += @intFromBool(k == .indexed_attention);
        }
        x.kv = try gpa.alloc(Ptr, 2 * slots);
        @memset(x.kv, 0);
        x.have = try gpa.alloc(usize, slots);
        @memset(x.have, 0);
        x.held = try gpa.alloc(i32, slots);
        @memset(x.held, -1);
        x.last = try gpa.alloc(u8, n_attn * 4 * c.num_kv_heads * c.head_dim);
        const rb = cap * c.num_kv_heads * c.head_dim * 2;
        for (x.kv) |*p| p.* = try B.alloc(rb);
        x.qd = try B.alloc(n * 8 * c.num_heads * c.head_dim);
        x.sd = try B.alloc(n * 4 * x.kb);
        x.f = try gpu.func("k_pf_attend");
        if (rep == 8 and c.head_dim == 256 and tcOn()) if (try gpu.func80("k_pf_attend_tc")) |f| {
            x.ftc = f;
            x.cvt = (try gpu.func80("k_bf16_f16")).?;
        };
        x.fq = try gpu.func("k_pf_qprep");
        x.tab = try B.alloc(n * 4 * c.rotary_dim);
        x.nrm = try B.alloc(4 * c.head_dim);
        x.stage = B.allocHostRing(n * 4 * x.kb) catch .{};
        x.grp = try gpa.alloc(Ptr, n_attn);
        @memset(x.grp, 0);
        x.have_g = try gpa.alloc(usize, n_attn);
        @memset(x.have_g, 0);
        for (x.grp) |*p| p.* = try B.alloc(@max(1, cap / c.idx_group) * c.idx_head_dim * 4);
        x.iqd = try B.alloc(n * (c.idx_heads + 1) * c.idx_head_dim * 4);
        x.tsub = subTokens(cap / c.idx_group, n);
        x.scd = try B.alloc(scoreBytes(cap / c.idx_group, n));
        x.fs = try gpu.func("k_pf_score");
        x.ft = try gpu.func("k_pf_topk");
        return x;
    }

    pub fn deinit(x: *PfAttn) void {
        B.syncStream(x.gpu.stream) catch {};
        for (x.kv) |p| B.free(p);
        B.free(x.qd);
        B.free(x.sd);
        B.free(x.tab);
        B.free(x.nrm);
        if (x.stage.host_ptr != null) B.freeHostRing(&x.stage);
        for (x.grp) |p| B.free(p);
        B.free(x.iqd);
        B.free(x.scd);
        x.gpa.free(x.grp);
        x.gpa.free(x.have_g);
        x.gpa.free(x.lix);
        x.gpa.free(x.kv);
        x.gpa.free(x.have);
        x.gpa.free(x.held);
        x.gpa.free(x.last);
        x.gpa.destroy(x);
    }

    /// Calls kept from (tests check the copy was reused).
    pub var kept: usize = 0;

    /// slot's copy if it is st's and holds what it needs, else a new one (or null, as init).
    /// Rows past p0, or whose last row changed (a rewind), go up again.
    pub fn take(slot: *?*PfAttn, gpa: std.mem.Allocator, gpu: *Gpu, c: *const Config, st: *const anyopaque, layers: anytype, p0: usize, cap: usize, n: usize, leave: u64) !?*PfAttn {
        if (slot.*) |x| {
            if (x.owner == st and x.cap >= cap and x.n_cap >= n and x.gpu == gpu) {
                x.check(layers, p0);
                kept += 1;
                return x;
            }
            x.deinit();
            slot.* = null;
        }
        const x = try initLeaving(gpa, gpu, c, cap, n, leave) orelse return null;
        x.owner = st;
        slot.* = x;
        return x;
    }

    fn check(x: *PfAttn, layers: anytype, p0: usize) void {
        for (x.lix, 0..) |ix_, li| if (ix_ >= 0) {
            const ix: usize = @intCast(ix_);
            const s = ix % x.slots;
            if (x.held[s] != ix_) continue;
            const h = x.have[s];
            if (h == 0) continue;
            const as = &layers[li].attn.?;
            const rb = as.k.row_bytes;
            const keep = h <= p0 and h <= as.k.len and
                std.mem.eql(u8, as.k.row(h - 1), x.last[2 * ix * rb ..][0..rb]) and
                std.mem.eql(u8, as.v.row(h - 1), x.last[(2 * ix + 1) * rb ..][0..rb]);
            if (!keep) {
                x.have[s] = 0;
                x.have_g[ix] = 0;
            }
        };
    }

    /// Pinned room for a chunk's groups ([n_cap][kb]), or null.
    pub fn staged(x: *const PfAttn) ?[]u32 {
        const p: [*]u32 = @ptrCast(@alignCast(x.stage.host_ptr orelse return null));
        return p[0 .. x.n_cap * x.kb];
    }

    /// Whether model layer li attends here.
    pub fn has(x: *const PfAttn, li: usize) bool {
        return li < x.lix.len and x.lix[li] >= 0;
    }

    /// out (device, [n][q_dim]) = layer li's attention for the n tokens from p0, from
    /// chunkSelect's q (queries, then gates) and sel; as holds their cache rows already.
    pub fn run(x: *PfAttn, li: usize, as: *const AttnState, p0: usize, n: usize, q: []const f32, sel: []const u32, out: Ptr) !void {
        const qd = x.nh * x.hd;
        try x.kvUp(li, as, p0, n);
        return x.attend(li, p0, n, q[0 .. n * qd], q[n * qd ..][0 .. n * qd], sel, out, 0);
    }

    /// Layer li's K/V rows up to p0 + n on the device: those from p0 (or the first missing).
    pub fn kvUp(x: *PfAttn, li: usize, as: *const AttnState, p0: usize, n: usize) !void {
        const ix: usize = @intCast(x.lix[li]);
        const s = ix % x.slots;
        std.debug.assert(p0 + n <= x.cap);
        try x.gpu.segEnd();
        if (x.held[s] != x.lix[li]) { // another layer's rows: all of this one's go up
            refills += @intFromBool(x.held[s] >= 0);
            x.held[s] = x.lix[li];
            x.have[s] = 0;
        }
        const from = @min(x.have[s], p0);
        try up(x.gpu, x.kv[2 * s], &as.k, from, p0 + n);
        try up(x.gpu, x.kv[2 * s + 1], &as.v, from, p0 + n);
        x.have[s] = p0 + n;
        if (x.cvt != null) for ([_]Ptr{ x.kv[2 * s], x.kv[2 * s + 1] }) |d| { // F16 for the TC attend
            var p = d + from * as.k.row_bytes;
            var cnt: u64 = (p0 + n - from) * as.k.row_bytes / 2;
            var pa = [_]?*anyopaque{ &p, &cnt };
            try x.gpu.launch(x.cvt, .{ @intCast((cnt + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, &pa);
        };
        const rb = as.k.row_bytes;
        @memcpy(x.last[2 * ix * rb ..][0..rb], as.k.row(p0 + n - 1));
        @memcpy(x.last[(2 * ix + 1) * rb ..][0..rb], as.v.row(p0 + n - 1));
    }

    /// The chunk's n queries and gates made on the GPU from the projection qg (device,
    /// [n][2 q_dim]): q's norm weights, tab [n][rot] cos | sin (attn.chunkPrep's). attend
    /// then takes empty q and gate.
    pub fn qprep(x: *PfAttn, qg: Ptr, norm: []const f32, tab: []const f32, n: usize) !void {
        const gpu = x.gpu;
        try gpu.segEnd();
        try B.upload(x.tab, std.mem.sliceAsBytes(tab[0 .. n * x.rot]), gpu.stream);
        try B.upload(x.nrm, std.mem.sliceAsBytes(norm[0..x.hd]), gpu.stream);
        var src = qg;
        var tb = x.tab;
        var nw = x.nrm;
        var q = x.qd;
        var g = x.qd + 4 * x.n_cap * x.nh * x.hd;
        var nh = x.nh;
        var hd = x.hd;
        var rot = x.rot;
        var eps = x.eps;
        var p = [_]?*anyopaque{ &src, &tb, &nw, &q, &g, &nh, &hd, &rot, &eps };
        try gpu.launch(x.fq, .{ @intCast(n), x.nh, 1 }, .{ @min(256, x.hd), 1, 1 }, 0, &p);
    }

    /// Whether select picks the groups (ZINC_PF_GSEL=0: the CPU does).
    pub fn gpuSelect() bool {
        return if (std.c.getenv("ZINC_PF_GSEL")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    }

    /// The groups of the chunk's n tokens from p0 into the device's sel (attend then takes
    /// an empty one): as's new group keys and the chunk's index queries iq ([n][idn],
    /// chunkPrep's) go up, then scores and top-kb in passes of tsub tokens.
    pub fn select(x: *PfAttn, li: usize, as: *const AttnState, p0: usize, n: usize, iq: []const f32) !void {
        const ix: usize = @intCast(x.lix[li]);
        const gpu = x.gpu;
        try gpu.segEnd();
        const to = (p0 + n) / x.gsz;
        std.debug.assert(to <= as.groups.len and n <= x.n_cap);
        try up(gpu, x.grp[ix], &as.groups, @min(x.have_g[ix], p0 / x.gsz), to);
        x.have_g[ix] = to;
        const idn = (x.ih + 1) * x.D;
        try B.upload(x.iqd, std.mem.sliceAsBytes(iq[0 .. n * idn]), gpu.stream);
        var at: usize = 0;
        while (at < n) : (at += x.tsub) {
            const cnt = @min(x.tsub, n - at);
            const ng: u32 = @intCast((p0 + at + cnt) / x.gsz);
            var piq = x.iqd + 4 * at * idn;
            var stride = idn;
            var keys = x.grp[ix];
            var sc = x.scd;
            var ld: u32 = @intCast(x.cap / x.gsz);
            var first: u32 = @intCast(p0 + at);
            var nn: u32 = @intCast(cnt);
            var gsz = x.gsz;
            var kb = x.kb;
            var ih = x.ih;
            var D = x.D;
            var inv: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(x.D)));
            if (ng > kb) {
                var p = [_]?*anyopaque{ &piq, &stride, &keys, &sc, &ld, &first, &nn, &gsz, &kb, &ih, &D, &inv };
                try gpu.launch(x.fs, .{ (ng + 63) / 64, (nn + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, &p);
            }
            var ps = x.sd + 4 * at * kb;
            var pt = [_]?*anyopaque{ &sc, &ld, &ps, &first, &gsz, &kb };
            try gpu.launch(x.ft, .{ nn, 1, 1 }, .{ 1024, 1, 1 }, 0, &pt);
        }
    }

    /// Attention for the n tokens from p0, `at` tokens into the chunk (K/V up, kvUp): its own
    /// regions of the device buffers and out, so a part goes up while the one before attends.
    pub fn attend(x: *PfAttn, li: usize, p0: usize, n: usize, q: []const f32, gate: []const f32, sel: []const u32, out: Ptr, at: usize) !void {
        const ix: usize = @intCast(x.lix[li]);
        const s = ix % x.slots;
        calls += 1;
        std.debug.assert(at + n <= x.n_cap and p0 + n <= x.have[s] and x.held[s] == x.lix[li]);
        const gpu = x.gpu;
        const qd = x.nh * x.hd;
        var pq = x.qd + 4 * at * qd;
        var pg = x.qd + 4 * (x.n_cap + at) * qd;
        var ps = x.sd + 4 * at * x.kb;
        if (q.len > 0) { // (empty: qprep made them)
            try B.upload(pq, std.mem.sliceAsBytes(q[0 .. n * qd]), gpu.stream);
            try B.upload(pg, std.mem.sliceAsBytes(gate[0 .. n * qd]), gpu.stream);
        }
        if (sel.len > 0) try B.upload(ps, std.mem.sliceAsBytes(sel[0 .. n * x.kb]), gpu.stream); // (else select's)
        var pk = x.kv[2 * s];
        var pv = x.kv[2 * s + 1];
        var po = out + 4 * at * qd;
        var first: u32 = @intCast(p0);
        var nh = x.nh;
        var nkv = x.nkv;
        var hd = x.hd;
        var gsz = x.gsz;
        var kb = x.kb;
        var scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(x.hd)));
        var p = [_]?*anyopaque{ &pq, &pg, &pk, &pv, &ps, &po, &first, &nh, &nkv, &hd, &gsz, &kb, &scale };
        if (x.ftc) |f| return gpu.launch(f, .{ @intCast(n), x.nkv, 1 }, .{ 128, 1, 1 }, 0, &p);
        try gpu.launch(x.f, .{ @intCast(n), x.nkv, 1 }, .{ 32 * (x.nh / x.nkv), 1, 1 }, 0, &p);
    }

    /// Whether attend may take the tensor cores (ZINC_PF_TC=0 or ZINC_NO_TC=1: F32 dots).
    fn tcOn() bool {
        if (@import("gpu.zig").tc_off) return false;
        return if (std.c.getenv("ZINC_PF_TC")) |v| !std.mem.eql(u8, std.mem.span(v), "0") else true;
    }
};

/// Rows [from, to) of r to the device table d, a page's run at a time.
fn up(gpu: *Gpu, d: Ptr, r: *const Rows, from: usize, to: usize) !void {
    var t = from;
    while (t < to) {
        const end = @min(to, ((t >> r.shift) + 1) << r.shift);
        const first = r.row(t);
        try B.upload(d + t * r.row_bytes, first.ptr[0 .. (end - t) * r.row_bytes], gpu.stream);
        t = end;
    }
}
