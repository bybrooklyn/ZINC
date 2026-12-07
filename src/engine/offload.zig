const std = @import("std");
const Model = @import("model.zig").Model;
const Mat = @import("mat.zig").Mat;
const Hyper = @import("hyper.zig").Hyper;
const Gpu = @import("gpu.zig").Gpu;

pub const Options = struct {
    /// Also the routed experts (only sensible for small test models).
    experts: bool = false,
    /// Drop the host pages of each uploaded matrix. Only for mmap'd checkpoints:
    /// on anonymous memory this would zero the data.
    release_host: bool = false,
    /// VRAM left free for scratch buffers and the desktop.
    reserve: u64 = 512 << 20,
    /// Store weights as int8 with an f16 scale per 64 (half the VRAM of bf16).
    q8: bool = false,
};

pub const Summary = struct { matrices: usize = 0, bytes: u64 = 0, skipped_bytes: u64 = 0, q8: bool = false };

/// Bytes the per-token weights take on the host (their bf16 size in VRAM).
pub fn needed(model: *const Model) u64 {
    var list: std.ArrayList(Mat) = .empty;
    defer list.deinit(std.heap.page_allocator);
    collect(std.heap.page_allocator, &list, model, false) catch return 0;
    var n: u64 = 0;
    for (list.items) |m| n += m.data.len;
    return n;
}

/// Copy every matrix a token always reads (all but the experts and n-gram table) to VRAM,
/// as far as free VRAM allows.
pub fn upload(gpu: *Gpu, model: *const Model, opts: Options) !Summary {
    var list: std.ArrayList(Mat) = .empty;
    defer list.deinit(gpu.gpa);
    try collect(gpu.gpa, &list, model, opts.experts);

    var s: Summary = .{ .q8 = opts.q8 };
    // matrices that read the same input go up together: the GPU runs each group as one
    for (model.layers) |*l| {
        for ([_]*const Hyper{ &l.attn_hc, &l.mlp_hc }) |h| if (h.inject) |inj| group(gpu, model, opts, &.{ h.down, inj });
        if (l.gdn) |g| group(gpu, model, opts, &.{ g.qkv, g.z, g.a, g.b });
        if (l.attn) |at| group(gpu, model, opts, &.{ at.q, at.k, at.v, at.idx });
        group(gpu, model, opts, &.{ l.moe.sh_gate, l.moe.sh_up });
    }
    for (list.items) |m| {
        // the router decides which experts run (docs/01 D7): it stays exact.
        // q8r64 (from a package) is int8 already.
        const q8 = m.enc == .q8r64 or (opts.q8 and Gpu.q8Ok(m) and !exact(model, m));
        s.q8 = s.q8 or q8;
        const size = if (q8) m.rows * Gpu.q8RowBytes(m.cols) else m.data.len;
        if (gpu.find(m) != null) { // went up in a group
            s.matrices += 1;
            s.bytes += size;
            continue;
        }
        if (s.skipped_bytes > 0 or gpu.freeVram() < size + opts.reserve) {
            s.skipped_bytes += size;
            continue;
        }
        if (opts.release_host) m.willNeed();
        if (q8) try gpu.uploadQ8(m) else try gpu.upload(m);
        if (opts.release_host) m.dontNeed();
        s.matrices += 1;
        s.bytes += size;
    }
    return s;
}

/// Upload `ms` as one int8 group if they all qualify and fit; otherwise leave them to the
/// one-by-one loop. Without opts.q8, only groups that are all q8r64 already.
fn group(gpu: *Gpu, model: *const Model, opts: Options, ms: []const Mat) void {
    var size: usize = 0;
    for (ms) |m| {
        if (!Gpu.q8Ok(m) or exact(model, m) or (!opts.q8 and m.enc != .q8r64)) return;
        size += m.rows * Gpu.q8RowBytes(m.cols);
    }
    if (gpu.freeVram() < size + opts.reserve) return;
    if (opts.release_host) for (ms) |m| m.willNeed();
    gpu.uploadQ8Many(ms) catch return;
    if (opts.release_host) for (ms) |m| m.dontNeed();
}

fn collect(a: std.mem.Allocator, list: *std.ArrayList(Mat), model: *const Model, experts: bool) !void {
    for (model.layers) |*l| {
        try hyper(a, list, &l.attn_hc);
        try hyper(a, list, &l.mlp_hc);
        if (l.gdn) |g| try list.appendSlice(a, &.{ g.qkv, g.z, g.a, g.b, g.out });
        if (l.attn) |at| try list.appendSlice(a, &.{ at.q, at.k, at.v, at.o, at.idx });
        if (l.ple) |p| try list.appendSlice(a, &.{ p.key, p.value });
        const m = l.moe;
        try list.appendSlice(a, &.{ m.router, m.sh_gate, m.sh_up, m.sh_down, m.sh_scale });
        if (experts) try list.appendSlice(a, &.{ m.gate_up, m.down });
    }
    try hyper(a, list, &model.mixer);
    try list.append(a, model.lm_head);
}

fn hyper(a: std.mem.Allocator, list: *std.ArrayList(Mat), h: *const Hyper) !void {
    try list.appendSlice(a, &.{ h.down, h.up });
    if (h.inject) |m| try list.append(a, m);
}

/// Matrices kept bf16 even when the rest goes int8: routers and the shared-expert gate scalar.
fn exact(model: *const Model, m: Mat) bool {
    for (model.layers) |*l| {
        if (m.data.ptr == l.moe.router.data.ptr or m.data.ptr == l.moe.sh_scale.data.ptr) return true;
    }
    return inClasses(model, m);
}

/// ZINC_GPU_EXACT=lm_head,mixer,hyper,gdn,attn,shared,ple: those classes go up as bf16, not
/// int8 (to measure what int8 costs each).
fn inClasses(model: *const Model, m: Mat) bool {
    const v = std.mem.span(std.c.getenv("ZINC_GPU_EXACT") orelse return false);
    const p = m.data.ptr;
    var it = std.mem.splitScalar(u8, v, ',');
    while (it.next()) |c| {
        const eq = struct {
            fn f(a: []const u8, b: []const u8) bool {
                return std.mem.eql(u8, a, b);
            }
        }.f;
        if (eq(c, "lm_head") and p == model.lm_head.data.ptr) return true;
        if (eq(c, "mixer") and (p == model.mixer.down.data.ptr or p == model.mixer.up.data.ptr)) return true;
        for (model.layers) |*l| {
            if (eq(c, "hyper")) for ([_]*const Hyper{ &l.attn_hc, &l.mlp_hc }) |h| {
                if (p == h.down.data.ptr or p == h.up.data.ptr or (h.inject != null and p == h.inject.?.data.ptr)) return true;
            };
            if (eq(c, "gdn")) if (l.gdn) |g| for ([_]Mat{ g.qkv, g.z, g.a, g.b, g.out }) |x| if (p == x.data.ptr) return true;
            if (eq(c, "attn")) if (l.attn) |a| for ([_]Mat{ a.q, a.k, a.v, a.o, a.idx }) |x| if (p == x.data.ptr) return true;
            if (eq(c, "shared")) for ([_]Mat{ l.moe.sh_gate, l.moe.sh_up, l.moe.sh_down }) |x| if (p == x.data.ptr) return true;
            if (eq(c, "ple")) if (l.ple) |q| for ([_]Mat{ q.key, q.value }) |x| if (p == x.data.ptr) return true;
        }
    }
    return false;
}
