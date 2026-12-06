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
};

pub const Summary = struct { matrices: usize = 0, bytes: u64 = 0, skipped_bytes: u64 = 0 };

/// Copy every matrix a token always reads (all but the experts and n-gram table) to VRAM,
/// as far as free VRAM allows.
pub fn upload(gpu: *Gpu, model: *const Model, opts: Options) !Summary {
    var list: std.ArrayList(Mat) = .empty;
    defer list.deinit(gpu.gpa);
    const a = gpu.gpa;
    for (model.layers) |*l| {
        try hyper(a, &list, &l.attn_hc);
        try hyper(a, &list, &l.mlp_hc);
        if (l.gdn) |g| try list.appendSlice(a, &.{ g.qkv, g.z, g.a, g.b, g.out });
        if (l.attn) |at| try list.appendSlice(a, &.{ at.q, at.k, at.v, at.o, at.idx });
        if (l.ple) |p| try list.appendSlice(a, &.{ p.key, p.value });
        const m = l.moe;
        try list.appendSlice(a, &.{ m.router, m.sh_gate, m.sh_up, m.sh_down, m.sh_scale });
        if (opts.experts) try list.appendSlice(a, &.{ m.gate_up, m.down });
    }
    try hyper(a, &list, &model.mixer);
    try list.append(a, model.lm_head);

    var s: Summary = .{};
    for (list.items) |m| {
        if (s.skipped_bytes > 0 or gpu.freeVram() < m.data.len + opts.reserve) {
            s.skipped_bytes += m.data.len;
            continue;
        }
        if (opts.release_host) m.willNeed();
        try gpu.upload(m);
        if (opts.release_host) m.dontNeed();
        s.matrices += 1;
        s.bytes += m.data.len;
    }
    return s;
}

fn hyper(a: std.mem.Allocator, list: *std.ArrayList(Mat), h: *const Hyper) !void {
    try list.appendSlice(a, &.{ h.down, h.up });
    if (h.inject) |m| try list.append(a, m);
}
