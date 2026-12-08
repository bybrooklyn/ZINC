//! Each slot's drafters for the scheduler: an MTP head of its own (the weights, the head's
//! device step and VRAM copies shared; its KV cache, state and attention mirror its own)
//! and the session's prompt lookup. A shared head would follow whichever stream ran last.
const std = @import("std");
const engine = @import("../engine/model.zig");
const spec = engine.spec;
const AttnDev = @import("../engine/attn_dev.zig").AttnDev;
const Session = engine.Session;

pub const Slot = struct {
    head: engine.Mtp,
    md: spec.MtpDrafter,
    ad: ?*AttnDev = null, // its mirror on the head's device step
};

pub const Drafts = struct {
    gpa: std.mem.Allocator,
    base: ?*engine.Mtp,
    opts: ?spec.Options, // depth and gate (the drafter in it is replaced)
    slots: []?*Slot,

    pub fn init(gpa: std.mem.Allocator, n: usize, base: ?*engine.Mtp, opts: ?spec.Options) !Drafts {
        const slots = try gpa.alloc(?*Slot, n);
        @memset(slots, null);
        return .{ .gpa = gpa, .base = base, .opts = opts, .slots = slots };
    }

    pub fn deinit(d: *Drafts) void {
        for (d.slots) |x| if (x) |s| {
            s.md.deinit(d.gpa);
            if (s.ad) |a| a.deinit();
            s.head.tails.deinit(s.head.state.allocator);
            s.head.state.deinit();
            d.gpa.destroy(s);
        };
        d.gpa.free(d.slots);
    }

    /// Slot i's head: base's weights and device step, a state of its own (made on use).
    fn slot(d: *Drafts, i: usize) !*Slot {
        if (d.slots[i]) |s| return s;
        const base = d.base.?;
        const s = try d.gpa.create(Slot);
        errdefer d.gpa.destroy(s);
        s.* = .{ .head = base.*, .md = undefined };
        s.head.tails = .empty;
        s.head.owned = .empty;
        s.head.prof = .{};
        s.head.state = try engine.State.init(base.state.allocator, &base.decoder);
        errdefer s.head.state.deinit();
        s.head.state.gpu = base.state.gpu;
        s.head.state.pool = base.state.pool;
        s.md = try spec.MtpDrafter.init(d.gpa, &s.head);
        d.slots[i] = s;
        return s;
    }

    /// Slot i's options: its head drafting (the session's lookup a second branch), else the
    /// session's lookup; null without either. Without a head, settings.speculative's
    /// drafter is shared by every slot (right for drafters that keep no state).
    pub fn options(d: *Drafts, i: usize, ss: *Session) ?spec.Options {
        var o = d.opts orelse return if (ss.lookup) |*l| l.specOptions() else null;
        if (d.base != null) o.drafter = (d.slot(i) catch return null).md.drafter();
        if (o.alt == null) o.alt = if (ss.lookup) |*l| l.specOptions().drafter else null;
        return o;
    }

    /// Around slot i's drafter calls: its head's mirror on the shared device step, and
    /// graph banks of its own (each mirror's pointers would re-record a shared bank).
    pub fn enter(d: *Drafts, i: usize) Saved {
        const s = d.slots[i] orelse return .{};
        const dv = s.head.dev orelse return .{};
        const saved: Saved = .{ .ad = dv.ad, .bank = dv.bank };
        dv.ad = s.ad;
        dv.bank = head_bank + 2 * i;
        return saved;
    }

    pub fn leave(d: *Drafts, i: usize, saved: Saved) void {
        const s = d.slots[i] orelse return;
        const dv = s.head.dev orelse return;
        s.ad = dv.ad;
        dv.ad = saved.ad;
        dv.bank = saved.bank;
    }
};

pub const Saved = struct { ad: ?*AttnDev = null, bank: usize = 0 };

/// Graph banks of the slots' heads (Gpu.stepBeginAt): head_bank + 2 slot, + 1.
const head_bank = 300;
