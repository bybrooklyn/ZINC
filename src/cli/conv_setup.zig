//! What serve and chat share for saved states: the weights' variant and the conversation
//! store under <data dir>/cache/conv.
const std = @import("std");
const engine = @import("../engine/model.zig");
const config = @import("../config.zig");
const load = @import("load.zig");
const Store = @import("../engine/conv_store.zig").Store;

pub const default_idle_min = 5;

/// States are keyed to these weights, the experts file and the PLE codec and hot rows.
pub fn variant(ckpt: *const engine.Checkpoint, model: *const engine.Model, xbytes: []const u8) u64 {
    var vh = std.hash.Wyhash.init(engine.xfile.fingerprint(model));
    vh.update(xbytes[0..@min(xbytes.len, 4096)]);
    // ZINC_PLE_CODEC, or an extract in a codec (the same rows)
    for (model.layers) |*l| if (l.ple) |p| {
        const ext = if (p.tables.len != 0 and !load.isPackage(ckpt)) p.tables[0].codec else null;
        if (p.recode orelse ext) |c| vh.update(@tagName(c));
        if (ext != null) vh.update(std.mem.asBytes(&p.tables[0].hot_id)); // which rows are hot
    };
    return vh.final();
}

/// The store with a budget of `gb` GiB (0: none; null: a tenth of the disk's free space,
/// 2 to 20 GiB, kept up to date). The prefix cache spills into the same store and budget.
pub fn store(io: std.Io, arena: std.mem.Allocator, gpa: std.mem.Allocator, home: []const u8, v: u64, gb: ?u64) !?*Store {
    if (gb != null and gb.? == 0) return null;
    const dir = try std.fmt.allocPrint(arena, "{s}/{s}/cache/conv", .{ home, config.dataDirName(io, home) });
    const s = try arena.create(Store);
    s.* = if (gb) |g| Store.init(io, gpa, dir, v, g << 30) else Store.initAuto(io, gpa, dir, v);
    return s;
}
