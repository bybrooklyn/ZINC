//! ZIR: the downloadable model package (docs/23).
pub const manifest = @import("manifest.zig");
pub const build = @import("build.zig");
pub const verify = @import("verify.zig");
pub const rowq = @import("../quant/rowq.zig"); // codecs of q8g128/q4g32 entries
pub const stamp = @import("stamp.zig");
pub const mount = @import("mount.zig");
pub const sign = @import("sign.zig");
pub const fetch = @import("fetch.zig");
pub const pull = @import("pull.zig");
pub const hot = @import("hot.zig");

test {
    _ = @import("manifest.zig");
    _ = @import("build.zig");
    _ = @import("verify.zig");
    _ = @import("stamp.zig");
    _ = @import("mount.zig");
    _ = @import("sign.zig");
    _ = @import("fetch.zig");
    _ = @import("pull.zig");
    _ = @import("zir_test.zig");
    _ = @import("mount_test.zig");
    _ = @import("pull_test.zig");
}
