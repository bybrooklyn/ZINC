//! Tool settings as the loop reads them. The settings store (/zinc/settings) sets `source`;
//! until then: tools on, auto mode (docs/29).
const std = @import("std");

pub const Mode = enum { auto, manual };
pub const Settings = struct { enabled: bool = true, mode: Mode = .auto };

pub fn defaults() Settings {
    return .{};
}

pub var source: *const fn () Settings = defaults;

pub fn get() Settings {
    return source();
}
