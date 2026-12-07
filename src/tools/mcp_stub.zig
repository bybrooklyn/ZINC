//! Stand-in for src/tools/mcp.zig (written in parallel), same shape: a client with no
//! tools. builtins.zig switches with one import.
const std = @import("std");

pub const ToolDef = struct { name: []const u8, description: []const u8, schema_json: []const u8 };
pub const Result = struct { text: []const u8, is_error: bool = false };

pub const Client = struct {
    name: []const u8 = "",

    pub fn listTools(c: *Client) ![]const ToolDef {
        _ = c;
        return &.{};
    }

    pub fn call(c: *Client, name: []const u8, args_json: []const u8) !Result {
        _ = c;
        _ = name;
        _ = args_json;
        return error.McpUnavailable;
    }
};
