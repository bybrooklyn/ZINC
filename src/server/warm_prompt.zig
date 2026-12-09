//! The prefix every new ZInC chat starts with (the template's first turn with the tool
//! schemas, then the stable system turn: sys_prompt.zig) is prefilled once at serve start
//! and after a settings change, kept as the shared prefix cache's pinned entry (never
//! evicted), so a new chat prefills only the runtime block and its message. Serve's stop
//! spills it to the conversation store and a restart reads it back. ZINC_WARM=0: off.
const std = @import("std");
const http = @import("http.zig");
const conv_turn = @import("conv_turn.zig");
const prompt_srv = @import("prompt_srv.zig");
const settings_api = @import("settings_api.zig");
const sys_prompt = @import("sys_prompt.zig");
const agent = @import("agent.zig");
const chat = @import("../tok/chat.zig");

/// The tokens a new chat under the saved settings starts with, to the stable turn's end
/// (what conv_turn renders, minus the runtime block, the messages and the open turn).
pub fn ids(a: std.mem.Allocator, cfg: http.ServerConfig) ![]const u32 {
    const tok = cfg.tokenizer orelse return error.NoTokenizer;
    const s = prompt_srv.saved(a, cfg);
    const tools_on = cfg.tools != null and s.tools.enabled;
    const o = settings_api.promptOptions(s);
    const ts: conv_turn.TurnSettings = .{ .prompt = o, .system = try sys_prompt.stable(a, o, tools_on), .thinking = s.thinking, .tools = tools_on };
    const body = try conv_turn.requestBody(a, &.{}, ts, null);
    const p = try chat.encode(a, .openai, if (tools_on) try agent.toolBody(a, cfg, body) else body, cfg.chat);
    const k: usize = if (p.effort == .off) 3 else 2; // the open assistant turn: im_start, <think>[, </think>]
    const all = try tok.encodeSegments(a, p.segments);
    const open_turn = try tok.encodeSegments(a, p.segments[p.segments.len - k ..]);
    return all[0 .. all.len - open_turn.len];
}

fn off() bool {
    const v = std.c.getenv("ZINC_WARM") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "0");
}

/// Hand the prefix to the scheduler, which warms it when it has nothing else to run.
pub fn kick(cfg: http.ServerConfig) void {
    if (off()) return;
    const s = cfg.scheduler orelse return;
    var arena = std.heap.ArenaAllocator.init(s.gpa);
    defer arena.deinit();
    s.warm(ids(arena.allocator(), cfg) catch return) catch {};
}

/// ZINC_SERIAL=1 (no scheduler): warm now, before serve takes requests.
pub fn now(cfg: http.ServerConfig) void {
    if (off()) return;
    const sl = cfg.slots orelse return;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const p = ids(arena.allocator(), cfg) catch return;
    const lm = sl.pick(p, &.{}) catch return;
    defer sl.finish();
    if (lm.warm(p)) |_| {} else |_| lm.forget();
}
