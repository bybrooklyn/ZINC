//! `zn chat`: an interactive chat REPL on one engine session (each turn prefills only what
//! is new), or one reply with --prompt or piped stdin.
const std = @import("std");
const libc = @import("../sys/pc.zig").c;
const config = @import("../config.zig");
const engine = @import("../engine/model.zig");
const bpe = @import("../tok/bpe.zig");
const wizard = @import("wizard.zig");
const gpu_opt = @import("gpu_opt.zig");
const load = @import("load.zig");
const ui = @import("../sys/ui.zig");
const startup_ui = @import("startup_ui.zig");
const serve = @import("serve.zig");
const Mtp = @import("gen.zig").Mtp;
const turn = @import("chat/turn.zig");
const repl = @import("chat/repl.zig");
const term = @import("chat/term.zig");
const loop = @import("chat/loop.zig");
const cmds = @import("chat/commands.zig");
const Remote = @import("chat/remote.zig").Remote;
const running = @import("running.zig");
const conv_setup = @import("conv_setup.zig");
const Store = @import("../server/conv_store.zig").Store;

pub const usage_text =
    \\usage: zn chat [--local] [--model DIR] [--experts FILE|none] [--gpu auto|off|N] [--threads N]
    \\               [--ctx N] [--kv-nvfp4-after N|never]
    \\               [--mtp FILE [--spec N]] [--system TEXT] [--think auto|off|low|medium|high|xhigh|N]
    \\               [--temp T] [--top-p P] [--top-k K] [--presence P] [--frequency P] [--repetition R] [--seed N] [--max-tokens N]
    \\               [--prompt TEXT [--image FILE]] [--show-thinking] [--no-color] [--ascii-only] [--verbose]
    \\               [--resume [ID]]
    \\  With --prompt, or with stdin piped, it prints one reply and exits (piped stdin is
    \\  appended to --prompt). Otherwise an interactive session: /help lists the commands.
    \\  A running `zn serve` answers if there is one (its port: ZINC_PORT or the config);
    \\  --local, or any engine flag (--model ... --spec), loads the model here instead.
    \\  Conversations are saved with the server's (~/.zinc/conversations); --resume continues
    \\  the latest or ID, /history lists them.
    \\
;

const Opts = struct {
    dir: ?[]const u8 = null,
    experts: ?[]const u8 = null,
    gpu: gpu_opt.Spec = .{},
    threads: usize = 1,
    ctx: usize = 1 << 20, // a cap: KV grows as used
    mtp: ?[]const u8 = null,
    spec: usize = 0,
    prompt: ?[]const u8 = null,
    image: ?[]const u8 = null,
    system: ?[]const u8 = null,
    think: ?[]const u8 = null,
    temp: ?[]const u8 = null,
    top_p: ?[]const u8 = null,
    top_k: ?[]const u8 = null,
    presence: ?[]const u8 = null,
    frequency: ?[]const u8 = null,
    repetition: ?[]const u8 = null,
    seed: ?[]const u8 = null,
    max: ?[]const u8 = null,
    show_thinking: bool = false,
    no_color: bool = false,
    ascii_only: bool = false,
    /// --local or an engine flag: load the model in this process
    local: bool = false,
    /// --resume [ID]: continue a saved conversation ("": the latest)
    resume_id: ?[]const u8 = null,
};

fn parseArgs(io: std.Io, home: []const u8, args: []const []const u8) ?Opts {
    const saved = wizard.loadDeviceConfig(io, home);
    var o: Opts = .{ .threads = @import("../sys/os.zig").defaultThreads(), .ascii_only = saved.ascii_only };
    if (saved.ctx > 0) o.ctx = saved.ctx;
    if (saved.cpu_only) o.gpu = .{ .mode = .off } else o.gpu.ordinal = saved.gpu_ordinal;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const flags = .{ .{ "--show-thinking", "show_thinking" }, .{ "--no-color", "no_color" }, .{ "--ascii-only", "ascii_only" }, .{ "--local", "local" } };
        var hit = false;
        inline for (flags) |f| if (std.mem.eql(u8, a, f[0])) {
            @field(o, f[1]) = true;
            hit = true;
        };
        if (std.mem.eql(u8, a, "--verbose")) {
            ui.verbose_flag = true;
            hit = true;
        }
        if (std.mem.eql(u8, a, "--no-ascii-only")) {
            o.ascii_only = false;
            hit = true;
        }
        if (hit) continue;
        if (std.mem.eql(u8, a, "--resume")) { // its ID is optional
            const has_id = i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "--");
            o.resume_id = if (has_id) args[i + 1] else "";
            i += @intFromBool(has_id);
            continue;
        }
        if (i + 1 >= args.len) return null;
        i += 1;
        const v = args[i];
        const strs = .{
            .{ "--model", "dir" },             .{ "--experts", "experts" }, .{ "--mtp", "mtp" },           .{ "--prompt", "prompt" },
            .{ "--image", "image" },           .{ "--system", "system" },   .{ "--think", "think" },       .{ "--temp", "temp" },
            .{ "--top-p", "top_p" },           .{ "--top-k", "top_k" },     .{ "--presence", "presence" }, .{ "--frequency", "frequency" },
            .{ "--repetition", "repetition" }, .{ "--seed", "seed" },       .{ "--max-tokens", "max" },
        };
        inline for (strs) |f| if (std.mem.eql(u8, a, f[0])) {
            @field(o, f[1]) = v;
            hit = true;
        };
        if (hit) {
            if (std.mem.eql(u8, a, "--model") or std.mem.eql(u8, a, "--experts") or std.mem.eql(u8, a, "--mtp")) o.local = true;
            continue;
        }
        o.local = true; // the rest configure the engine
        if (std.mem.eql(u8, a, "--gpu")) o.gpu = gpu_opt.Spec.parse(v) orelse return null else if (std.mem.eql(u8, a, "--threads")) o.threads = @max(1, std.fmt.parseInt(usize, v, 10) catch return null) else if (std.mem.eql(u8, a, "--ctx")) o.ctx = std.fmt.parseInt(usize, v, 10) catch return null else if (std.mem.eql(u8, a, "--kv-nvfp4-after")) engine.kv_room.nvfp4_after = engine.kv_room.parseAfter(v) orelse return null else if (std.mem.eql(u8, a, "--kv")) engine.kv_room.start_codec = engine.kv_room.codecOf(v) orelse return null else if (std.mem.eql(u8, a, "--spec")) o.spec = std.fmt.parseInt(usize, v, 10) catch return null else return null;
    }
    return o;
}

pub fn run(io: std.Io, gpa: std.mem.Allocator, args: []const []const u8, stdout: *std.Io.Writer, stderr: *std.Io.Writer) !u8 {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const home = std.mem.span(libc.getenv("HOME") orelse "/tmp");
    const o = parseArgs(io, home, args) orelse {
        try stderr.writeAll(usage_text);
        try stderr.flush();
        return @backingInt(config.ExitCode.usage);
    };
    const in_tty = term.isTty(0);
    const out_tty = term.isTty(1);
    const one_shot = o.prompt != null or !in_tty;
    if (!one_shot and !out_tty) {
        try stderr.writeAll("zn chat: stdout is not a terminal; give --prompt or pipe the message in\n");
        try stderr.flush();
        return @backingInt(config.ExitCode.usage);
    }
    // one-shot: only the reply on stdout; loading chatter and the status line on stderr
    ui.force_ascii = o.ascii_only;
    ui.no_color = o.no_color;
    var filt: startup_ui.Filter = undefined;
    var filt_buf: [1024]u8 = undefined;
    filt.init(if (one_shot) stderr else stdout, if (one_shot) 2 else 1, &filt_buf);
    const log = filt.writer();
    var message: []const u8 = o.prompt orelse "";
    if (!in_tty) {
        var buf: [4096]u8 = undefined;
        var r = std.Io.File.stdin().reader(io, &buf);
        const piped = try r.interface.allocRemaining(arena, .limited(64 << 20));
        const p = std.mem.trim(u8, piped, " \t\r\n");
        if (p.len > 0) message = if (message.len > 0) try std.fmt.allocPrint(arena, "{s}\n\n{s}", .{ message, p }) else p;
    }
    if (one_shot and std.mem.trim(u8, message, " \t\r\n").len == 0) {
        try stderr.writeAll("zn chat: empty message\n");
        try stderr.flush();
        return @backingInt(config.ExitCode.usage);
    }
    const ctx: Ctx = .{ .io = io, .gpa = gpa, .arena = arena, .home = home, .o = o, .one_shot = one_shot, .out_tty = out_tty, .message = message, .stdout = stdout, .stderr = stderr };
    if (!o.local) {
        const t = running.target(io, arena, home);
        if (running.probe(arena, t.port) != null) return remote(ctx, t);
        try log.writeAll("zn chat: no server running; loading the model in this process\n");
        try log.flush();
    }

    const model_dir = o.dir orelse try load.defaultModelDir(io, arena, home);
    engine.placement.want.ctx = o.ctx;
    if (engine.kv_room.start_codec) |sc| engine.placement.want.kv = switch (sc) {
        .bf16 => .bf16,
        .nvfp4 => .nvfp4,
        .int8 => .int8,
    };
    engine.startup.begin();
    var ckpt: engine.Checkpoint = undefined;
    var model = load.model(io, gpa, arena, model_dir, &ckpt, log) catch {
        try log.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    };
    defer ckpt.deinit();
    filt.facts.model = load.modelName(model_dir);
    filt.facts.model_bytes = ckpt.file_bytes;
    filt.facts.cpu = @import("perf_env.zig").cpuName(arena, io);
    defer model.deinit();
    defer @import("../engine/xtier.zig").stop(); // its driver ends before the unmap (after warm.stop)
    defer engine.warm.stop(); // before the mappings go
    engine.startup.mark("model");
    load.background = true;
    engine.warm.quiet = true; // a line would land in the middle of the display
    const xbytes = load.useExperts(io, arena, &ckpt, &model, o.experts, log) catch {
        try log.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    };
    engine.startup.mark("experts");
    const pool = try engine.Pool.create(gpa, io, o.threads);
    defer pool.destroy();
    var session = try engine.Session.init(gpa, &model, pool);
    defer session.deinit();
    session.max_context = o.ctx;
    // a /load-ed or repeated long conversation comes back from disk; this one goes there at exit
    session.conv = try conv_setup.store(io, arena, gpa, home, conv_setup.variant(&ckpt, &model, xbytes orelse &.{}), null);
    defer session.saveConv();
    var seed_bytes: [8]u8 = undefined;
    io.random(&seed_bytes);
    session.prng = .init(@bitCast(seed_bytes));
    const gpu = gpu_opt.setup(gpa, &model, o.gpu, log) catch return @backingInt(config.ExitCode.usage);
    defer if (gpu) |g| g.deinit();
    engine.warm.start();
    session.st.gpu = gpu;
    model.preload(gpu);
    const dev = gpu_opt.devstep(gpa, gpu, &model, log);
    defer if (dev) |d| d.deinit();
    filt.finish();
    session.st.dev = dev;
    session.st.trunk = dev;
    const tok_json = load.modelFile(io, arena, model_dir, &ckpt, &.{ "tokenizer.json", "tokenizer-compat/tokenizer.json" }) orelse {
        try log.print("zn chat: no tokenizer.json in '{s}'\n", .{model_dir});
        try log.flush();
        return @backingInt(config.ExitCode.pack_invalid);
    };
    var tok = try bpe.Tokenizer.loadHuggingFaceJson(arena, tok_json);
    var mtp: Mtp = .{};
    defer mtp.deinit(gpa);
    if (o.mtp) |path| {
        session.speculative = mtp.load(io, gpa, &model, pool, gpu, path, o.spec, &tok) catch |e| {
            try log.print("zn chat: cannot load MTP head '{s}': {s} ({s})\n", .{ path, @errorName(e), engine.diag.last });
            try log.flush();
            return @backingInt(config.ExitCode.pack_invalid);
        };
    } else if (o.spec > 0) session.lookup = try engine.spec.Lookup.init(gpa, o.spec, .{});
    engine.startup.mark("mtp");

    var vis: ?engine.vision.Vision = null;
    const cfg_json = load.modelFile(io, arena, model_dir, &ckpt, &.{"config.json"}) orelse "{}";
    if (std.json.parseFromSliceLeaky(std.json.Value, arena, cfg_json, .{}) catch null) |root| {
        if (engine.vision.VConfig.parse(root)) |vc| vis = engine.vision.Vision.init(arena, &ckpt, vc) catch null;
    }
    engine.startup.mark("vision");
    engine.startup.report(log);

    var eng: turn.Engine = .{
        .gpa = gpa,
        .session = &session,
        .tok = &tok,
        .vision = if (vis) |*v| v else null,
        .pool = pool,
        .params = serve.sampleDefaults(arena, load.modelFile(io, arena, model_dir, &ckpt, &.{"generation_config.json"})),
        .ascii_only = o.ascii_only,
    };
    if (libc.getenv("ZINC_CHAT_MARKS")) |v| eng.keep = std.fmt.parseInt(usize, std.mem.span(v), 10) catch 3;
    defer eng.deinit();
    var c = ctx.chat(.{ .local = &eng });
    defer c.deinit();
    c.info = .{
        .model = model_dir,
        .experts = if (load.isPackage(&ckpt)) "from the package" else if (xbytes != null) load.expertsPath(io, arena, o.experts) orelse "?" else "none (BF16)",
        .trunk = if (gpu == null) "CPU" else if (dev != null) "GPU (resident decode)" else "GPU (per-matvec)",
        .mtp = o.mtp != null,
    };
    return ctx.drive(&c);
}

/// What the local and the remote chat share.
const Ctx = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    home: []const u8,
    o: Opts,
    one_shot: bool,
    out_tty: bool,
    message: []const u8,
    stdout: *std.Io.Writer,
    stderr: *std.Io.Writer,

    fn chat(x: Ctx, b: repl.Backend) repl.Chat {
        var c = repl.Chat.init(x.gpa, x.io, b, x.stdout, !x.o.no_color and term.fancy(1));
        if (x.one_shot) { // only the reply on stdout
            c.log = x.stderr;
            c.log_color = false;
        }
        c.disp.show_thinking = x.o.show_thinking;
        c.disp.width = if (x.out_tty) term.width(1) else 80;
        c.disp.tty = x.out_tty;
        c.notify = true;
        // saved with the server's conversations (not plain one-shot replies)
        if (!x.one_shot or x.o.resume_id != null) if (x.arena.create(Store)) |st| {
            st.* = .{ .io = x.io, .dir = Store.defaultDir(x.arena, x.io, x.home) catch return c };
            c.store = st;
        } else |_| {};
        return c;
    }

    /// Flags' settings, then one reply or the interactive session.
    fn drive(x: Ctx, c: *repl.Chat) !u8 {
        // settings from flags go through the same parser as the slash commands
        const pairs = .{ .{ "system", x.o.system }, .{ "think", x.o.think }, .{ "temp", x.o.temp }, .{ "top_p", x.o.top_p }, .{ "top_k", x.o.top_k }, .{ "presence", x.o.presence }, .{ "frequency", x.o.frequency }, .{ "repetition", x.o.repetition }, .{ "seed", x.o.seed }, .{ "max", x.o.max } };
        c.quiet = true;
        inline for (pairs) |p| if (p[1]) |v| {
            const cmd = cmds.parse(try std.fmt.allocPrint(x.arena, "/{s} {s}", .{ p[0], v })).?;
            if (cmd == .bad) {
                try x.stderr.print("zn chat: --{s}: {s}\n", .{ p[0], cmd.bad });
                try x.stderr.flush();
                return @backingInt(config.ExitCode.usage);
            }
            _ = try c.run(cmd);
        };
        c.quiet = false;
        if (x.o.resume_id) |id| try @import("chat/saved.zig").resumeFrom(c, id);

        if (x.one_shot) {
            if (x.o.image) |path| {
                try c.attach(path);
                if (c.image == null) return @backingInt(config.ExitCode.usage);
            }
            return loop.oneShot(c, x.message);
        }
        try c.banner();
        const hist_path = try std.fmt.allocPrint(x.arena, "{s}/{s}/chat_history", .{ x.home, config.dataDirName(x.io, x.home) });
        try loop.interactive(c, hist_path);
        return 0;
    }
};

/// A client of the running server: its model, slots and prefix cache.
fn remote(x: Ctx, t: running.Target) !u8 {
    var r = Remote.init(x.gpa, x.arena, t.port, t.key) catch |e| {
        try x.stderr.print("zn chat: the server at port {d} refused: {s}{s}\n", .{ t.port, @errorName(e), if (e == error.Unauthorized) " (set ZINC_API_KEY)" else "" });
        try x.stderr.flush();
        return 1;
    };
    var c = x.chat(.{ .remote = &r });
    defer c.deinit();
    c.info = .{ .model = if (r.model_path.len > 0) r.model_path else "(server)" };
    return x.drive(&c);
}

test {
    _ = @import("chat/text.zig");
    _ = @import("chat/keys.zig");
    _ = @import("chat/term.zig");
    _ = @import("chat/editor.zig");
    _ = @import("chat/history.zig");
    _ = @import("chat/view.zig");
    _ = @import("chat/render.zig");
    _ = @import("chat/wrap.zig");
    _ = @import("chat/stats.zig");
    _ = @import("chat/live.zig");
    _ = @import("chat/diag.zig");
    _ = @import("chat/display.zig");
    _ = @import("chat/commands.zig");
    _ = @import("chat/convo.zig");
    _ = @import("chat/saved.zig");
    _ = @import("chat/chat_test.zig");
    _ = @import("chat/remote.zig");
    _ = @import("running.zig");
    _ = @import("hclient.zig");
    _ = @import("chat/notify.zig");
}
