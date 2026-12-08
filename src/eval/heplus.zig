//! HumanEval+ (EvalPlus v0.1.10): the reply's code on the base and plus inputs, against
//! the canonical solution's outputs, in the sandbox. EvalPlus's rules: per-input time
//! max(4 s, 4x the canonical's), floats within atol (1e-6 when atol is 0) and rtol 1e-7,
//! find_zero checked as |poly(x)| <= atol.
const std = @import("std");
const coding = @import("coding.zig");
const judge = @import("judge.zig");
const zipr = @import("../tools/zipr.zig");

pub const Task = struct {
    task_id: []const u8,
    prompt: []const u8,
    entry_point: []const u8,
    canonical_solution: []const u8,
    raw: []const u8 = "", // the dataset line: inputs and atol are read from it in the sandbox
};

/// The tasks for `ids`, in order, from the .jsonl.gz bytes.
pub fn load(a: std.mem.Allocator, gz: []const u8, ids: []const []const u8) ![]Task {
    const body = try zipr.inflate(a, gz, .gzip, 256 << 20);
    var all = std.StringHashMap(Task).init(a);
    var it = std.mem.tokenizeScalar(u8, body, '\n');
    while (it.next()) |l| {
        var x = try std.json.parseFromSliceLeaky(Task, a, l, .{ .ignore_unknown_fields = true });
        x.raw = l;
        try all.put(x.task_id, x);
    }
    const out = try a.alloc(Task, ids.len);
    for (ids, out) |id, *o| o.* = all.get(id) orelse return error.BadId;
    return out;
}

pub fn prompt(a: std.mem.Allocator, x: Task) ![]u8 {
    return coding.prompt(a, .{ .id = x.task_id, .prompt = x.prompt, .entry = x.entry_point, .@"test" = "" });
}

/// The candidate program: the prompt's imports and stub, then the reply's code.
pub fn program(a: std.mem.Allocator, x: Task, reply: []const u8) ![]u8 {
    const code = coding.extract(reply, x.entry_point);
    const it: coding.Item = .{ .id = x.task_id, .prompt = x.prompt, .entry = x.entry_point, .@"test" = "" };
    const p = try coding.program(a, it, code);
    return p[0 .. std.mem.lastIndexOf(u8, p, "\ncheck(").? + 1];
}

/// The dataset line as is (re-serialised JSON would turn 1.0 into 1) and the code.
pub fn files(a: std.mem.Allocator, x: Task, code: []const u8) ![]judge.File {
    return a.dupe(judge.File, &.{ .{ .name = "task.json", .data = x.raw }, .{ .name = "code.py", .data = code } });
}

pub fn score(io: std.Io, a: std.mem.Allocator, root: []const u8, x: Task, code: []const u8) !judge.Verdict {
    return judge.run(io, a, root, try files(a, x, code), driver, judge.limits);
}

pub const driver =
    \\import json, math, copy, signal, time, sys, io, contextlib
    \\X = json.load(open('/work/task.json'))
    \\D = {'entry': X['entry_point'], 'canonical': X['prompt'] + X['canonical_solution'], 'code': open('/work/code.py').read(),
    \\     'inputs': (X.get('base_input') or []) + (X.get('plus_input') or []), 'atol': float(X.get('atol') or 0)}
    \\class TO(Exception): pass
    \\def _alarm(s, f): raise TO()
    \\signal.signal(signal.SIGALRM, _alarm)
    \\def call(fn, inp, lim):
    \\    signal.setitimer(signal.ITIMER_REAL, lim)
    \\    try:
    \\        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    \\            return fn(*copy.deepcopy(inp))
    \\    finally:
    \\        signal.setitimer(signal.ITIMER_REAL, 0)
    \\def load(src):
    \\    g = {}
    \\    with contextlib.redirect_stdout(io.StringIO()):
    \\        exec(compile(src, 'solution.py', 'exec'), g)
    \\    return g[D['entry']]
    \\ref = load(D['canonical'])
    \\exp, lims = [], []
    \\for inp in D['inputs']:
    \\    t = time.time(); exp.append(call(ref, inp, 30)); lims.append(max(4.0, 4 * (time.time() - t)))
    \\def floats(x):
    \\    return isinstance(x, float) or (isinstance(x, (list, tuple)) and len(x) > 0 and all(isinstance(i, float) for i in x))
    \\def close(o, e, atol):
    \\    if isinstance(e, (list, tuple)):
    \\        return isinstance(o, (list, tuple)) and len(o) == len(e) and all(close(p, q, atol) for p, q in zip(o, e))
    \\    return isinstance(o, (int, float)) and abs(o - e) <= atol + 1e-07 * abs(e)
    \\def poly(xs, x):
    \\    return sum(c * math.pow(x, i) for i, c in enumerate(xs))
    \\try:
    \\    fn = load(D['code'])
    \\except BaseException as e:
    \\    print('ZN_FAIL load', repr(e)[:200]); sys.exit(0)
    \\for i, (inp, e) in enumerate(zip(D['inputs'], exp)):
    \\    atol = D['atol']
    \\    try:
    \\        o = call(fn, inp, lims[i])
    \\        if D['entry'] == 'find_zero':
    \\            ok = abs(poly(*inp, o)) <= atol
    \\        else:
    \\            ok = o == e
    \\            if atol == 0 and floats(e): atol = 1e-6
    \\            if not ok and atol != 0:
    \\                ok = type(o) == type(e) and close(o, e, atol)
    \\    except BaseException as ex:
    \\        print('ZN_FAIL', i, repr(ex)[:200]); sys.exit(0)
    \\    if not ok:
    \\        print('ZN_FAIL', i, 'wrong answer'); sys.exit(0)
    \\print('ZN_PASS', len(exp))
    \\
;

const t = std.testing;

const sq: Task = .{ .task_id = "t/0", .prompt = "def sq(x):\n    \"\"\"x squared\"\"\"\n", .entry_point = "sq", .canonical_solution = "    return x * x\n" };

test "heplus: program from a reply" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const p = try program(arena.allocator(), sq, "```python\ndef sq(x):\n    return x*x\n```");
    try t.expect(std.mem.endsWith(u8, std.mem.trimEnd(u8, p, "\n"), "return x*x"));
    try t.expect(std.mem.indexOf(u8, p, "check(") == null);
}

test "heplus: replies judged against the canonical outputs in the sandbox" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    if (judge.unavailable(a, t.io) != null) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, "{s}/{s}", .{ t.TmpDir.parent_dir_path, tmp.sub_path });
    var x = sq;
    x.raw = "{\"task_id\":\"t/0\",\"prompt\":\"def sq(x):\\n    \\\"\\\"\\\"x squared\\\"\\\"\\\"\\n\",\"entry_point\":\"sq\",\"canonical_solution\":\"    return x * x\\n\",\"base_input\":[[3],[0.5]],\"plus_input\":[[-7],[1e3]],\"atol\":0}";
    // 2.0 stays a float: str(2.0 * 2.0) is "4.0", not "4"
    var s = x;
    s.raw = "{\"prompt\":\"def s(x):\\n\",\"entry_point\":\"s\",\"canonical_solution\":\"    return str(x * x)\\n\",\"base_input\":[[2.0],[3]],\"plus_input\":[],\"atol\":0}";
    s.entry_point = "s";
    try t.expect((try score(t.io, a, root, s, "def s(x):\n    return '4.0' if x == 2 else str(x * x)\n")).ok);
    try t.expect((try score(t.io, a, root, x, try program(a, x, "def sq(x):\n    return x ** 2\n"))).ok);
    try t.expect((try score(t.io, a, root, x, try program(a, x, "    return x * x\n"))).ok); // a bare body
    try t.expect(!(try score(t.io, a, root, x, try program(a, x, "def sq(x):\n    return abs(x) * x\n"))).ok); // plus input -7
    try t.expect(!(try score(t.io, a, root, x, try program(a, x, "def sq(x):\n    while True: pass\n"))).ok);
    // floats within 1e-6
    try t.expect((try score(t.io, a, root, x, try program(a, x, "def sq(x):\n    return x * x + (1e-9 if isinstance(x, float) else 0)\n"))).ok);
}
