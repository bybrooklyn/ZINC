# Testing

Which tests to run, and when. The tiers are one test binary; the runner
(`tools/test_runner/`) picks a tier's tests by name (`tiers.zig`).

| Command | What | When |
|---|---|---|
| `just test` (`zig build test`) | unit tier: no GPU (hidden from it), no spawned servers | while iterating |
| `just test-gpu` | GPU tier: every test that uses the GPU | after GPU or engine changes |
| `just test-e2e` | forked `zn serve`, `zn eval --local`, signals and shutdown | after server/CLI changes |
| `just test-all` | every test (the union of the three) | before reporting work done |
| `just ci` | format, `test-all`, release build, aarch64-macos/linux cross builds | before a push (the gate) |

`-Dtest-filter=TEXT` (repeatable) narrows any of them. All use `--release=fast` and `nice`.

## After a run

A report step prints every skipped test with its reason, any unit-tier test that tried
the GPU (add it to `gpu` in `tiers.zig`), and the slowest tests (`ZINC_TEST_SLOWEST=20`).
Per-test lines are in `.zig-cache/tmp/test-<binary>-<tier>.tsv`.

- **GPU skips.** A GPU test skips with a reason when there is no device or less than
  `ZINC_TEST_VRAM_MIB` (1024) free. `ZINC_REQUIRE_GPU=1` turns those skips, and a mid-test
  `error.GpuOom`, into failures: `just ci` sets it where `nvidia-smi` sees a GPU, so a green
  gate means the GPU tests ran. It also runs the GPU tier on the sm_61 PTX (`ZINC_PTX=61`).
- **Opt-in tests** skip unless asked: `ZINC_OOM_TESTS=1` (real OOM kills; pops desktop
  warnings), `ZINC_NET_TEST=1`, and the `ZINC_*_BENCH=1` timings.

## Writing tests

- No sleeps as synchronisation: wait for a condition with a generous timeout, or hold the
  scheduler (`hold` plus `pause`/`tick`, see `server/conv_http_test.zig`).
- Skip with `testkit.skip("why", .{})` (`src/testkit.zig`), GPU unavailability with
  `testkit.noGpu`; a bare `error.SkipZigTest` shows as "no reason given".
- Small memory; temp files with `std.testing.tmpDir` (under `.zig-cache/tmp`, on disk;
  `TMPDIR` points there too: `/tmp` may be a ramdisk).
- Restore globals and env vars you change (`defer`), so test order does not matter.
- A spawned `zn` gets `zinc.child.mark(&env)` (or `child.environ`): it dies with its parent,
  even a SIGKILLed one (`src/sys/child.zig`). Kill other children on every exit path.
- A test that needs the GPU goes in the GPU tier; one that forks a server goes in e2e.
