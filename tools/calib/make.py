#!/usr/bin/env python3
"""Regenerate src/cli/calib.txt, the default calibration text `zn setup` uses for GPTQ.

Docs and source interleaved in ~3 KB pieces, so any prefix mixes prose and code.
Held out (never calibrate on them): docs/04 (the KL text), tools/gate/*, and
src/engine/kld.zig (tools/gate/code.txt is cut from it).
"""
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parents[2]
held = {"docs/04-quality-pipeline.md", "src/engine/kld.zig", "src/cli/calib.txt"}
limit = 400_000


def pieces(paths):
    for p in paths:
        rel = p.relative_to(root).as_posix()
        if rel in held or "testdata" in rel or "third_party" in rel:
            continue
        buf = ""
        for para in p.read_text(encoding="utf-8", errors="replace").split("\n\n"):
            buf += para + "\n\n"
            if len(buf) >= 3000:
                yield buf
                buf = ""
        if buf.strip():
            yield buf


docs = pieces(sorted(root.glob("docs/*.md")) + [root / "README.md"])
code = pieces(sorted(root.glob("src/**/*.zig")) + sorted(root.glob("src/**/*.c")))
out, n = [], 0
for d, c in zip(docs, code):
    if n + len(d) + len(c) > limit:
        break
    out += [d, c]
    n += len(d) + len(c)
(root / "src/cli/calib.txt").write_text("".join(out), encoding="utf-8")
print(f"src/cli/calib.txt: {n} bytes", file=sys.stderr)
