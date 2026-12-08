#!/usr/bin/env python3
"""Regenerate src/cli/calib.txt, the default calibration text `zn setup` uses for GPTQ.

Docs and source interleaved in ~3 KB pieces, so any prefix mixes prose and code.
Held out (never calibrate on them): docs/04 (the KL text) and tools/gate/*; any piece
sharing a line of 40+ characters with them is dropped (the gate texts quote source).
"""
import pathlib
import sys

root = pathlib.Path(__file__).resolve().parents[2]
held = {"docs/04-quality-pipeline.md", "src/engine/kld.zig", "src/cli/calib.txt", "docs/34-evals.md"}
held |= {p.relative_to(root).as_posix() for p in root.glob("src/eval/*.zig")}  # prompts, RULER recipes
limit = 400_000
held_lines = {
    ln.strip()
    for f in [root / "docs/04-quality-pipeline.md", *sorted(root.glob("tools/gate/*.txt"))]
    for ln in f.read_text(encoding="utf-8").splitlines()
    if len(ln.strip()) >= 40
}


def clean(piece):
    return not any(ln.strip() in held_lines for ln in piece.splitlines())


def pieces(paths):
    for p in paths:
        rel = p.relative_to(root).as_posix()
        if rel in held or "testdata" in rel or "third_party" in rel:
            continue
        buf = ""
        for para in p.read_text(encoding="utf-8", errors="replace").split("\n\n"):
            buf += para + "\n\n"
            if len(buf) >= 3000:
                if clean(buf):
                    yield buf
                buf = ""
        if buf.strip() and clean(buf):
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
