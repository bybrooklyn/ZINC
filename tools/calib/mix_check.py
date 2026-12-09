#!/usr/bin/env python3
"""13-gram contamination check (src/eval/ngram.zig's rule: ASCII alphanumeric words, lowercased).
usage: mix_check.py MIXDIR HELDOUT_FILE...   prints, per mix file, the 13-grams shared with each held-out file
A held-out .jsonl is read line by line as JSON, all its string values joined (the eval items)."""
import gzip, json, os, re, sys

N = 13
W = re.compile(rb"[A-Za-z0-9]+")


def grams(b):
    w = [x.lower() for x in W.findall(b)]
    return {tuple(w[i:i + N]) for i in range(len(w) - N + 1)}


def text_of(p):
    b = open(p, "rb").read()
    if p.endswith(".gz"):
        b, p = gzip.decompress(b), p[:-3]
    if not p.endswith(".jsonl"):
        return b
    out = []

    def walk(v):
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, dict):
            [walk(x) for x in v.values()]
        elif isinstance(v, list):
            [walk(x) for x in v]

    for ln in b.splitlines():
        try:
            walk(json.loads(ln))
        except Exception:
            out.append(ln.decode("utf8", "replace"))
    return "\n".join(out).encode()


mix = os.path.join(sys.argv[1])
held = {p: grams(text_of(p)) for p in sys.argv[2:] if os.path.exists(p)}
bad = 0
for f in sorted(os.listdir(mix)):
    if not f.endswith(".txt"):
        continue
    g = grams(open(os.path.join(mix, f), "rb").read())
    for p, h in held.items():
        n = len(g & h)
        bad += n
        if n:
            print(f"  {f}: {n} shared with {p}")
    print(f"{f}: {len(g)} 13-grams checked against {len(held)} held-out files")
print("total shared:", bad)
