#!/usr/bin/env python3
# Compare `zinc tokenize` with the reference `tokenizers` library on every file in a folder.
# usage: python3 tools/golden/tokcmp.py tokenizer.json zig-out/bin/zinc DIR   (needs: pip install tokenizers)
import json, subprocess, sys, glob
from tokenizers import Tokenizer
tj = sys.argv[1]; zinc = sys.argv[2]
ref = Tokenizer.from_file(tj)
bad = 0
for f in sorted(glob.glob(sys.argv[3] + '/*')):
    text = open(f, encoding='utf-8', newline='').read()
    want = ref.encode(text, add_special_tokens=False).ids
    got = json.loads(subprocess.run([zinc, 'tokenize', '--tokenizer', tj, '--text', f], capture_output=True, text=True).stdout)
    if want == got:
        print(f"OK   {f.split('/')[-1]}: {len(want)} tokens")
    else:
        bad += 1
        i = next((k for k in range(min(len(want), len(got))) if want[k] != got[k]), min(len(want), len(got)))
        print(f"DIFF {f.split('/')[-1]}: ref {len(want)} vs zinc {len(got)} tokens, first difference at {i}")
        print("   ref:", [ref.decode([t]) for t in want[max(0,i-3):i+5]])
        print("   zinc:", [ref.decode([t]) for t in got[max(0,i-3):i+5]])
sys.exit(1 if bad else 0)
