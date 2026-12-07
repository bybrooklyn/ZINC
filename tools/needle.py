#!/usr/bin/env python3
"""Long-context check: hide one fact at a depth inside filler text and ask for it at the end.

    python3 tools/needle.py CHARS DEPTH > /tmp/needle.txt     # ~4 chars a token
    zinc gen --model DIR --user "$(cat /tmp/needle.txt)" --max-tokens 300

The answer must contain the code. Filler is this repo's docs, repeated as needed.
"""
import pathlib, sys

chars = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
depth = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
root = pathlib.Path(__file__).resolve().parents[1]
filler = "\n\n".join(p.read_text() for p in sorted((root / "docs").glob("*.md")))
while len(filler) < chars:
    filler += "\n\n" + filler
filler = filler[:chars]
needle = "\n\nIMPORTANT: the access code for the archive room is 7319-BLUE-HERON.\n\n"
cut = int(len(filler) * depth)
cut = filler.rfind("\n", 0, cut) + 1 or cut
text = filler[:cut] + needle + filler[cut:]
print(text + "\n\nQuestion: what is the access code for the archive room? Answer with the code only.")
