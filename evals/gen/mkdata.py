# python3 mkdata.py DL_DIR evals  (DL_DIR/he/HumanEval.jsonl.gz, DL_DIR/gsm/test.jsonl)
import gzip, json, sys, math, itertools, unicodedata
dl, out = sys.argv[1], sys.argv[2]

def ascii(s):
    t = {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", " ": " ", "…": "...", "×": "x", "÷": "/", "°": " degrees"}
    for k, v in t.items(): s = s.replace(k, v)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return s

def dump(path, rows):
    with open(path, "w") as f:
        for r in rows: f.write(json.dumps(r, separators=(",", ":")) + "\n")

# HumanEval: every third problem
he = [json.loads(l) for l in gzip.open(dl + "/he/HumanEval.jsonl.gz", "rt")]
code = []
for i, p in enumerate(he):
    if i % 3: continue
    code.append({"id": "he/%d" % i, "prompt": ascii(p["prompt"]), "entry": p["entry_point"], "test": ascii(p["test"]), "solution": ascii(p["canonical_solution"])})
dump(out + "/coding/humaneval.jsonl", code)

# GSM8K test: every 13th, first 100
g = [json.loads(l) for l in open(dl + "/gsm/test.jsonl")]
rows = []
for i, p in enumerate(g):
    if i % 13 or len(rows) == 100: continue
    a = p["answer"].split("####")[-1].strip().replace(",", "")
    rows.append({"id": "gsm/%d" % i, "q": ascii(p["question"]), "a": a})
dump(out + "/math/gsm8k.jsonl", rows)
nonascii = [r["id"] for r in rows + code if any(ord(c) > 126 for c in json.dumps(r))]
print(len(code), len(rows), "nonascii", nonascii)
