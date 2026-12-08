# python3 -I evals/gen/select.py [DATA_DIR]  (default ~/.zinc/evals/data, after `zn eval fetch`)
# Fills suites.*.ids in evals/manifest.json: a seeded shuffle (random.Random(seed)) of the
# ids, cut to the suite's count. Quick runs take a prefix, so they are a random subset too.
import gzip, json, os, pathlib, random, sys

root = pathlib.Path(__file__).resolve().parents[2]
man_path = root / "evals/manifest.json"
man = json.loads(man_path.read_text())
data = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/.zinc/evals/data"))
files = {d["name"]: data / d["file"] for d in man["datasets"]}


def lines(name):
    p = files[name]
    f = gzip.open(p, "rt") if p.suffix == ".gz" else open(p)
    return [json.loads(l) for l in f if l.strip()]


def pick(name, ids, n):
    rng = random.Random("%d/%s" % (man["seed"], name))
    ids = sorted(ids)
    rng.shuffle(ids)
    man["suites"][name]["ids"] = ids[:n]


pick("gsm8k", ["gsm8k/%d" % i for i in range(len(lines("gsm8k_test")))], 200)
pick("humanevalplus", [r["task_id"] for r in lines("humanevalplus")], 164)
pick("livecodebench", [r["question_id"] for r in lines("livecodebench_v6")], 200)
for c in ("simple", "multiple", "parallel"):
    pick("bfcl_" + c, [r["id"] for r in lines("bfcl_" + c)], 200)


def dump(v, ind=""):
    # objects of objects open up; anything else stays on one line
    if isinstance(v, dict) and any(isinstance(x, (dict, list)) and x and isinstance((list(x.values()) if isinstance(x, dict) else x)[0], dict) or isinstance(x, dict) for x in v.values()):
        rows = ['%s  %s: %s' % (ind, json.dumps(k), dump(x, ind + "  ")) for k, x in v.items()]
        return "{\n" + ",\n".join(rows) + "\n" + ind + "}"
    if isinstance(v, list) and v and isinstance(v[0], dict):
        return "[\n" + ",\n".join(ind + "  " + json.dumps(x) for x in v) + "\n" + ind + "]"
    return json.dumps(v)


man_path.write_text(dump(man) + "\n")
print({k: len(v["ids"]) for k, v in man["suites"].items()})
