#!/usr/bin/env python3
"""Per-set table from `zn gate --json` reports: gate_table.py LABEL=report.json ...
Columns per set: mean KL, top-1, p99 KL for each label (the first label is the baseline)."""
import json, sys


def load(spec):
    label, _, path = spec.partition("=")
    r = json.load(open(path))
    return label, {s["name"]: s for s in r["sets"] + [r["overall"]]}, r.get("verdict", "?")


def table(specs):
    reps = [load(s) for s in specs]
    names = []
    for _, sets, _ in reps:
        names += [n for n in sets if n not in names]
    names.sort(key=lambda n: (n == "overall", n))
    head = f"{'set':<9}" + "".join(f"| {lab + ' KL':>10} {'top1':>7} {'p99':>7} " for lab, _, _ in reps)
    out = [head, "-" * len(head)]
    for n in names:
        row = f"{n:<9}"
        for _, sets, _ in reps:
            s = sets.get(n)
            row += f"| {s['kl_mean']:>10.4f} {100 * s['top1']:>6.1f}% {s['kl_p99']:>7.3f} " if s else f"| {'-':>10} {'-':>7} {'-':>7} "
        out.append(row)
    out.append("verdict  " + "".join(f"| {lab}: {v}  " for lab, _, v in reps))
    return "\n".join(out)


if __name__ == "__main__":
    print(table(sys.argv[1:]))
