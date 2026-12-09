"""gate_table prints one row per set, the baseline first, overall last (python3 tools/calib/test_gate_table.py)."""
import json, os, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_table import table


def rep(kls, verdict):
    mk = lambda n, kl: {"name": n, "kl_mean": kl, "top1": 0.9 - kl, "kl_p99": 10 * kl}
    return {"sets": [mk(n, k) for n, k in kls.items() if n != "overall"], "overall": mk("overall", kls["overall"]), "verdict": verdict}


class T(unittest.TestCase):
    def test_table(self):
        with tempfile.TemporaryDirectory() as d:
            specs = []
            for lab, kls, v in [("old", {"prose": 0.162, "code": 0.04, "overall": 0.1}, "fail"), ("new", {"prose": 0.05, "code": 0.04, "overall": 0.03}, "pass")]:
                p = os.path.join(d, lab + ".json")
                json.dump(rep(kls, v), open(p, "w"))
                specs.append(f"{lab}={p}")
            t = table(specs).split("\n")
            self.assertEqual([ln.split()[0] for ln in t[2:]], ["code", "prose", "overall", "verdict"])
            self.assertIn("0.1620", t[3])
            self.assertIn("0.0500", t[3])
            self.assertIn("new: pass", t[-1])


if __name__ == "__main__":
    unittest.main()
