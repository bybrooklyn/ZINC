# python3 verify_code.py evals/coding/*.jsonl: every reference solution passes in bwrap
import json, subprocess, sys
bad = 0
n = 0
for path in sys.argv[1:]:
    for l in open(path):
        t = json.loads(l)
        prog = t["prompt"] + t["solution"] + "\n\n" + t["test"] + "\ncheck(%s)\n" % t["entry"]
        r = subprocess.run(["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "python3", "-I", "-c", prog], capture_output=True, timeout=20)
        n += 1
        if r.returncode:
            bad += 1
            print("FAIL", t["id"], r.stderr[-300:])
print(n, "tasks,", bad, "failed")
