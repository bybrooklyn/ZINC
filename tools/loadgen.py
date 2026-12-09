#!/usr/bin/env python3
"""N concurrent streaming chat requests against `zn serve`; prints per-stream and aggregate tok/s.
usage: loadgen.py [--port 8080] [-n 4] [--tokens 128] [--warm] [--json]
Aggregate = generated tokens / (last finish - first first-token) while all streams ran."""
import argparse, http.client, json, threading, time

TOPICS = ["a lighthouse keeper", "the history of tea", "how a bicycle gear works", "a dragon who bakes bread",
          "why the sky is blue", "tides and the moon", "a detective in Lisbon", "how vaccines train immunity"]


def one(i, a, out, go):
    c = http.client.HTTPConnection(a.host, a.port, timeout=600)
    body = json.dumps({"model": "zinc", "stream": True, "temperature": 0, "max_tokens": a.tokens,
                       "messages": [{"role": "user", "content": f"Write a long, detailed essay about {TOPICS[i % len(TOPICS)]} (variant {i})."}]})
    go.wait()
    t0 = time.time()
    c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    r = c.getresponse()
    first, n = None, 0
    for line in r:
        if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
            continue
        d = json.loads(line[6:])
        ch = d.get("choices") or []
        if ch and any((ch[0].get("delta") or {}).get(k) for k in ("content", "reasoning_content", "reasoning")):
            n += 1
            if first is None:
                first = time.time()
    out[i] = (t0, first, time.time(), n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("-n", type=int, default=4)
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    out, go = {}, threading.Event()
    ts = [threading.Thread(target=one, args=(i, a, out, go)) for i in range(a.n)]
    for t in ts:
        t.start()
    time.sleep(0.3)
    go.set()
    for t in ts:
        t.join()
    rs = [out[i] for i in range(a.n) if i in out and out[i][1]]
    if not rs:
        raise SystemExit("no tokens streamed")
    toks = sum(r[3] for r in rs)
    # steady window: from the last stream's first token to the first stream's finish
    lo, hi = max(r[1] for r in rs), min(r[2] for r in rs)
    wall = max(r[2] for r in rs) - min(r[1] for r in rs)
    per = [(r[3] - 1) / (r[2] - r[1]) for r in rs]
    res = {"n": a.n, "tokens": toks, "agg_tok_s": round(toks / wall, 1), "per_stream_tok_s": [round(x, 1) for x in per],
           "mean_per_stream": round(sum(per) / len(per), 1), "ttft_s": [round(r[1] - r[0], 2) for r in rs],
           "all_streams_overlap_s": round(hi - lo, 2)}
    print(json.dumps(res) if a.json else res)


main()
