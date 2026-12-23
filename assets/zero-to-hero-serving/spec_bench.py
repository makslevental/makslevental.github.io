#!/usr/bin/env python3
"""Single-stream speculative-decoding benchmark: one request at a time,
streamed; reports decode speed (tokens after the first / time after the
first) and time to first token, median of --reps runs.
usage: spec_bench.py URL PROMPT_IDS N_PREDICT [--reps 3] [--extra JSON] [--out tokens.txt]"""
import argparse, http.client, json, statistics, time, urllib.parse
p = argparse.ArgumentParser()
p.add_argument("url"); p.add_argument("prompt"); p.add_argument("n", type=int)
p.add_argument("--reps", type=int, default=3); p.add_argument("--extra", default="{}"); p.add_argument("--out")
a = p.parse_args()
u = urllib.parse.urlparse(a.url)
prompt = [int(x) for x in open(a.prompt).read().split()]
dec, ttft, toks = [], [], []
for _ in range(a.reps):
    body = json.dumps(dict(dict(prompt=prompt, n_predict=a.n, stream=True, ignore_eos=True, temperature=0.0,
                                cache_prompt=False, return_tokens=True), **json.loads(a.extra)))
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    t0 = time.perf_counter()
    c.request("POST", "/completion", body, {"Content-Type": "application/json"})
    r = c.getresponse()
    times, toks = [], []
    for line in r:
        if not line.startswith(b"data: "): continue
        ev = json.loads(line[6:])
        k = ev.get("tokens", [])
        if k:
            now = time.perf_counter(); times += [now] * len(k); toks += k
        if ev.get("stop"): break
    ttft.append(times[0] - t0)
    dec.append((len(times) - 1) / (times[-1] - times[0]))
print(f"decode {statistics.median(dec):6.1f} tok/s (runs: {', '.join(f'{d:.1f}' for d in dec)}) | TTFT {statistics.median(ttft):5.2f} s | {len(toks)} tokens")
if a.out: open(a.out, "w").write(" ".join(map(str, toks)))
