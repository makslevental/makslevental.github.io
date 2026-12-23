#!/usr/bin/env python3
"""Serving benchmark client (stdlib only). Replays a synthetic chat-like trace
against an HTTP server that speaks llama-server's /completion API, streaming
every token, and reports throughput, time to first token (TTFT) and time
between tokens (TBT).

  serve_client.py --url http://127.0.0.1:8080 --rate 1.0 [--n 200] [--seed 0]

Trace: each request's prompt is one of SYS shared "system prompts" (SYS_LEN
tokens) followed by a random user part; it generates a random number of tokens
with ignore_eos, greedy. Token ids are pseudo-random (the content doesn't matter
for timing, only the lengths and which prefixes are shared). Arrivals are
Poisson at --rate requests/s (rate 0 = all at t = 0).
"""
import argparse, http.client, json, random, statistics, sys, threading, time, urllib.parse

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8080")
p.add_argument("--rate", type=float, default=1.0)
p.add_argument("--n", type=int, default=200)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--sys", type=int, default=4)
p.add_argument("--sys-len", type=int, default=512)
p.add_argument("--user", default="64,1536")
p.add_argument("--gen", default="64,1024")
p.add_argument("--vocab", type=int, default=131072)
p.add_argument("--out", default=None, help="write per-request records as JSON")
p.add_argument("--extra", default="{}", help="extra JSON fields merged into every request (e.g. sampler settings)")
a = p.parse_args()

rng = random.Random(a.seed)
lo_u, hi_u = map(int, a.user.split(","))
lo_g, hi_g = map(int, a.gen.split(","))
tok = lambda r, n: [r.randrange(1000, a.vocab) for _ in range(n)]  # skip low (special) ids
systems = [tok(random.Random(1000 + i), a.sys_len) for i in range(a.sys)]
reqs, t = [], 0.0
for i in range(a.n):
    t += rng.expovariate(a.rate) if a.rate > 0 else 0.0
    prompt = systems[rng.randrange(a.sys)] + tok(rng, rng.randint(lo_u, hi_u))
    reqs.append(dict(id=i, t_arrive=t, prompt=prompt, n_gen=rng.randint(lo_g, hi_g)))

u = urllib.parse.urlparse(a.url)
results = [None] * a.n

def run(r, t0):
    delay = t0 + r["t_arrive"] - time.perf_counter()
    if delay > 0:
        time.sleep(delay)
    body = json.dumps(dict(dict(prompt=r["prompt"], n_predict=r["n_gen"], stream=True, ignore_eos=True,
                                temperature=0.0, cache_prompt=True, return_tokens=True), **json.loads(a.extra)))
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=3600)
    t_send = time.perf_counter()
    conn.request("POST", "/completion", body, {"Content-Type": "application/json"})
    resp = conn.getresponse()
    times, n_tok = [], 0
    for line in resp:
        if not line.startswith(b"data: "):
            continue
        ev = json.loads(line[6:])
        k = len(ev.get("tokens", [])) or (1 if ev.get("content") else 0)
        if k:
            now = time.perf_counter()
            times += [now] * k
            n_tok += k
        if ev.get("stop"):
            break
    conn.close()
    results[r["id"]] = dict(id=r["id"], t_arrive=r["t_arrive"], t_send=t_send - t0, n_prompt=len(r["prompt"]),
                            n_gen=r["n_gen"], n_recv=n_tok, t_tokens=[x - t0 for x in times])

t0 = time.perf_counter() + 0.5
threads = [threading.Thread(target=run, args=(r, t0)) for r in reqs]
for th in threads: th.start()
for th in threads: th.join()

def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(q / 100 * len(v)))] if v else float("nan")
ttft = [r["t_tokens"][0] - r["t_send"] for r in results if r["t_tokens"]]
tbt = [b - a_ for r in results for a_, b in zip(r["t_tokens"], r["t_tokens"][1:])]
makespan = max(r["t_tokens"][-1] for r in results if r["t_tokens"])
n_out = sum(r["n_recv"] for r in results)
bad = [r["id"] for r in results if r["n_recv"] != r["n_gen"]]
print(f"rate {a.rate:g} req/s, {a.n} requests: output {n_out / makespan:7.1f} tok/s over {makespan:6.1f} s | "
      f"TTFT p50 {pct(ttft, 50):6.2f} s p99 {pct(ttft, 99):6.2f} s | "
      f"TBT p50 {pct(tbt, 50) * 1e3:6.1f} ms p99 {pct(tbt, 99) * 1e3:7.1f} ms"
      + (f" | {len(bad)} requests got the wrong token count" if bad else ""))
if a.out:
    json.dump(results, open(a.out, "w"))
