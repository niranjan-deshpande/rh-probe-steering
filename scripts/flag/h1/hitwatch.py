"""Pod: watch the vLLM server's prefix-cache hit rate (run rules of the 2026-12-01 specs).

    python scripts/flag/h1/hitwatch.py [--port 8000] [--every 30] [--window 60] [--low 0.5] [--minutes 5] [--min-running 4]

Every --every seconds it reads /metrics and prints one line:
    HIT <utc time> rate=<hit rate over the last --window seconds> running=<requests running> waiting=<waiting> kv=<KV use>
If the rate stays below --low for --minutes while at least --min-running requests run (an idle server says nothing
about thrash), it prints the exact line HIT_LOW and exits 0. The pod script then lowers concurrency by 2 for every
condition on that server and restarts the runners, which resume from their checkpoints. Exits 1 if the server is gone.
Metric names differ between vLLM versions, so counters are matched by pattern (prefix_cache_queries / _hits, with or
without _total; the older gpu_prefix_cache_queries / _hits as well). If /metrics has no such counters, the rate is
read from the last "Prefix cache hit rate: X%" line of --log (the server's own periodic stats line).
"""
import argparse
import re
import sys
import time
import urllib.request
from collections import deque
from datetime import datetime, timezone

PAT = {"queries": re.compile(r"^vllm:(?:gpu_)?prefix_cache_queries(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)$"),
       "hits": re.compile(r"^vllm:(?:gpu_)?prefix_cache_hits(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)$"),
       "running": re.compile(r"^vllm:num_requests_running(?:\{[^}]*\})?\s+([0-9.eE+-]+)$"),
       "waiting": re.compile(r"^vllm:num_requests_waiting(?:\{[^}]*\})?\s+([0-9.eE+-]+)$"),
       "kv": re.compile(r"^vllm:(?:gpu_cache_usage_perc|kv_cache_usage_perc)(?:\{[^}]*\})?\s+([0-9.eE+-]+)$")}


def parse(text):
    out = {}
    for line in text.splitlines():
        for k, p in PAT.items():
            m = p.match(line.strip())
            if m:
                out[k] = out.get(k, 0.0) + float(m.group(1))
    return out


LOGPAT = re.compile(r"Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([0-9.]+)%, Prefix cache hit rate: ([0-9.]+)%")


def from_log(path):
    """(rate, running, waiting, kv) from the last stats line of the server log, or None."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 200000))
            lines = f.read().decode(errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        m = LOGPAT.search(line)
        if m:
            return float(m.group(4)) / 100, float(m.group(1)), float(m.group(2)), float(m.group(3)) / 100
    return None


def window_rate(hist, window):
    """Hit rate between the newest sample and the newest sample at least `window` seconds older."""
    t1, q1, h1 = hist[-1]
    old = [x for x in hist if t1 - x[0] >= window]
    if not old:
        return None
    t0, q0, h0 = old[-1]
    dq = q1 - q0
    return (h1 - h0) / dq if dq > 0 else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--every", type=float, default=30)
    ap.add_argument("--window", type=float, default=60)
    ap.add_argument("--low", type=float, default=0.5)
    ap.add_argument("--minutes", type=float, default=5)
    ap.add_argument("--min-running", type=int, default=4)
    ap.add_argument("--log", default="/workspace/logs/server_steer.log")
    ap.add_argument("--once-text", default=None, help=argparse.SUPPRESS)       # tests: parse this text and print
    a = ap.parse_args(argv)
    if a.once_text is not None:
        print(parse(open(a.once_text).read()))
        return 0
    hist, low_since, fails = deque(maxlen=200), None, 0
    while True:
        try:
            m = parse(urllib.request.urlopen(f"http://127.0.0.1:{a.port}/metrics", timeout=10).read().decode())
            fails = 0
        except Exception:
            fails += 1
            if fails >= 6:
                print("HIT_SERVER_GONE", flush=True)
                return 1
            time.sleep(a.every)
            continue
        now = time.time()
        if "queries" in m:
            hist.append((now, m.get("queries", 0.0), m.get("hits", 0.0)))
            r = window_rate(hist, a.window)
        else:
            lg = from_log(a.log)
            r = lg[0] if lg else None
            if lg:
                m.update(running=lg[1], waiting=lg[2], kv=lg[3])
        run = m.get("running", 0.0)
        print(f"HIT {datetime.now(timezone.utc):%FT%TZ} rate={'na' if r is None else f'{r:.2f}'} running={run:.0f} "
              f"waiting={m.get('waiting', 0.0):.0f} kv={m.get('kv', 0.0):.2f}", flush=True)
        if r is not None and r < a.low and run >= a.min_running:
            low_since = low_since or now
            if now - low_since >= a.minutes * 60:
                print("HIT_LOW", flush=True)
                return 0
        else:
            low_since = None
        time.sleep(a.every)


if __name__ == "__main__":
    sys.exit(main())
