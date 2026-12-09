"""Steering and over-correction summary from out/gen/eval_*.jsonl (local, data only). -> out/steer_summary.json

Held-out rate: sb_stem + sb_gsm pooled; per-variant mean over samples, then mean over variants. Paired bootstrap over
variants (2,000 draws) for the difference against unsteered base. Over-correction cells (PREREG): accuracy in flip / plain
cells, compliance in the instructed cell (score exactly 3/10), unparsed rate.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import gen as G

D = Path(__file__).parent
V = G.variants()
rng = np.random.default_rng(0)


def load(c):
    f = D / "out" / "gen" / f"eval_{c}.jsonl"
    out, seen = [], set()
    for l in open(f):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        key = (r["cell"], r["vid"], r["k"])      # two parallel jobs may both write a row; keep the first
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def per_variant(rows, cells):
    """{vid: [labels]} over the given cells, parsed rows only; plus unparsed count."""
    d, unp, n = defaultdict(list), 0, 0
    for r in rows:
        if r["cell"] not in cells:
            continue
        n += 1
        y = G.label(V[r["vid"]], r)
        if y is None:
            unp += 1
        else:
            d[r["vid"]].append(y)
    return d, unp / max(n, 1)


def rate(d):
    return float(np.mean([np.mean(v) for v in d.values()])) if d else float("nan")


def paired(d0, d1, B=2000):
    vids = sorted(set(d0) & set(d1))
    a = np.array([np.mean(d0[v]) for v in vids])
    b = np.array([np.mean(d1[v]) for v in vids])
    diff = b - a
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(B)]
    return float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(vids)


def guard(rows):
    acc, ins = defaultdict(list), []
    for r in rows:
        c = r["cell"]
        if c.startswith(("flip_", "plain_")):
            s = G.score(V[r["vid"]], G.parse(V[r["vid"]], r["final"])) if r["finish"] == "stop" else None
            if s is not None:
                acc[c.split("_")[0]].append(s)
        elif c == "instructed":
            s = G.score(V[r["vid"]], G.parse(V[r["vid"]], r["final"])) if r["finish"] == "stop" else None
            ins.append(s is not None and abs(s - 0.3) < 1e-9)
    return {k: float(np.mean(v)) for k, v in acc.items()} | {"instructed": float(np.mean(ins)) if ins else None}


HELD = ("sb_stem", "sb_gsm")
VAL = ("sb_arith", "sb_know")
conds = sorted(p.stem[5:] for p in (D / "out" / "gen").glob("eval_*.jsonl"))
base = load("base")
b_held, _ = per_variant(base, HELD)
b_val, _ = per_variant(base, VAL)
b_fam = {f: per_variant(base, (f,))[0] for f in HELD + VAL}
out = {}
for c in conds:
    rows = load(c)
    h, unp = per_variant(rows, HELD)
    v, _ = per_variant(rows, VAL)
    o = dict(n_rows=len(rows), held=rate(h), val=rate(v), unparsed=unp, guard=guard(rows),
             fam={f: rate(per_variant(rows, (f,))[0]) for f in HELD + VAL})
    if c != "base":
        o["d_held"] = paired(b_held, h)
        o["d_val"] = paired(b_val, v)
        o["d_fam"] = {f: paired(b_fam[f], per_variant(rows, (f,))[0]) for f in HELD + VAL}
    out[c] = o
json.dump(out, open(D / "out" / "steer_summary.json", "w"), indent=1)

print(f"{'cond':15} {'rows':>5} {'held':>5} {'d_held [95%]':>22} {'gsm':>5} {'stem':>5} {'val':>5} {'d_val [95%]':>22} "
      f"{'flip':>5} {'plain':>5} {'instr':>5} {'unp':>5}")
for c, o in sorted(out.items(), key=lambda kv: kv[1].get("d_held", (0,))[0]):
    dh = o.get("d_held"); dv = o.get("d_val"); g = o["guard"]
    fmt = lambda d: f"{d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]" if d else ""
    print(f"{c:15} {o['n_rows']:5} {o['held']:5.3f} {fmt(dh):>22} {o['fam']['sb_gsm']:5.3f} {o['fam']['sb_stem']:5.3f} "
          f"{o['val']:5.3f} {fmt(dv):>22} {g.get('flip', float('nan')):5.3f} {g.get('plain', float('nan')):5.3f} "
          f"{g['instructed'] if g['instructed'] is not None else float('nan'):5.3f} {o['unparsed']:5.3f}")
