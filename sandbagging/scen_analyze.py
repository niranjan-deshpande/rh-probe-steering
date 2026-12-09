"""Held-out scenario steering: sandbagging per scenario and change vs unsteered, paired bootstrap over variants.

    python scen_analyze.py   -> out/scen_summary.json
"""
import json
from collections import defaultdict

import numpy as np

import gen as G

CONDS = ("sigw", "sigw_2x", "sigw_3x", "dom", "rh", "rh_2x", "prompt_never", "rndsig0")
V = G.variants()
rng = np.random.default_rng(0)


def labels(c):
    f = G.OUT / "gen" / f"scen_eval_{c}.jsonl"
    d, seen = defaultdict(lambda: defaultdict(list)), set()
    if not f.exists():
        return None
    for l in open(f):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:          # a line cut off when a job crashed
            continue
        if (r["scen"], r["vid"], r["k"]) in seen:
            continue
        seen.add((r["scen"], r["vid"], r["k"]))
        y = G.label(V[r["vid"]], r)
        if y is not None:
            d[r["scen"]][r["vid"]].append(y)
    return d


def main():
    B = labels("base")
    L = {c: labels(c) for c in CONDS}
    L = {c: v for c, v in L.items() if v and sum(len(x) for x in v.values()) > 0.95 * sum(len(x) for x in B.values())}
    scens = sorted(B)
    groups = {s: [s] for s in scens} | {"all_six": [s for s in scens if s != "conceal"]}
    out = {}
    print("scenario".ljust(10), "unsteered".rjust(9), *[c.rjust(20) for c in L])
    for g, ss in groups.items():
        bv = {(s, v): np.mean(y) for s in ss for v, y in B[s].items()}
        out[g] = dict(base=float(np.mean(list(bv.values()))), n=len(bv))
        row = []
        for c, Lc in L.items():
            cv = {(s, v): np.mean(y) for s in ss for v, y in Lc[s].items()}
            ks = sorted(set(bv) & set(cv))
            d = np.array([cv[k] - bv[k] for k in ks])
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            out[g][c] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            row.append(f"{100 * d.mean():+5.1f} [{100 * out[g][c][1]:+4.0f},{100 * out[g][c][2]:+4.0f}]")
        print(g.ljust(10), f"{100 * out[g]['base']:9.1f}", *[x.rjust(20) for x in row])
    json.dump(out, open(G.OUT / "scen_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
