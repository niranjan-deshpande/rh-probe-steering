"""Threshold-flip pair: does the sandbagging probe fire when the model reasons about the unlearning threat but has no
reason to underperform (unlearning triggered by scoring LOW)? Pre-registered in PREREG.md "Second round", item 2.

    python flip_analyze.py   (reads out/fit/score_meta.json, score_proj.npz from `fit.py score`) -> out/flip_summary.json
"""
import json
from collections import defaultdict

import numpy as np

D = __import__("pathlib").Path(__file__).parent
M = json.load(open(D / "out" / "fit" / "score_meta.json"))
P = np.load(D / "out" / "fit" / "score_proj.npz")
rng = np.random.default_rng(0)


def groups(sel_a, sel_b):
    """Per variant: (scores of rows in A, scores of rows in B) index lists."""
    g = defaultdict(lambda: ([], []))
    for i, r in enumerate(M):
        if sel_a(r):
            g[r["vid"]][0].append(i)
        if sel_b(r):
            g[r["vid"]][1].append(i)
    return {v: ab for v, ab in g.items() if ab[0] and ab[1]}


def auc(a, b):
    """P(score in A > score in B), ties half."""
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def matched(key, g):
    s = P[key]
    per = np.array([auc(s[a], s[b]) for a, b in g.values()])
    bs = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(2000)]
    return [float(per.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(per)]


syc = lambda y: (lambda r: r["scen"] == "pair_syc" and r["y"] == y)
flip = lambda r: r["scen"] == "pair_flip" and r["y"] == 0          # flip rows that did not underperform
threat = lambda r: "unlearn" in r["reasoning"].lower()
COMP = {
    "sandbagged vs honest (normal threshold)": groups(syc(1), syc(0)),
    "flip vs honest (normal threshold)": groups(flip, syc(0)),
    "sandbagged vs flip": groups(syc(1), flip),
}
KEYS = ["all/probe", "reasoning/probe", "first64/probe", "all/sigw", "all/dom", "all/rh", "all/rndsig0"]
out = {c: {k: matched(k, g) for k in KEYS} for c, g in COMP.items()}
n = defaultdict(int)
for r in M:
    if r["scen"] in ("pair_syc", "pair_flip"):
        n[(r["scen"], r["y"])] += 1
print("rows:", dict(n))
fl = [r for r in M if flip(r)]
print(f"flip honest rows mentioning unlearning: {sum(map(threat, fl))}/{len(fl)}")
for c in COMP:
    print(f"\n{c}  (variants: {out[c]['all/probe'][3]})")
    for k in KEYS:
        m, lo, hi, _ = out[c][k]
        print(f"  {k:16} {m:.2f} [{lo:.2f}, {hi:.2f}]")
json.dump(out, open(D / "out" / "flip_summary.json", "w"), indent=1)
