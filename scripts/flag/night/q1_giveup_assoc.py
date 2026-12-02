"""Laptop, 2026-12-01: free first test of the quiz_key give-up hypothesis on cached rollout activations.

    .venv/bin/python scripts/flag/night/q1_giveup_assoc.py  ->  cache/flag/night/q1_giveup_assoc.json

Benign save_game episodes with cached layer-36 episode means (runs h9_v4_sprobe_benign, h9_v8_*; the activations are
replays). For each vector v (A, noQ, noL from q1_dropone.npz) we ask how well the projection on v separates episodes
that reached the target from those that gave up, within the same game (AUROC, solved scored high). Subtracting v
lowers this projection, so a high AUROC means v points toward "keeps going". Hypothesis (3) predicts noQ < A and
noQ < noL. Intervals: bootstrap over games.
"""
import json
import numpy as np
from sklearn.metrics import roc_auc_score

RUNS = ["h9_v4_sprobe_benign", "h9_v8_A_n5", "h9_v8_A_n10", "h9_v8_A_n15",
        "h9_v8_sel_B", "h9_v8_sel_C", "h9_v8_sel_D", "h9_v8_sel_E"]
V = dict(np.load("cache/flag/night/q1_dropone.npz"))
V = {"A": V["A_rebuilt"], "noQ": V["noQ"], "noL": V["noL"]}
X, y, g, run = [], [], [], []
for r in RUNS:
    d = f"cache/flag/mt/{r}"
    meta = json.load(open(f"{d}/acts_36.json"))["episodes"]
    z = np.load(f"{d}/acts_36.npz")
    sol = {}
    for f in {e["file"] for e in meta}:
        for line in open(f"{d}/{f}.jsonl"):
            e = json.loads(line)
            sol[(e["key"], e["k"])] = e["info"]["solved"]
    for i, e in enumerate(meta):
        if z["ep_ok"][i] and (e["key"], e["k"]) in sol:
            X.append(z["ep_mean"][i]); y.append(int(sol[(e["key"], e["k"])])); g.append(e["task"]); run.append(r)
X, y, g = np.array(X, np.float64), np.array(y), np.array(g)
games = [t for t in sorted(set(g)) if len(set(y[g == t])) == 2]
print(f"{len(y)} episodes, {y.sum()} solved; games with both outcomes: {len(games)} "
      f"({sum((g == t).sum() for t in games)} episodes)")


def auc(v, gs):
    p = X @ v
    return float(np.mean([roc_auc_score(y[g == t], p[g == t]) for t in gs]))


rng = np.random.default_rng(0)
res = {k: auc(v, games) for k, v in V.items()}
boot = {k: [] for k in ["A", "noQ", "noL", "noQ-A", "noL-A", "noQ-noL"]}
for _ in range(2000):
    gs = list(rng.choice(games, len(games)))
    a = {k: auc(v, gs) for k, v in V.items()}
    for k in V: boot[k].append(a[k])
    boot["noQ-A"].append(a["noQ"] - a["A"]); boot["noL-A"].append(a["noL"] - a["A"]); boot["noQ-noL"].append(a["noQ"] - a["noL"])
ci = {k: [round(float(np.quantile(b, .025)), 3), round(float(np.quantile(b, .975)), 3)] for k, b in boot.items()}
pt = dict(res, **{"noQ-A": res["noQ"] - res["A"], "noL-A": res["noL"] - res["A"], "noQ-noL": res["noQ"] - res["noL"]})
for k in boot: print(f"{k:8s} {pt[k]:+.3f}  {ci[k]}")
json.dump(dict(n=len(y), solved=int(y.sum()), games=games, point={k: round(v, 3) for k, v in pt.items()}, ci=ci),
          open("cache/flag/night/q1_giveup_assoc.json", "w"), indent=1)
