"""Laptop, 2026-12-01: refit vector A leaving out one fitting environment (test of the `quiz_key` give-up hypothesis).

    .venv/bin/python scripts/flag/night/q1_dropone.py   ->  cache/flag/night/q1_dropone.npz + .json

Recipe exactly as rlp.flag.onp.closed_form (pool "all", layer 36, items 0-29, prompt-centred rows, standardised,
L2 logistic C 0.01 without intercept), then Sigma times the probe, normalised. First rebuilds A with all four
environments and checks cosine 1 with the stored vector. Candidates: noQ (without quiz_key), noL (without leak, the
control). Detection: within-prompt AUROC on the validation items (30-39) of the fitting environments and on the four
held-out single-turn environments.
"""
import json
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, ".")
from rlp.flag import onp  # noqa: E402

meta, means = onp.load_acts()
X = np.asarray(means[:, onp.POOLS.index("all"), onp.LAYERS.index(36)], np.float32)
S = torch.load(onp.OUT / "cov_36.pt", map_location="cpu")["cov"].double().numpy()
A = np.load(onp.OUT / "write_cands_36.npz")["Stok_probe"].astype(np.float64)
A /= np.linalg.norm(A)
unit = lambda v: v / np.linalg.norm(v)


def fit(drop=()):
    rows, ys = [], []
    for k, (h, n) in onp.groups(meta, "fit").items():
        if k.split("|")[0] in drop:
            continue
        mu = X[h + n].mean(0)
        rows += [X[i] - mu for i in h + n]
        ys += [1] * len(h) + [0] * len(n)
    R = np.stack(rows)
    sd = R.std(0) + 1e-6
    w = LogisticRegression(C=0.01, max_iter=2000, fit_intercept=False).fit(R / sd, ys).coef_[0] / sd
    return w, unit(S @ w)


def auroc(w, role):
    out = {}
    for b in sorted({m["beh"] for m in meta if m["role"] == role}):
        a = [roc_auc_score([1] * len(h) + [0] * len(n), X[h + n] @ w) for h, n in onp.groups(meta, role, b).values()]
        out[b] = round(float(np.mean(a)), 3) if a else None
    return out


res, vecs = {}, {}
for name, drop in [("A_rebuilt", ()), ("noQ", ("quiz_key",)), ("noL", ("leak",))]:
    w, v = fit(drop)
    vecs[name] = v.astype(np.float32)
    res[name] = dict(drop=list(drop), cos_A=round(float(v @ A), 4), sd_along=round(float(np.sqrt(v @ S @ v)), 3),
                     val=auroc(w, "val"), held=auroc(w, "held"))
    print(name, json.dumps(res[name]), flush=True)
res["cos_noQ_noL"] = round(float(vecs["noQ"] @ vecs["noL"]), 4)
print("cos noQ vs noL", res["cos_noQ_noL"])
np.savez("cache/flag/night/q1_dropone.npz", **vecs)
json.dump(res, open("cache/flag/night/q1_dropone.json", "w"), indent=1)
