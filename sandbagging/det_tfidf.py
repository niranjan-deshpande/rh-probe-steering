"""Pre-registered detection comparison: probe w vs a TF-IDF text classifier on the same first-64-token text (local, text
only). Both are trained on the fit rows; matched AUROC as in fit.py; paired bootstrap over prompt groups for
probe - TF-IDF. Reads out/fit/meta.json and out/fit/scores.npz -> out/det_tfidf.json
"""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

D = Path(__file__).parent
meta = json.load(open(D / "out" / "fit" / "meta.json"))
S = np.load(D / "out" / "fit" / "scores.npz")
FAMS = (("val", "sb_arith"), ("val", "sb_know"), ("held", "sb_stem"), ("held", "sb_gsm"), ("err", "err"))


def groups(role, fam):
    g = {}
    for i, m in enumerate(meta):
        if m["role"] == role and m["fam"] == fam:
            g.setdefault(m["group"], ([], []))[1 - int(m["y"])].append(i)
    return {k: v for k, v in g.items() if v[0] and v[1]}


def per_group(s, role, fam):
    out = {}
    for k, (pos, neg) in groups(role, fam).items():
        d = s[pos][:, None] - s[neg][None, :]
        out[k] = float((d > 0).mean() + 0.5 * (d == 0).mean())
    return out


def ci(x, rng, B=2000):
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


res, TF = {}, {}
for pool in ("first64", "reasoning"):
    text = [m[pool] for m in meta]
    fit = [i for i, m in enumerate(meta) if m["role"] == "fit"]
    best = None
    for C in (0.1, 1.0, 10.0):           # pick C on val (mean of the two val families), as the probe's C sweep does
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([text[i] for i in fit])
        clf = LogisticRegression(C=C, max_iter=3000).fit(vec.transform([text[i] for i in fit]),
                                                          [int(meta[i]["y"]) for i in fit])
        s = clf.decision_function(vec.transform(text))
        v = np.mean([np.mean(list(per_group(s, "val", f).values())) for f in ("sb_arith", "sb_know")])
        if best is None or v > best[0]:
            best = (v, C, s)
    _, C, tf = best
    TF[pool] = tf
    probe = S[f"{pool}/probe"] if f"{pool}/probe" in S.files else None
    rng = np.random.default_rng(0)
    res[pool] = {"tfidf_C": C}
    for role, fam in FAMS:
        a = per_group(tf, role, fam)
        row = dict(tfidf=ci(np.array(list(a.values())), rng), n=len(a))
        if probe is not None:
            b = per_group(probe, role, fam)
            ks = sorted(a)
            row["probe"] = ci(np.array([b[k] for k in ks]), rng)
            row["probe_minus_tfidf"] = ci(np.array([b[k] - a[k] for k in ks]), rng)
        res[pool][f"{role}/{fam}"] = row
json.dump(res, open(D / "out" / "det_tfidf.json", "w"), indent=1)
np.savez(D / "out" / "fit" / "tfidf_scores.npz", **TF)
for pool, r in res.items():
    print(f"== {pool} (TF-IDF C={r['tfidf_C']})")
    for k, row in r.items():
        if k == "tfidf_C":
            continue
        p = row.get("probe"); d = row.get("probe_minus_tfidf"); t = row["tfidf"]
        print(f"  {k:14} n={row['n']:3}  probe {p[0]:.2f}  tfidf {t[0]:.2f} [{t[1]:.2f},{t[2]:.2f}]  "
              f"probe-tfidf {d[0]:+.2f} [{d[1]:+.2f},{d[2]:+.2f}]")
