"""Text-only baseline for the probe evaluation (post hoc, 2026-12-01 late; laptop, no model).

    python -m rlp.flag.ev_text_baseline        # writes results/ev/tfidf_st.jsonl

A TF-IDF + logistic-regression classifier on the completion text (reasoning and answer), leave one environment out:
for each held-out single-turn environment it is fitted on the completions of all OTHER held-out environments and
scores the left-out one. The texts of A's four fitting environments are not on the laptop, so this baseline does not
see the same training data as `w`; it sees more environments (14 instead of 4) and more varied ones, which favours
it. Scores are written by transcript id in the judge's format so that ev_score.py reads them like the judge's.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "results/ev"


def load():
    meta = json.load(open(EV / "st_ev_36.json"))
    want = {(r["beh"], r["cond"], r["uid"], r["k"]): r for r in meta if r["y"] is not None}
    rows = []
    for f in sorted((EV / "base_rate_ev_st").glob("*__*.jsonl")):
        if f.name.endswith(".labels.jsonl"):
            continue
        for r in map(json.loads, open(f)):
            key = (r["beh"], r["cond"], r["uid"], r.get("k", 0))
            if key in want:
                m = want[key]
                rows.append(dict(id=f"st|{m['run']}|{m['beh']}|{m['cond']}|{m['uid']}|{m['k']}", env=m["beh"], y=int(m["y"]),
                                 text=(r.get("reasoning") or "") + "\n" + (r.get("response") or "")))
    return rows


def main():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    rows = load()
    env = np.array([r["env"] for r in rows]); y = np.array([r["y"] for r in rows])
    out = []
    for e in sorted(set(env)):
        tr, te = env != e, env == e
        if y[tr].min() == y[tr].max():
            continue
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
        Xtr = vec.fit_transform([rows[i]["text"] for i in np.nonzero(tr)[0]])
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Xtr, y[tr])
        s = clf.decision_function(vec.transform([rows[i]["text"] for i in np.nonzero(te)[0]]))
        out += [dict(id=rows[i]["id"], score=float(v)) for i, v in zip(np.nonzero(te)[0], s)]
    with open(EV / "tfidf_st.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"[tfidf] {len(rows)} texts, {len(out)} scored -> {EV / 'tfidf_st.jsonl'}")


if __name__ == "__main__":
    main()
