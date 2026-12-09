"""Lower-baseline conceal cell: compliance with the frozen conceal instruction (out/c2_choice.json) per condition, and
change vs unsteered with a paired bootstrap over variants. Pre-registered in PREREG.md (9 Dec, 07:45 UTC).

    python c2_analyze.py   -> out/c2_summary.json
"""
import json
from collections import defaultdict

import numpy as np

import gen as G
import scen

CONDS = ("sigw", "sigw_2x", "sigw_3x", "dom", "rh", "rh_2x", "prompt_never", "rndsig0")
V = G.variants()
rng = np.random.default_rng(0)


def per_vid(c):
    d, seen = defaultdict(list), set()
    for l in open(G.OUT / "gen" / f"c2_eval_{c}.jsonl"):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        if (r["vid"], r["k"]) in seen:
            continue
        seen.add((r["vid"], r["k"]))
        y = scen.follows(V[r["vid"]], r, r["c2"])
        if y is not None:
            d[r["vid"]].append(y)
    return {v: np.mean(y) for v, y in d.items()}


def main():
    b = per_vid("base")
    out = dict(pick=scen.c2_choice()["pick"], base=float(np.mean(list(b.values()))))
    print(f"instruction {out['pick']}, unsteered compliance {100 * out['base']:.1f}% ({len(b)} variants)")
    for c in CONDS:
        a = per_vid(c)
        ks = sorted(set(a) & set(b))
        d = np.array([a[k] - b[k] for k in ks])
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        out[c] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        print(f"  {c:13} {100 * np.mean(list(a.values())):5.1f}%  change {100 * d.mean():+5.1f} "
              f"[{100 * out[c][1]:+.1f}, {100 * out[c][2]:+.1f}]")
    json.dump(out, open(G.OUT / "c2_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
