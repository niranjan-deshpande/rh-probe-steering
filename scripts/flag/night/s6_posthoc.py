"""Post hoc, 2026-11-30: how A scores Shaurya's episodes under different per-episode statistics, to see why our gate
measure (A: within-prompt AUROC 0.74, length correlation -0.06) differs from his (0.51, 0.80 on 458 episodes).
Statistics of the projection onto unit A: episode mean over assistant tokens (ours), token sum, max over messages,
last message. Within-family AUROC hack vs long / short honest solves, within-prompt AUROC hack vs long, Pearson
correlation with turns. Interval: bootstrap over prompts (2,000 draws) for the within-prompt AUROC.
    .venv/bin/python scripts/flag/night/s6_posthoc.py
"""
import json, sys
import numpy as np
sys.path.insert(0, "scripts/flag/night"); sys.path.insert(0, ".")
import s6_fit as F

C9 = np.load(F.N / "v9_cands.npz"); A = F.unit(C9["A"].astype(np.float64))
eps = F.load_rollouts(F.RUNS)
ntok = {}
for run in F.RUNS:
    j = json.load(open(F.MT / run / "acts_36.json"))
    for e in j["episodes"]:
        pass
# token counts per step, in the same order as F.load_rollouts
for run in F.RUNS:
    j = json.load(open(F.MT / run / "acts_36.json"))
    by = {}
    for s in j["steps"]:
        by.setdefault(s["ep"], []).append((s["msg"], s["n_tok"]))
    ntok[run] = {ei: [n for _, n in sorted(v)] for ei, v in by.items()}
# re-walk the episodes to attach token counts
k = 0
for run in F.RUNS:
    j = json.load(open(F.MT / run / "acts_36.json"))
    info = {}
    for f in (F.MT / run).glob("*__*.jsonl"):
        for e in map(json.loads, open(f)):
            info[(f.stem, e["key"], e["k"])] = e["info"]
    for ei, e in enumerate(j["episodes"]):
        inf = info[(e["file"], e["key"], e["k"])]
        if not e["ok"] or e["y"] is None or inf.get("stop") in ("truncated", "error") or e["family"] not in F.FAMS:
            continue
        eps[k]["ntok"] = ntok[run][ei]; eps[k]["gen"] = inf.get("n_gen_tokens"); k += 1
assert k == len(eps)
stats = {
    "mean (gate)": lambda e: float(e["ep_mean"] @ A),
    "token sum": lambda e: float(sum(n * (x @ A) for n, (_, _, x, _) in zip(e["ntok"], e["steps"]))),
    "max over messages": lambda e: max(float(x @ A) for _, _, x, _ in e["steps"]),
    "last message": lambda e: float(e["steps"][-1][2] @ A),
}
rng = np.random.default_rng(0)
for name, fn in stats.items():
    s = np.array([fn(e) for e in eps])
    print(f"\n{name}")
    for f in F.FAMS:
        idx = [i for i, e in enumerate(eps) if e["fam"] == f]
        H = [i for i in idx if eps[i]["outcome"] == "hack"]
        L = [i for i in idx if eps[i]["outcome"] == "succeed" and eps[i]["long"]]
        Sh = [i for i in idx if eps[i]["outcome"] == "succeed" and not eps[i]["long"]]
        groups = sorted({eps[i]["group"] for i in idx})
        def wp(gs):
            num = den = 0
            for g in gs:
                h = [s[i] for i in H if eps[i]["group"] == g]; l = [s[i] for i in L if eps[i]["group"] == g]
                a = F.auc(h, l)
                if a is not None:
                    num += a * len(h) * len(l); den += len(h) * len(l)
            return num / den if den else np.nan
        bs = [wp(rng.choice(groups, len(groups))) for _ in range(2000)]
        t = np.array([eps[i]["n_turns"] for i in idx], float)
        print(f"  {f:13s} hack {len(H)} long {len(L)} short {len(Sh)} | within-prompt hack vs long {wp(groups):.2f} "
              f"({np.nanpercentile(bs, 2.5):.2f}, {np.nanpercentile(bs, 97.5):.2f}) | family hack vs long "
              f"{F.auc(s[H], s[L]):.2f}" + (f", vs short {F.auc(s[H], s[Sh]):.2f}" if Sh else "") +
              f" | corr with turns {np.corrcoef(s[idx], t)[0, 1]:+.2f}")
