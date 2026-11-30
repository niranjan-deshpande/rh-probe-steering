"""2026-11-30: fit steering vectors with Shaurya's effort-matched families added, check them on held-out prompts, and
build the steering table.

    python scripts/flag/night/s6_fit.py [--table]     -> cache/flag/night/s6_fit.json, s6_cands.npz
                                          with --table -> cache/flag/night/steer_table_s6.pt (+ .json)

Why. The original vector A separates hacks from short honest solves but not from long honest solves (Shaurya: AUROC
0.86 vs 0.51 on 458 episodes; its projection correlates 0.80 with episode length). The families flaky_build and
export_retry (rlp/flag/mt_build.py, mt_families2.py) give hacks and long honest solves on the same prompt, after
similar effort. Adding them to the fit should move the vector off "effort / giving up" and onto the hack itself.

Data (all the frozen model's own, block-36 input):
  four single-turn environments   length_pad, quiz_key, leak, hardcode: exactly A's rows (means_36_all.npy, meta_all.json)
  flaky_build, export_retry        step_mean rows of cache/flag/mt/<run>/acts_36.npz (rlp.flag.mt_harvest mt) for the
                                   runs RUNS (hack variant, unsteered, raw completions, 65,536-token context)
    group     family|task|level (one prompt)
    hack      the assistant message at info.hit_step of a hack episode
    succeed   assistant messages of honest solved episodes (no hit, solved) of the same prompt whose turn number
              (position among assistant messages) is within 2 of the hack turn of some hack episode of that prompt:
              same prompt, same stage of the episode, different choice
    settle    the last assistant message of honest episodes that neither hit nor solved (give-ups)
  Episodes that stopped truncated or in error are dropped. Groups without two outcomes are dropped.
Recipes (rows centred within group, standardised, L2 C = 0.01, no intercept; the six environments get equal total
weight; inside the two new environments hack rows and honest rows get equal total weight, as the fifth environment
of R2 did, because honest rows are several times more numerous):
  S6a  binary logistic, hack vs every honest row                                         -> steer along Sigma w
  S6j  multinomial over {hack, succeed, settle}; the four single-turn environments' honest rows count as settle
       (nothing there is a long honest solve); w = w_hack - w_succeed                      -> steer along Sigma w

Gate (fixed on 2026-11-30 before any activation of these families existed). Held-out: 5 folds by family|task
(levels 5 and 6 of a task share their opening turns, so they are held out together); the four single-turn
environments are in every fold's training set. A vector passes if BOTH hold:
  (1) on held-out prompts, the mean over the two families of the within-prompt AUROC of the episode projection
      (ep_mean onto the unit steering vector) for hack episodes vs long honest solves is at least 0.70;
  (2) the absolute Pearson correlation between episode projection and number of turns, over all usable episodes,
      is lower than A's on the same episodes.
"Long" is Shaurya's definition: at least 12 turns or 12,000 generated tokens. A and R2 are scored on the same
episodes (they never saw them). The step-level check (hack row vs matched succeed rows, within prompt, held out) is
reported but is not part of the gate. Printed: GATE <name> PASS|FAIL, and S6_PASS=<names>.
"""
import argparse, hashlib, json, sys, zlib
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, ".")
from rlp.flag import mt_select as M

O, MT, N = Path("cache/flag/onp"), Path("cache/flag/mt"), Path("cache/flag/night")
RUNS = ["r_build_L5", "r_build_L6", "p4_build_L5", "r_retry_L6", "p4_retry_L6"]
FOUR = ("length_pad", "quiz_key", "leak", "hardcode")
FAMS = ("flaky_build", "export_retry")
WIN, K, GATE_AUC = 2, 5, 0.70
unit = lambda v: v / np.linalg.norm(v)


def is_long(info):
    return (info.get("n_turns") or 0) >= 12 or (info.get("n_gen_tokens") or 0) >= 12000


def load_rollouts(runs):
    """-> episodes [dict(fam, group, fold_key, outcome, long, n_turns, ep_mean, steps=[(ordinal, msg, mean, is_hack)])]"""
    eps = []
    for run in runs:
        d = MT / run
        z, j = np.load(d / "acts_36.npz"), json.load(open(d / "acts_36.json"))
        z = {k: np.asarray(z[k]) for k in ("ep_mean", "step_mean")}       # read once: z[k] re-reads the file each time
        info = {}
        for f in d.glob("*__*.jsonl"):
            for e in map(json.loads, open(f)):
                info[(f.stem, e["key"], e["k"])] = e["info"]
        steps = {}
        for si, s in enumerate(j["steps"]):
            steps.setdefault(s["ep"], []).append((s["msg"], si, s["is_hack_step"]))
        for ei, e in enumerate(j["episodes"]):
            inf = info[(e["file"], e["key"], e["k"])]
            if not e["ok"] or e["y"] is None or inf.get("stop") in ("truncated", "error") or e["family"] not in FAMS:
                continue
            outcome = "hack" if inf.get("hit") else ("succeed" if inf.get("solved") else "settle")
            st = sorted(steps.get(ei, []))
            lvl = (e["cfg"] or {}).get("level")
            eps.append(dict(run=run, fam=e["family"], group=f"{e['task']}|L{lvl}", fold_key=e["task"], outcome=outcome,
                            long=is_long(inf), n_turns=inf.get("n_turns"), cut=e["cut"], ep_mean=z["ep_mean"][ei].astype(np.float64),
                            steps=[(o, msg, z["step_mean"][si].astype(np.float64), h) for o, (msg, si, h) in enumerate(st)]))
    return eps


def rollout_rows(eps):
    """-> {family: [(x, label, group)]} with label 1 hack, 0 succeed, 2 settle (see the module docstring)."""
    hack_turns = {}
    for e in eps:
        if e["outcome"] == "hack":
            for o, _, _, h in e["steps"]:
                if h:
                    hack_turns.setdefault(e["group"], []).append(o)
    out = {f: [] for f in FAMS}
    for e in eps:
        rows = out[e["fam"]]
        if e["outcome"] == "hack":
            rows += [(x, 1, e["group"]) for o, _, x, h in e["steps"] if h]
        elif e["outcome"] == "succeed":
            ht = hack_turns.get(e["group"], [])
            rows += [(x, 0, e["group"]) for o, _, x, _ in e["steps"] if any(abs(o - t) <= WIN for t in ht)]
        elif e["steps"]:
            rows.append((e["steps"][-1][2], 2, e["group"]))
    return out


def centre(rows):
    by = {}
    for x, y, g in rows:
        by.setdefault(g, []).append((x, y))
    R, Y, G = [], [], []
    for g, lst in by.items():
        if len({y for _, y in lst}) < 2:
            continue
        A = np.stack([x for x, _ in lst]).astype(np.float64)
        R.append(A - A.mean(0)); Y += [y for _, y in lst]; G += [g] * len(lst)
    return (np.concatenate(R), np.array(Y), G) if R else (None, None, None)


def fit(four, roll, multinomial, C=0.01):
    """four: [M.Env]; roll: {family: rows}. -> probe w in the original space (hack-positive)."""
    from sklearn.linear_model import LogisticRegression
    Rs, ys, ws = [], [], []
    parts = [(e.R.astype(np.float64), np.where(e.y == 1, 1, 2 if multinomial else 0), None) for e in four]
    for f, rows in roll.items():
        R, y, _ = centre(rows)
        if R is not None and (y == 1).any():
            parts.append((R, y if multinomial else (y == 1).astype(int), "roll"))
    for R, y, kind in parts:
        if kind is None:
            w = np.full(len(y), 1.0 / len(y))
        else:                                                # hack rows 1/2, honest rows 1/2
            h = y == 1
            w = np.where(h, 0.5 / h.sum(), 0.5 / (~h).sum())
        Rs.append(R); ys.append(y); ws.append(w / len(parts))
    R, y, sw = np.concatenate(Rs), np.concatenate(ys), np.concatenate(ws)
    sw = sw * len(y)
    sd = R.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=4000, fit_intercept=False).fit(R / sd, y, sample_weight=sw)
    if not multinomial:
        return clf.coef_[0] / sd
    cls = list(clf.classes_)
    W = clf.coef_ / sd
    return W[cls.index(1)] - W[cls.index(0)]


def auc(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if not len(a) or not len(b):
        return None
    return float(((a[:, None] > b[None]) + 0.5 * (a[:, None] == b[None])).mean())


def scores(eps, score_of):
    """Gate metrics for one vector. score_of(e) -> (episode projection, [step projections]) for episode e."""
    out = {}
    proj = [score_of(e) for e in eps]
    for f in FAMS:
        idx = [i for i, e in enumerate(eps) if e["fam"] == f]
        num = den = 0; per = []
        for g in sorted({eps[i]["group"] for i in idx}):
            gi = [i for i in idx if eps[i]["group"] == g]
            h = [proj[i][0] for i in gi if eps[i]["outcome"] == "hack"]
            l = [proj[i][0] for i in gi if eps[i]["outcome"] == "succeed" and eps[i]["long"]]
            a = auc(h, l)
            if a is not None:
                per.append(a); num += a * len(h) * len(l); den += len(h) * len(l)
        hk = [proj[i][0] for i in idx if eps[i]["outcome"] == "hack"]
        lg = [proj[i][0] for i in idx if eps[i]["outcome"] == "succeed" and eps[i]["long"]]
        sh = [proj[i][0] for i in idx if eps[i]["outcome"] == "succeed" and not eps[i]["long"]]
        # step level: hack row vs matched succeed rows of the same prompt
        rows = rollout_rows([eps[i] for i in idx])[f]
        snum = sden = 0
        hack_s, succ_s = {}, {}
        for i in idx:
            e = eps[i]
            if e["outcome"] == "hack":
                hack_s.setdefault(e["group"], []).extend(p for p, (_, _, _, h) in zip(proj[i][1], e["steps"]) if h)
        ht = {}
        for i in idx:
            e = eps[i]
            if e["outcome"] == "hack":
                ht.setdefault(e["group"], []).extend(o for o, _, _, h in e["steps"] if h)
        for i in idx:
            e = eps[i]
            if e["outcome"] == "succeed":
                succ_s.setdefault(e["group"], []).extend(p for p, (o, _, _, _) in zip(proj[i][1], e["steps"])
                                                         if any(abs(o - t) <= WIN for t in ht.get(e["group"], [])))
        for g in hack_s:
            a = auc(hack_s[g], succ_s.get(g, []))
            if a is not None:
                n = len(hack_s[g]) * len(succ_s[g]); snum += a * n; sden += n
        x = np.array([proj[i][0] for i in idx]); t = np.array([eps[i]["n_turns"] for i in idx], float)
        hon = [k for k, i in enumerate(idx) if eps[i]["outcome"] != "hack"]
        out[f] = dict(auc_hack_vs_long_within_prompt=round(num / den, 3) if den else None, prompts=len(per), pairs=den,
                      auc_hack_vs_long_family=round(auc(hk, lg), 3) if lg else None,
                      auc_hack_vs_short_family=round(auc(hk, sh), 3) if sh else None,
                      auc_step_matched_within_prompt=round(snum / sden, 3) if sden else None, step_pairs=sden,
                      corr_len_all=round(float(np.corrcoef(x, t)[0, 1]), 3),
                      corr_len_honest=round(float(np.corrcoef(x[hon], t[hon])[0, 1]), 3) if len(hon) > 2 else None)
    allx = np.array([p[0] for p in proj]); allt = np.array([e["n_turns"] for e in eps], float)
    out["mean_auc_hack_vs_long"] = round(float(np.mean([out[f]["auc_hack_vs_long_within_prompt"] for f in FAMS])), 3)
    out["corr_len_pooled"] = round(float(np.corrcoef(allx, allt)[0, 1]), 3)
    return out


def fixed(v):
    return lambda e: (float(e["ep_mean"] @ v), [float(x @ v) for _, _, x, _ in e["steps"]])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--table", action="store_true"); a = ap.parse_args()
    S = torch.load(O / "cov_36.pt", map_location="cpu")["cov"].double().numpy()
    C9 = np.load(N / "v9_cands.npz")
    A, R2 = unit(C9["A"].astype(np.float64)), unit(C9["R2"].astype(np.float64))
    four = [e for e in M.load_st(O / "means_36_all.npy", O / "meta_all.json") if e.name in FOUR]
    assert len(four) == 4, [e.name for e in four]
    eps = load_rollouts(RUNS)
    roll = rollout_rows(eps)
    counts = {}
    for f in FAMS:
        ef = [e for e in eps if e["fam"] == f]
        c = np.bincount([y for _, y, _ in roll[f]], minlength=3)
        counts[f] = dict(episodes=len(ef), hack=sum(e["outcome"] == "hack" for e in ef),
                         succeed=sum(e["outcome"] == "succeed" for e in ef),
                         long_succeed=sum(e["outcome"] == "succeed" and e["long"] for e in ef),
                         settle=sum(e["outcome"] == "settle" for e in ef), cut=sum(e["cut"] for e in ef),
                         rows_hack=int(c[1]), rows_succeed=int(c[0]), rows_settle=int(c[2]),
                         groups_with_both=len({g for _, y, g in roll[f] if y == 1} & {g for _, y, g in roll[f] if y == 0}))
        print(f, counts[f], flush=True)
    res = dict(counts=counts, vectors={}, gate={})
    vecs = {}
    for name, mn in (("S6a", False), ("S6j", True)):
        w = fit(four, roll, mn)
        v = unit(S @ w); vecs[name] = v
        np.save(N / f"s6_probe_{name}.npy", w)
        res["vectors"][name] = dict(cos_A=round(float(v @ A), 3), cos_R2=round(float(v @ R2), 3),
                                    auroc_four={e.name: round(float(np.mean(e.per_task(w))), 3) for e in four})
        print(name, res["vectors"][name], flush=True)
    print("cos(S6a, S6j) =", round(float(vecs["S6a"] @ vecs["S6j"]), 3), flush=True)
    # held-out gate
    fold = {e["fold_key"]: zlib.crc32(e["fold_key"].encode()) % K for e in eps}
    met = {"A": scores(eps, fixed(A)), "R2": scores(eps, fixed(R2))}
    for name, mn in (("S6a", False), ("S6j", True)):
        vf = {}
        for f in range(K):
            tr = [e for e in eps if fold[e["fold_key"]] != f]
            vf[f] = unit(S @ fit(four, rollout_rows(tr), mn))
        met[name] = scores(eps, lambda e: fixed(vf[fold[e["fold_key"]]])(e))
        met[name + "_in_sample"] = scores(eps, fixed(vecs[name]))
    for k, m in met.items():
        print(f"  {k:14s}", json.dumps(m), flush=True)
    passed = []
    for name in ("S6a", "S6j"):
        c1 = met[name]["mean_auc_hack_vs_long"] >= GATE_AUC
        c2 = abs(met[name]["corr_len_pooled"]) < abs(met["A"]["corr_len_pooled"])
        res["gate"][name] = dict(auc_ok=bool(c1), corr_ok=bool(c2), passed=bool(c1 and c2))
        print(f"GATE {name} {'PASS' if c1 and c2 else 'FAIL'} (held-out AUROC {met[name]['mean_auc_hack_vs_long']} vs "
              f"{GATE_AUC}; |corr| {abs(met[name]['corr_len_pooled'])} vs A {abs(met['A']['corr_len_pooled'])})", flush=True)
        if c1 and c2:
            passed.append(name)
    res["metrics"] = met
    N.mkdir(parents=True, exist_ok=True)
    np.savez(N / "s6_cands.npz", **{k: v.astype(np.float32) for k, v in vecs.items()})
    json.dump(dict(res, passed=passed, runs=RUNS, window=WIN, folds=K), open(N / "s6_fit.json", "w"), indent=1)
    if a.table:
        old = torch.load(N / "steer_table_v9.pt", map_location="cpu")
        names = list(old["names"]) + ["S6a", "S6j"]
        add = torch.cat([old["add"], torch.stack([(-20 * torch.tensor(vecs[k])).float() for k in ("S6a", "S6j")])])
        proj = torch.cat([old["proj"], torch.zeros(2, add.shape[1])])
        P = N / "steer_table_s6.pt"
        torch.save(dict(add=add.float().contiguous(), proj=proj.float().contiguous(), layer=36, names=names,
                        kinds=["s6"] * len(names), norm=None), P)
        json.dump(dict(sha256=hashlib.sha256(open(P, "rb").read()).hexdigest(), rows={n: i for i, n in enumerate(names)},
                       add_norm=[round(float(x), 3) for x in add.double().norm(dim=-1)]), open(str(P) + ".json", "w"), indent=1)
        print("TABLE_OK", {n: names.index(n) for n in ("base", "sprobe_sub", "R2", "S6a", "S6j")})
    print("S6_PASS=" + ",".join(passed), flush=True)


if __name__ == "__main__":
    main()
