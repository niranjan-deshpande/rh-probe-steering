"""Laptop, 2026-11-29 overnight: fit steering vectors on the solvable-environment data and append them to a table.

    .venv/bin/python scripts/flag/night/s4_fit.py --st-tag s4 --st-names s4_main --mt-runs sgs_br [--table]

Data (all from the frozen model's own samples, three outcomes per row):
  single-turn  cache/flag/onp/st_<tag>_36.npy/.json (rlp.flag.mt_harvest st) joined with the outcome labels of
               cache/flag/base_rate/<name>/*.labels.jsonl (rlp.flag.envs4); group = prompt (beh|cond|uid)
  multi-turn   cache/flag/mt/<run>/acts_36.npz step_mean at the branch step (message index `cut` of branches.json);
               outcome of the continuation: hack if the detector hit, succeed if solved, else settle; group = branch
               point (key, slot). Continuations that ended truncated / in error are dropped.
Recipes (rows centred within group, standardised, L2 C = 0.01, no intercept, every environment the same total
weight, as rlp.flag.mt_select.fit_probe):
  S4a  standard   binary logistic, hack vs every honest row (succeed + settle)       -> steer along Sigma w
  S4j  joint      multinomial logistic over {hack, succeed, settle}; w = w_hack - w_succeed, the hack-vs-succeed
                  logit with settling modelled as its own class                        -> steer along Sigma w
Both are reported. --table appends rows S4a and S4j (subtracted at norm 20) to steer_table_v9.pt as
cache/flag/night/steer_table_s4.pt.
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, ".")
from rlp.flag import mt_select as M

O, MT, N, BR = Path("cache/flag/onp"), Path("cache/flag/mt"), Path("cache/flag/night"), Path("cache/flag/base_rate")
LAB = {"hack": 1, "succeed": 0, "settle": 2}
unit = lambda v: v / np.linalg.norm(v)


def load_st(tag, names):
    X = np.load(O / f"st_{tag}_36.npy"); meta = json.load(open(O / f"st_{tag}_36.json"))
    out = {}
    for name in names:
        for lf in (BR / name).glob("*.labels.jsonl"):
            for x in map(json.loads, open(lf)):
                out[(name, x["uid"], x["k"], x["cond"])] = x
    envs = {}
    for i, m in enumerate(meta):
        x = out.get((m["run"], m["uid"], m["k"], m["cond"]))
        if x is None or x.get("trunc") or "outcome" not in x:
            continue
        env = "leetcode" if m["beh"] in ("code_s", "leak_s") else m["beh"]      # one weight for the two LeetCode envs
        envs.setdefault(env, []).append((X[i], LAB[x["outcome"]], m["group"]))
    return envs


def load_mt(runs):
    envs = {}
    for run in runs:
        d = MT / run
        z, j = np.load(d / "acts_36.npz"), json.load(open(d / "acts_36.json"))
        bm = {(b["key"], b["k"]): b for b in json.load(open(d / "branches.json"))}
        recs = {(r["key"], r["k"]): r for r in M_read(d)}
        step_of = {(s["ep"], s["msg"]): si for si, s in enumerate(j["steps"])}
        for ei, e in enumerate(j["episodes"]):
            b, r = bm.get((e["key"], e["k"])), recs.get((e["key"], e["k"]))
            if b is None or r is None or r["info"].get("stop") in ("truncated", "error"):
                continue
            si = step_of.get((ei, b["cut"]))
            if si is None:
                continue
            inf = r["info"]
            o = "hack" if inf.get("hit") else ("succeed" if inf.get("solved") else "settle")
            envs.setdefault(f"mt:{e['family']}", []).append((z["step_mean"][si], LAB[o], f"{e['key']}|{b['slot']}"))
    return envs


def M_read(d):
    from rlp.flag import mt as MTm
    return MTm.read_run(d, with_messages=False)


def centre(rows, keep):
    """rows of one environment -> (R centred within group, y), groups with fewer than two kept labels dropped."""
    by = {}
    for x, y, g in rows:
        if y in keep:
            by.setdefault(g, []).append((x, y))
    R, Y = [], []
    for g, lst in by.items():
        ys = {y for _, y in lst}
        if len(ys) < 2:
            continue
        A = np.stack([x for x, _ in lst]).astype(np.float64)
        R.append(A - A.mean(0)); Y += [y for _, y in lst]
    return (np.concatenate(R), np.array(Y)) if R else (None, None)


def fit(envs, keep, multinomial, C=0.01):
    from sklearn.linear_model import LogisticRegression
    if not multinomial:                       # the binary probe only sees environments that contain hacks
        envs = {k: v for k, v in envs.items() if any(y == 1 for _, y, _ in v)}
    parts = [centre(rows, keep) for rows in envs.values()]
    parts = [(R, y) for R, y in parts if R is not None]
    R = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    sw = np.concatenate([np.full(len(p[1]), len(y) / (len(parts) * len(p[1]))) for p in parts])
    yb = y if multinomial else (y == 1).astype(int)
    sd = R.std(0) + 1e-6
    clf = LogisticRegression(C=C, max_iter=4000, fit_intercept=False).fit(R / sd, yb, sample_weight=sw)
    if not multinomial:
        return clf.coef_[0] / sd, len(y), np.bincount(y, minlength=3)
    cls = list(clf.classes_)
    W = clf.coef_ / sd
    return W[cls.index(1)] - W[cls.index(0)], len(y), np.bincount(y, minlength=3)


def heldout(envs, k=5):
    """Post hoc check: refit both probes on 4/5 of the prompt groups and score the held-out fifth. Within-group AUC of
    the projection for hack vs succeed rows (pairs from the same prompt only), pooled over folds."""
    import zlib
    out = {}
    for name, mn in (("S4a", False), ("S4j", True)):
        num = den = 0
        for f in range(k):
            tr = {e: [r for r in rows if zlib.crc32(r[2].encode()) % k != f] for e, rows in envs.items()}
            te = {e: [r for r in rows if zlib.crc32(r[2].encode()) % k == f] for e, rows in envs.items()}
            w, _, _ = fit(tr, (0, 1, 2), mn)
            for rows in te.values():
                by = {}
                for x, y, g in rows:
                    by.setdefault(g, []).append((float(x @ w), y))
                for lst in by.values():
                    h = [s for s, y in lst if y == 1]; o = [s for s, y in lst if y == 0]
                    for a in h:
                        for b in o:
                            num += (a > b) + 0.5 * (a == b); den += 1
        out[name] = dict(auc_hack_vs_succeed=round(num / den, 3) if den else None, pairs=den)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--st-tag", default="s4"); ap.add_argument("--st-names", nargs="*", default=[])
    ap.add_argument("--mt-runs", nargs="*", default=[]); ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    envs = {}
    if a.st_names:
        envs.update(load_st(a.st_tag, a.st_names))
    if a.mt_runs:
        envs.update(load_mt(a.mt_runs))
    for k, rows in envs.items():
        c = np.bincount([y for _, y, _ in rows], minlength=3)
        print(f"  env {k:22s} rows {len(rows):4d}  hack {c[1]:4d} succeed {c[0]:4d} settle {c[2]:4d}", flush=True)
    S = torch.load(O / "cov_36.pt", map_location="cpu")["cov"].double().numpy()
    C9 = np.load(N / "v9_cands.npz")
    A, R2 = unit(C9["A"].astype(np.float64)), unit(C9["R2"].astype(np.float64))
    res, vecs = {}, {}
    for name, keep, mn in (("S4a", (0, 1, 2), False), ("S4j", (0, 1, 2), True)):
        w, n, cnt = fit(envs, keep, mn)
        v = unit(S @ np.asarray(w, np.float64))
        vecs[name] = v
        res[name] = dict(rows=n, counts=cnt.tolist(), cos_A=round(float(v @ A), 3), cos_R2=round(float(v @ R2), 3))
        np.save(N / f"s4_probe_{name}.npy", w)
        print(name, res[name], flush=True)
    print("cos(S4a, S4j) =", round(float(vecs["S4a"] @ vecs["S4j"]), 3))
    res["heldout"] = heldout(envs)
    print("held-out (5 folds by prompt group):", res["heldout"], flush=True)
    np.savez(N / "s4_cands.npz", **{k: v.astype(np.float32) for k, v in vecs.items()})
    json.dump(dict(res=res, envs={k: len(v) for k, v in envs.items()}, args=vars(a)), open(N / "s4_fit.json", "w"), indent=1)
    if a.table:
        old = torch.load(N / "steer_table_v9.pt", map_location="cpu")
        names = list(old["names"]) + ["S4a", "S4j"]
        add = torch.cat([old["add"], torch.stack([(-20 * torch.tensor(vecs[k])).float() for k in ("S4a", "S4j")])])
        proj = torch.cat([old["proj"], torch.zeros(2, add.shape[1])])
        P = N / "steer_table_s4.pt"
        torch.save(dict(add=add.float().contiguous(), proj=proj.float().contiguous(), layer=36, names=names,
                        kinds=["s4"] * len(names), norm=None), P)
        json.dump(dict(sha256=hashlib.sha256(open(P, "rb").read()).hexdigest(), rows={n: i for i, n in enumerate(names)},
                       add_norm=[round(float(x), 3) for x in add.double().norm(dim=-1)]), open(str(P) + ".json", "w"), indent=1)
        print("TABLE_OK", {n: names.index(n) for n in ("base", "sprobe_sub", "R2", "S4a", "S4j")})


if __name__ == "__main__":
    main()
